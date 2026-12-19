"""Triple-encoder audio projector for Muse-Glimmer-1.5-30B Wokler Audio V1.0 (V3).

Pipeline:
  1. Frozen Whisper-large-v3 encoder (1280-dim @ 50 Hz — speech, transcripts, lyrics, accents)
  2. Frozen AST-AudioSet encoder     ( 768-dim @ 50 Hz — music, genres, SFX, scenes, vocal cues)
  3. Frozen WavLM-base-plus encoder  ( 768-dim @ 50 Hz — speaker identity, prosody, emotion, timbre)
  -> trim Whisper frames to real duration (zero dead-padding waste!)
  -> align AST + WavLM frames to Whisper frame count (T_real)
  -> concat -> (T_real, 2816) bf16
  -> per-channel standardization buffers (feat_mean, feat_std) — kills DC bias collapse!
  -> frame stacking k=4 (50 Hz -> 12.5 Hz = 750 tok/min, 45K tok/hr — sharper speech than k=5!)
  -> float32 master RMSNorm -> Linear(11264, 4096) -> GELU -> Linear(4096, 6656) -> RMSNorm * exp(log_scale)

Arbitrary-length support:
  encode_triple_long() + load_audio_file_16k() stream ANY duration (seconds, minutes, hours)
  in <=30s GPU chunks concatenated on CPU with NO 30s cap.
"""
from __future__ import annotations

import math
import shutil
import subprocess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IN_DIM_V3 = 1280 + 768 + 768  # 2816
STACK_K_V3 = 4                # 50 Hz -> 12.5 Hz


class AudioProjectorV3(nn.Module):
    """Frame-stack + 2-layer RMSNorm-GELU MLP with standardization buffers (float32 master)."""

    def __init__(
        self,
        in_dim: int = IN_DIM_V3,
        k: int = STACK_K_V3,
        hidden: int = 4096,
        out_dim: int = 6656,
        init_scale: float = 1.0,
    ):
        super().__init__()
        self.k = k
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.register_buffer("feat_mean", torch.zeros(in_dim, dtype=torch.float32))
        self.register_buffer("feat_std", torch.ones(in_dim, dtype=torch.float32))
        self.in_norm = nn.RMSNorm(in_dim * k)
        self.fc1 = nn.Linear(in_dim * k, hidden, bias=True)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, out_dim, bias=True)
        self.out_norm = nn.RMSNorm(out_dim)
        self.log_scale = nn.Parameter(torch.tensor(math.log(max(init_scale, 1e-4)), dtype=torch.float32))

    def set_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.feat_mean.copy_(mean.detach().to(device=self.feat_mean.device, dtype=torch.float32))
        self.feat_std.copy_(torch.clamp(std.detach().to(device=self.feat_std.device, dtype=torch.float32), min=1e-4))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        b, t, d = hidden_states.shape
        if d != self.in_dim:
            raise ValueError(f"expected encoder dim {self.in_dim}, got {d}")
        x = hidden_states.to(dtype=torch.float32)
        x = (x - self.feat_mean.view(1, 1, d)) / self.feat_std.view(1, 1, d)
        x = torch.clamp(x, -10.0, 10.0)
        if t < self.k:
            x = F.pad(x, (0, 0, 0, self.k - t))
            t = self.k
        t_trim = (t // self.k) * self.k
        x = x[:, :t_trim, :].reshape(b, t_trim // self.k, d * self.k)
        x = self.in_norm(x)
        x = self.fc2(self.act(self.fc1(x)))
        x = self.out_norm(x)
        return x * torch.exp(self.log_scale)


def load_whisper_encoder(path: str, device: str = "cuda"):
    from transformers import WhisperFeatureExtractor, WhisperModel
    model = WhisperModel.from_pretrained(path, dtype=torch.bfloat16)
    enc = model.encoder
    del model
    enc = enc.to(device).eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    return enc, WhisperFeatureExtractor.from_pretrained(path)


def load_ast_encoder(path: str, device: str = "cuda"):
    from transformers import ASTFeatureExtractor, ASTModel
    enc = ASTModel.from_pretrained(path, dtype=torch.bfloat16).to(device).eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    return enc, ASTFeatureExtractor.from_pretrained(path)


def load_wavlm_encoder(path: str, device: str = "cuda"):
    from transformers import Wav2Vec2FeatureExtractor, WavLMModel
    enc = WavLMModel.from_pretrained(path, dtype=torch.bfloat16).to(device).eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    return enc, Wav2Vec2FeatureExtractor.from_pretrained(path)


def _align_time(hs: torch.Tensor, target_t: int) -> torch.Tensor:
    if hs.shape[0] == target_t:
        return hs
    x = hs.float().T.unsqueeze(0)
    x = F.interpolate(x, size=target_t, mode="linear", align_corners=False)
    return x[0].T.to(torch.bfloat16).contiguous()


@torch.no_grad()
def encode_whisper(enc, ext, wav_16k: np.ndarray, device: str = "cuda") -> torch.Tensor:
    dur_s = min(30.0, len(wav_16k) / 16000.0)
    feats = ext(wav_16k[: 30 * 16000], sampling_rate=16000, return_tensors="pt").input_features
    out = enc(feats.to(device=device, dtype=torch.bfloat16)).last_hidden_state[0]
    t_real = max(4, min(out.shape[0], math.ceil(dur_s * 50.0)))
    return out[:t_real].contiguous()


@torch.no_grad()
def encode_ast(enc, ext, wav_16k: np.ndarray, target_t: int, device: str = "cuda") -> torch.Tensor:
    sr = 16000
    wav = wav_16k[: 30 * sr]
    dur_s = len(wav) / sr
    if dur_s <= 10.1:
        inp = ext(wav, sampling_rate=sr, return_tensors="pt").input_values.to(device=device, dtype=torch.bfloat16)
        hs = enc(inp).last_hidden_state[0, 2:, :]
        keep = max(12, min(hs.shape[0], int(round(hs.shape[0] * min(1.0, dur_s / 10.24)))))
        return _align_time(hs[:keep], target_t)
    chunk_n = 10 * sr
    segs = []
    for off in range(0, len(wav), chunk_n):
        seg = wav[off : off + chunk_n]
        if len(seg) < int(0.4 * sr) and segs:
            break
        inp = ext(seg, sampling_rate=sr, return_tensors="pt").input_values.to(device=device, dtype=torch.bfloat16)
        hs = enc(inp).last_hidden_state[0, 2:, :]
        keep = max(12, min(hs.shape[0], int(round(hs.shape[0] * min(1.0, (len(seg) / sr) / 10.24)))))
        seg_t = max(1, int(round(target_t * (len(seg) / len(wav)))))
        segs.append(_align_time(hs[:keep], seg_t))
    return _align_time(torch.cat(segs, dim=0), target_t)


@torch.no_grad()
def encode_wavlm(enc, ext, wav_16k: np.ndarray, target_t: int, device: str = "cuda") -> torch.Tensor:
    wav = wav_16k[: 30 * 16000]
    inp = ext(wav, sampling_rate=16000, return_tensors="pt").input_values.to(device=device, dtype=torch.bfloat16)
    hs = enc(inp).last_hidden_state[0]  # (~50 Hz, 768)
    return _align_time(hs, target_t)


@torch.no_grad()
def encode_triple(
    w_enc, w_ext, a_enc, a_ext, v_enc, v_ext,
    wav_16k: np.ndarray, device: str = "cuda"
) -> torch.Tensor:
    """Return aligned (T_real, 2816) bf16 tensor for clips <=30s (delegates >30s to long encoder)."""
    if len(wav_16k) > 30 * 16000:
        return encode_triple_long(w_enc, w_ext, a_enc, a_ext, v_enc, v_ext, wav_16k, device=device)
    w = encode_whisper(w_enc, w_ext, wav_16k, device=device)
    a = encode_ast(a_enc, a_ext, wav_16k, w.shape[0], device=device)
    v = encode_wavlm(v_enc, v_ext, wav_16k, w.shape[0], device=device)
    return torch.cat([w, a, v], dim=-1).contiguous()


@torch.no_grad()
def encode_triple_long(
    w_enc, w_ext, a_enc, a_ext, v_enc, v_ext,
    wav_16k: np.ndarray,
    *,
    chunk_s: float = 30.0,
    max_duration_s: float | None = None,
    device: str = "cuda",
    on_progress=None,
) -> torch.Tensor:
    """Arbitrary-length chunked triple encoder (no 30s cap; constant GPU VRAM)."""
    sr = 16000
    chunk_s = max(1.0, min(30.0, float(chunk_s)))
    if max_duration_s is not None:
        wav_16k = wav_16k[: int(max_duration_s * sr)]
    total = len(wav_16k)
    if total == 0:
        raise ValueError("empty waveform")
    chunk_n = int(round(chunk_s * sr))
    n_chunks = math.ceil(total / chunk_n)
    parts: list[torch.Tensor] = []
    for idx in range(n_chunks):
        off = idx * chunk_n
        seg = wav_16k[off : off + chunk_n]
        if len(seg) < int(0.15 * sr) and parts:
            break
        w = encode_whisper(w_enc, w_ext, seg, device=device)
        a = encode_ast(a_enc, a_ext, seg, w.shape[0], device=device)
        v = encode_wavlm(v_enc, v_ext, seg, w.shape[0], device=device)
        parts.append(torch.cat([w, a, v], dim=-1).cpu().contiguous())
        if on_progress is not None:
            on_progress(idx + 1, n_chunks, min(total, off + chunk_n) / sr, total / sr)
    return torch.cat(parts, dim=0).contiguous()


def load_audio_file_16k(path: str, max_duration_s: float | None = None) -> tuple[np.ndarray, float]:
    cmd = [shutil.which("ffmpeg") or "ffmpeg", "-v", "error", "-i", str(path)]
    if max_duration_s is not None:
        cmd += ["-t", str(max_duration_s)]
    cmd += ["-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1", "-ar", "16000", "-"]
    raw = subprocess.check_output(cmd, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    wav = np.frombuffer(raw, dtype=np.float32).copy()
    if len(wav) < 1600:
        raise ValueError(f"audio too short ({len(wav)} samples): {path}")
    return wav, len(wav) / 16000.0


def build_multimodal_embeds(
    embed_layer: nn.Module,
    pad_id: int,
    segments: list[tuple[str, object]],
    resp_ids: list[int],
    device: str = "cuda",
):
    """Splice ANY interleaved sequence of text token-id lists and audio embedding tensors!

    segments: list of ("text", list[int]) or ("audio", Tensor[n_tok, D])
    Enables:
      - single-clip prompts
      - episodic few-shot speaker ID ("Alice: <aud1> Bob: <aud2> Query: <aud3> -> Bob")
      - multi-segment long timelines
    """
    parts = []
    dtype = None
    for kind, val in segments:
        if kind == "text":
            if not val:
                continue
            t = torch.tensor(val, dtype=torch.long, device=device)
            e = embed_layer(t)
            if dtype is None:
                dtype = e.dtype
            parts.append(e)
        elif kind == "audio":
            if dtype is None:
                dtype = embed_layer.weight.dtype if hasattr(embed_layer, "weight") else torch.bfloat16
            parts.append(val.to(device=device, dtype=dtype))
        else:
            raise ValueError(f"unknown segment kind: {kind}")

    r_t = torch.tensor(resp_ids, dtype=torch.long, device=device)
    r_emb = embed_layer(r_t)
    dtype = r_emb.dtype
    parts = [p.to(dtype) for p in parts] + [r_emb]
    full_emb = torch.cat(parts, dim=0).unsqueeze(0)
    prefix_len = full_emb.shape[1] - len(resp_ids)
    labels = torch.full((1, full_emb.shape[1]), -100, dtype=torch.long, device=device)
    labels[0, prefix_len:] = r_t
    attn = torch.ones((1, full_emb.shape[1]), dtype=torch.long, device=device)
    return full_emb, labels, attn


def drop_vision_tower(model: nn.Module) -> None:
    base = model.model if hasattr(model, "model") else model
    if hasattr(base, "vision_tower") and base.vision_tower is not None:
        base.vision_tower = None
        torch.cuda.empty_cache()
