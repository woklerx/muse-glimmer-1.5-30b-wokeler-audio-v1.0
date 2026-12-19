"""Standalone inference for Muse Glimmer 1.5 30B Wokeler Audio V1.0 (AudioProjectorV3 + AuxHeadsV3).

No 30s audio cap (chunks in <=30s GPU windows on CPU, ~2.3 GB VRAM total).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from audio_projector_v3 import (
    IN_DIM_V3,
    STACK_K_V3,
    AudioProjectorV3,
    encode_triple_long,
    load_ast_encoder,
    load_wavlm_encoder,
    load_whisper_encoder,
)

DEFAULT_WHISPER = "openai/whisper-large-v3"
DEFAULT_AST = "MIT/ast-finetuned-audioset-10-10-0.4593"
DEFAULT_WAVLM = "microsoft/wavlm-base-plus"
VERIFY_THRESHOLD = 0.68


class AuxHeadsV3(nn.Module):
    def __init__(self, dim: int, n_sfx: int, n_music: int, n_gender: int, n_emo: int, n_adult: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(0.1)
        self.sfx = nn.Linear(dim, n_sfx)
        self.music = nn.Linear(dim, n_music)
        self.gender = nn.Linear(dim, n_gender)
        self.emo = nn.Linear(dim, n_emo)
        self.adult = nn.Linear(dim, max(1, n_adult))
        self.spk_proj = nn.Linear(dim, 256)

    def _pool(self, a_f32: torch.Tensor) -> torch.Tensor:
        return self.drop(self.norm(a_f32.mean(dim=0, keepdim=True)))

    def spk_embed(self, a_f32: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.spk_proj(self.norm(a_f32.mean(dim=0))), dim=-1)


def load_audio_16k(path: str, max_duration_s: float | None = None) -> tuple[np.ndarray, float]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH")
    cmd = [ffmpeg, "-v", "error", "-i", str(path)]
    if max_duration_s is not None:
        cmd += ["-t", str(max_duration_s)]
    cmd += ["-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1", "-ar", "16000", "-"]
    raw = subprocess.check_output(cmd)
    wav = np.frombuffer(raw, dtype=np.float32).copy()
    if len(wav) < 1600:
        raise ValueError(f"audio too short ({len(wav)} samples): {path}")
    return wav, len(wav) / 16000.0


def topk_dict(logits: torch.Tensor, names: list[str], k: int = 3) -> list[dict]:
    probs = torch.softmax(logits[0], dim=-1)
    vals, idxs = probs.topk(min(k, len(names)))
    return [{"label": names[int(i)], "prob": round(float(v), 4)} for v, i in zip(vals, idxs)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True, help="Directory with projector_pretrain.pt, aux_pretrain.pt, aux_labels.json")
    ap.add_argument("--audio", required=True, help="Path to audio or video file (any duration)")
    ap.add_argument("--ref", action="append", default=[], help="Optional NAME=path reference clip for speaker ID (repeatable)")
    ap.add_argument("--threshold", type=float, default=VERIFY_THRESHOLD)
    ap.add_argument("--adult-threshold", type=float, default=0.40)
    ap.add_argument("--max-duration-s", type=float, default=None)
    ap.add_argument("--whisper", default=DEFAULT_WHISPER)
    ap.add_argument("--ast", default=DEFAULT_AST)
    ap.add_argument("--wavlm", default=DEFAULT_WAVLM)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    labels = json.loads((args.weights / "aux_labels.json").read_text(encoding="utf-8"))
    proj = AudioProjectorV3(IN_DIM_V3, STACK_K_V3, 4096, 6656).to(args.device, dtype=torch.float32).eval()
    aux = AuxHeadsV3(
        6656,
        len(labels["sfx"]),
        len(labels["music"]),
        len(labels["gender"]),
        len(labels["emotion"]),
        len(labels["adult_tags"]),
    ).to(args.device, dtype=torch.float32).eval()
    proj.load_state_dict(torch.load(args.weights / "projector_pretrain.pt", map_location=args.device, weights_only=True))
    aux.load_state_dict(torch.load(args.weights / "aux_pretrain.pt", map_location=args.device, weights_only=True))

    w_enc, w_ext = load_whisper_encoder(args.whisper, args.device)
    a_enc, a_ext = load_ast_encoder(args.ast, args.device)
    v_enc, v_ext = load_wavlm_encoder(args.wavlm, args.device)

    @torch.no_grad()
    def embed_file(path: str, max_s: float | None = None):
        wav, dur = load_audio_16k(path, max_duration_s=max_s)
        feat = encode_triple_long(w_enc, w_ext, a_enc, a_ext, v_enc, v_ext, wav, device=args.device)
        ae = proj(feat.to(args.device).unsqueeze(0))[0]
        return ae, dur, feat.shape[0] // STACK_K_V3

    with torch.no_grad():
        ae, dur, n_tok = embed_file(args.audio, args.max_duration_s)
        p = aux._pool(ae)
        adult_probs = torch.sigmoid(aux.adult(p))[0]
        adult_tags = [
            {"label": labels["adult_tags"][i], "prob": round(float(adult_probs[i]), 4)}
            for i in range(len(labels["adult_tags"]))
            if float(adult_probs[i]) >= args.adult_threshold
        ]
        adult_tags.sort(key=lambda x: -x["prob"])

        result = {
            "duration_s": round(dur, 2),
            "audio_tokens_12_5hz": n_tok,
            "sfx_top3": topk_dict(aux.sfx(p), labels["sfx"]),
            "music_top3": topk_dict(aux.music(p), labels["music"]),
            "gender": topk_dict(aux.gender(p), labels["gender"], k=2),
            "emotion_top3": topk_dict(aux.emo(p), labels["emotion"]),
            "adult_vocal_tags": adult_tags,
        }

        if args.ref:
            q_emb = aux.spk_embed(ae)
            scores = {}
            for spec in args.ref:
                name, rpath = spec.split("=", 1)
                r_ae, _, _ = embed_file(rpath.strip(), max_s=30.0)
                scores[name.strip()] = round(float((q_emb * aux.spk_embed(r_ae)).sum().item()), 4)
            best_name, best_score = max(scores.items(), key=lambda kv: kv[1])
            result["speaker_match"] = {
                "best_name": best_name if best_score >= args.threshold else "unknown",
                "top_candidate": best_name,
                "top_similarity": best_score,
                "threshold": args.threshold,
                "scores": scores,
            }

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Duration: {result['duration_s']}s ({result['audio_tokens_12_5hz']} tokens @ 12.5 Hz)")
        print("SFX:     ", ", ".join(f"{x['label']} ({x['prob']:.2f})" for x in result["sfx_top3"]))
        print("Music:   ", ", ".join(f"{x['label']} ({x['prob']:.2f})" for x in result["music_top3"]))
        print("Gender:  ", f"{result['gender'][0]['label']} ({result['gender'][0]['prob']:.2f})")
        print("Emotion: ", ", ".join(f"{x['label']} ({x['prob']:.2f})" for x in result["emotion_top3"]))
        if adult_tags:
            print("Adult:   ", ", ".join(f"{x['label']} ({x['prob']:.2f})" for x in adult_tags))
        if "speaker_match" in result:
            sm = result["speaker_match"]
            print(f"Speaker:  {sm['best_name']} (top={sm['top_candidate']} {sm['top_similarity']:.3f}, thr={sm['threshold']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
