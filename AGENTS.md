# AGENTS.md — Automated Install & Verify Guide

Target: **Muse Glimmer 1.5 30B Wokeler Audio V1.0** (`wokler/Muse-Glimmer-1.5-30B-Wokeler-Audio-V1.0`, private HF repo).
Requires: Python 3.10+, CUDA GPU (>= 4 GB free VRAM), `ffmpeg` on `PATH`, and a Hugging Face token with read access to `wokler`.

## 1. Install
```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -U pip
pip install -r requirements.txt
# Verify CUDA torch is installed (install cu128 wheel if CPU-only):
python -c "import torch; assert torch.cuda.is_available(), 'CUDA required'; print(torch.__version__, torch.cuda.get_device_name(0))"
```

## 2. Fetch Weights (Private HF Repo, 288.72 MiB)
Ensure `HF_TOKEN` is set or `huggingface-cli login` has access to `wokler`:
```bash
huggingface-cli download wokler/Muse-Glimmer-1.5-30B-Wokeler-Audio-V1.0 \
  projector_pretrain.pt aux_pretrain.pt aux_labels.json \
  --local-dir ./weights
```

Expected files & SHA-256 prefixes:
- `weights/projector_pretrain.pt` — `293,742,574` B (`c9c9c487621e0293...`)
- `weights/aux_pretrain.pt` — `9,005,597` B (`c1d9143a09442013...`)
- `weights/aux_labels.json` — `1,498` B (`e8c26943530271d6...`)

## 3. Smoke-Test Classification + Speaker ID
The first run automatically downloads `openai/whisper-large-v3`, `MIT/ast-finetuned-audioset-10-10-0.4593`, and `microsoft/wavlm-base-plus` (~3.88 GB total) into Hugging Face cache (`HF_HOME` — set `HF_HOME` to a non-OS drive if disk space matters).

```bash
# Single file (any duration — no 30 s cap):
python classify_audio.py --weights ./weights --audio <path_to_audio_or_video> --json

# Few-shot speaker ID against arbitrary names (cosine similarity, threshold=0.68):
python classify_audio.py --weights ./weights \
  --ref "NameA=<clip_a.wav>" --ref "NameB=<clip_b.wav>" \
  --audio <query_clip.wav> --json
```

## 4. Integration Notes for Agents
- Output JSON keys: `duration_s`, `audio_tokens_12_5hz`, `sfx_top3`, `music_top3`, `gender`, `emotion_top3`, `adult_vocal_tags`, and optional `speaker_match` (`best_name`, `scores`, `is_known_at_0_68`).
- Because this runs standalone (`~2.3 GB` VRAM, `55 ms` for 5 s / `331 ms` for 79 s on RTX 5090), keep your LLM backend untouched and pass the returned JSON directly into the LLM's system/user context (or load `projector_pretrain.pt` alone when embedding into `Muse-Glimmer-1.5-30B-Uncensored` hidden dim `6656`).
- Do **not** assume `llama.cpp` `mmproj` compatibility — no GGUF conversion exists yet.
- For verbatim word-by-word transcription, run `openai/whisper-large-v3` generation separately; do not use `AuxHeadsV3` for ASR.
- Never commit `.pt` weights, user audio files, or `HF_TOKEN` values to Git.
