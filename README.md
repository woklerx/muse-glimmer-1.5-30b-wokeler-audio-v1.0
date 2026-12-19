---
language:
- en
library_name: pytorch
pipeline_tag: audio-classification
tags:
- audio
- audio-classification
- speaker-identification
- speech-emotion-recognition
- sound-event-detection
- music-genre-classification
- whisper
- ast
- wavlm
- muse-glimmer-1.5
- projector
base_model:
- OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored
- openai/whisper-large-v3
- MIT/ast-finetuned-audioset-10-10-0.4593
- microsoft/wavlm-base-plus
---

A Muse Glimer audio adapter I made. It's pretty decent but I am planning on releasing a V1.1 soon with more training data. I made a human install instruction set but your AGENT probably already read this so hope it works for you! The slop below is AI

# Muse Glimmer 1.5 30B Wokeler Audio V1.0

A compact (**288.7 MiB**), fast triple-encoder audio projector + multi-task classification and unseen-speaker embedding head trained specifically for **`OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored`**'s 6,656-dim hidden space.

It runs **standalone on just 2.3 GB VRAM** (no LLM loaded!) at **92×–239× realtime** on an RTX 5090 — classifying 50 sound effects, 10 music genres, speaker gender, 8 vocal emotions, 10 consensual adult vocal tags, and **few-shot unseen-speaker identification** ("who is speaking?" from any reference clip) with **zero degradation to the LLM's text, coding, vision, or uncensored behavior**.

- **Trained for target LLM:** [`OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored`](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored) (6,656-dim embedding space; derived from [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B))
- **Frozen audio encoders (downloaded automatically from HF, ~3.88 GB total):**
  - [`openai/whisper-large-v3`](https://huggingface.co/openai/whisper-large-v3) (1280-dim @ 50 Hz, Apache-2.0) — speech/prosody/accents
  - [`MIT/ast-finetuned-audioset-10-10-0.4593`](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593) (768-dim @ 50 Hz, BSD-3-Clause) — music, SFX, instruments, acoustics
  - [`microsoft/wavlm-base-plus`](https://huggingface.co/microsoft/wavlm-base-plus) (768-dim @ 50 Hz) — speaker identity, timbre, vocal nuance
- **Projector + Heads:** `2816 -> standardize -> k=4 frame stack (12.5 Hz) -> RMSNorm -> Linear(11264, 4096) -> GELU -> Linear(4096, 6656) -> RMSNorm * exp(log_scale)` (float32, `280.13 MiB`) + `AuxHeadsV3` (`LayerNorm(6656) -> heads + 256-dim L2-normalized speaker embedding`, `8.59 MiB`).
- **Max audio length:** **No 30 s cap** — streams arbitrary durations (seconds to hours) in ≤30 s GPU chunks concatenated on CPU with constant VRAM.
- **Weights:** Hosted privately on Hugging Face at `wokler/Muse-Glimmer-1.5-30B-Wokeler-Audio-V1.0` (`projector_pretrain.pt`, `aux_pretrain.pt`).

---

## Quick Install (Human)

1. Make sure Python 3.10+, CUDA PyTorch, and `ffmpeg` are installed.
2. Clone this repo (or download the files) and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Log in to Hugging Face (needs access to your private `wokler` repo):
   ```bash
   huggingface-cli login
   ```
4. Download the two weight files (`~289 MiB` total):
   ```bash
   huggingface-cli download wokler/Muse-Glimmer-1.5-30B-Wokeler-Audio-V1.0 \
     projector_pretrain.pt aux_pretrain.pt aux_labels.json --local-dir ./weights
   ```
5. Run it on any audio or video file (any length!):
   ```bash
   python classify_audio.py --weights ./weights --audio path/to/file.mp3
   ```
   Compare speakers using any names and example clips:
   ```bash
   python classify_audio.py --weights ./weights \
     --ref "Alice=alice_sample.wav" --ref "Bob=bob_sample.wav" \
     --audio mystery_clip.wav
   ```

*(For automated setup by an AI coding agent, see [`AGENTS.md`](./AGENTS.md).)*

---

## Benchmark Scores (Held-Out & Unseen-Speaker Eval)

Evaluated on held-out clips and **18 completely unseen multi-clip speakers** (100 deterministic speaker trials):

| Task / Capability | **Wokeler Audio V1.0** (`stage1_pretrain`) | Reference Systems *(published literature)* |
|---|---:|---|
| **Voice Gender** (2-class) | **17/17 (100.0%)** | — |
| **Unseen Speaker 2-way ID** | **97/100 (97.0%)** | Strong few-shot discrimination (same cos `0.879` vs diff `-0.051`) |
| **Unseen Speaker 3-way ID** | **92/100 (92.0%)** | Random chance = 33.3% |
| **Unseen Speaker Verification** (open-set) | **90.5%** @ cosine thr `0.68` | — |
| **Sound Effects — ESC-50** (50 classes) | **31/35 (88.6%)** | AST-AudioSet alone: [95.6%](https://github.com/huggingface/transformers/blob/main/docs/source/en/model_doc/audio-spectrogram-transformer.md) |
| **Music Genre — GTZAN** (10 classes) | **27/35 (77.1%)** | Random chance = 10.0% |
| **Speech Emotion** (8-class, incl. MELD TV!) | **24/40 (60.0%)** | CREMA-D 6-class refs ~62% ([oruk](https://oruk.ai/benchmarks)) |
| **Adult Vocal Tags** (10-tag multi-label, consenting) | **16/20 (80.0%)** any-hit · **micro-F1 `0.636`** | — |
| **Verbatim Speech ASR (WER)** | *Not included — pair with Whisper-large-v3 directly* | Whisper-large-v3: [~2.0–2.7% WER](https://localaimaster.com/models/whisper-large-v3) · Qwen2-Audio: [1.6% WER](https://app.cochat.ai/papers/10.48550/arxiv.2407.10759) |

*(Note: Why `AuxHeadsV3` instead of the LLM LoRA? In direct head-to-head testing, injecting the projector directly into Muse Glimmer 1.5's LoRA yielded `55%` GTZAN, `30%` ESC-50, `32%` emotion, `67%` 3-way unseen speaker ID, and `1.33` hallucinated WER — whereas the `stage1_pretrain` `AudioProjectorV3 + AuxHeadsV3` checkpoint hit `88.6%` SFX, `77.1%` music, `60.0%` emotion, `97%/92%` unseen speaker ID, and `0.0%` LLM quality drop!)*

---

## Speed & Quality-Drop Report

Measured on **NVIDIA RTX 5090 (32 GB VRAM)**, Windows 11, PyTorch `2.9.0+cu128`, warmed runs (3 frozen encoders + float32 projector + AuxHeads, **no LLM loaded**):

| Metric | Value | Notes |
|---|---:|---|
| **5.0 s clip** (encode + project + heads) | **54.5 ms median** (**91.8× realtime**) | Runs `[105.9, 46.6, 54.5] ms`; outputs `62` tokens @ 12.5 Hz |
| **79.1 s clip** (encode + project + heads) | **330.8 ms median** (**239.1× realtime**) | Runs `[339.7, 299.6, 330.8] ms`; outputs `988` tokens @ 12.5 Hz |
| **Projector + AuxHeads alone** (pre-encoded) | **2.44 ms/clip** (`0.96–0.97 ms` warm) | Negligible overhead |
| **Peak GPU VRAM** (standalone, 79.1 s clip) | **2.31 GB** | Constant VRAM for arbitrary audio length (30 s chunks on CPU) |
| **LLM text / coding quality drop** | **0.0% (Zero)** | Base `Muse-Glimmer-1.5-30B` weights are completely unmodified |
| **LLM refusal / uncensored drop** | **0.0% (Zero)** | Standalone sidecar; `0/8` refusal probes unaffected |
| **LLM vision / video drop** | **0.0% (Zero)** | Vision tower and `mmproj` untouched |
| **LLM generation speed (tok/s) drop** | **0.0% (Zero)** | Runs independently without altering `llama.cpp` or KV cache |

*(If you also want verbatim transcripts alongside these tags/speaker IDs, run `openai/whisper-large-v3` decoder directly — the encoder is already loaded!)*

---

## Compatibility & Unknown Compatibility

### Known / Verified Compatibility
- **Target LLM hidden space:** `OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored` (`hidden_size = 6656`, derived from `meta-models/Muse-Glimmer-1.5-30B`).
- **Runtime tested:** Windows 11, Python 3.12, `torch 2.9.0+cu128`, `transformers 5.20.2`, `soundfile 0.14.0`, `ffmpeg`, NVIDIA RTX 5090 (Blackwell `sm_120`).
- **Standalone inference:** Works alongside *any* LLM backend (`llama.cpp`, `vLLM`, `SGLang`, `ExLlama`, API models) when used as an audio-analysis sidecar (`classify_audio.py`).

### Unknown / Untested Compatibility
- **Not yet tested in `llama.cpp` `tools/mtmd/`** (no GGUF export or native `llama-server` multimodal audio integration yet).
- **Not tested directly with stock `meta-models/Muse-Glimmer-1.5-30B`** (trained against `OpenUncensored` BF16/NF4 hidden space; embeddings are close in scale, but cross-checkpoint drift is untested).
- **Not tested with `Muse-Glimmer-1.0-30B`, `Muse Spark Open`, or any non-Glimmer LLM** as an embedded projector (standalone `AuxHeadsV3` classification and 256-dim speaker ID do **not** depend on the LLM at all).
- **Not tested on Linux / macOS / Apple Silicon (MPS) / CPU-only / AMD ROCm** (CUDA bf16 encoders + fp32 projector verified only on RTX 5090).
- **Not tested on quantized encoders (INT8/FP8/GGUF Whisper/AST/WavLM).**
- **Cross-clip projector cosine similarity:** `0.965` in 6,656-dim LLM space (expected from `out_norm` scaling; `AuxHeadsV3` uses `LayerNorm` before every head, and speaker embeddings show strong separation: same `0.879` vs diff `-0.051`).
- **Languages & domains:** Primarily English speech/emotion (`LibriSpeech`, `VCTK`, `CREMA-D`, `RAVDESS`, `SAVEE`, `TESS`, `MELD`), 50 ESC-50 sound classes, 10 GTZAN music genres, and 10 consensual adult vocal tag classes. Multilingual accuracy, noisy outdoor overlapping multi-talker diarization, and specific commercial song-title recognition are **untested / out of scope**.
- **Adult vocal note:** `adult_vocal` clips are filtered consenting adult audio (`247` source clips, `428` training windows); predictions are acoustic tag probabilities, not forensic/legal determinations.

---

## Training Datasets & Sources

All datasets used to train `stage1_pretrain` (`AudioProjectorV3` + `AuxHeadsV3`):

| Dataset Name | Source Link | Usage in V1.0 | License (per HF card) |
|---|---|---|---|
| **ESC-50** | [`ashraq/esc50`](https://huggingface.co/datasets/ashraq/esc50) | 1,965 train / 35 eval clips — 50 environmental/SFX/vocal event classes | See dataset card |
| **GTZAN** | [`marsyas/gtzan`](https://huggingface.co/datasets/marsyas/gtzan) | 964 train / 35 eval tracks — 10 music genres | See dataset card |
| **SSI Speech Emotion Recognition** *(CREMA-D, RAVDESS, SAVEE, TESS)* | [`stapesai/ssi-speech-emotion-recognition`](https://huggingface.co/datasets/stapesai/ssi-speech-emotion-recognition) | 7,502 train clips (`CREMA-D` 3,993, `TESS` 1,600, `RAVDESS` 1,429, `SAVEE` 480) — gender, 8 emotions, speaker contrastive pairs | MIT *(wrapper card; see underlying corpora terms)* |
| **MELD Audio** | [`ajyy/MELD_audio`](https://huggingface.co/datasets/ajyy/MELD_audio) | 3,675 train clips — conversational multi-speaker emotion & speaker contrastive pairs | GPL-3.0 |
| **LibriSpeech ASR** (`train.clean.100` + `train.other.500`) | [`openslr/librispeech_asr`](https://huggingface.co/datasets/openslr/librispeech_asr) | 7,430 train clips — multi-speaker contrastive pairs (general unseen-speaker ID) | CC-BY-4.0 |
| **VCTK** | [`sanchit-gandhi/vctk`](https://huggingface.co/datasets/sanchit-gandhi/vctk) | 3,479 train clips (73 speakers, 6 accents) — speaker contrastive pairs (general unseen-speaker ID) | See dataset card |
| **Various Raw NSFW Audio** *(metadata-filtered consenting adult vocal subset)* | [`Xi-Dong-Dong/various-raw-nsfw-audio`](https://huggingface.co/datasets/Xi-Dong-Dong/various-raw-nsfw-audio) | 428 train / 20 eval windows (filtered to consenting adult vocal tags; non-consent/family/minor/harm terms excluded) | See dataset card |

**Frozen Feature Encoders (not redistributed in this repo):**
- [`openai/whisper-large-v3`](https://huggingface.co/openai/whisper-large-v3) (Apache-2.0)
- [`MIT/ast-finetuned-audioset-10-10-0.4593`](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593) (BSD-3-Clause)
- [`microsoft/wavlm-base-plus`](https://huggingface.co/microsoft/wavlm-base-plus) (see model card)

**Target Base LLM (not redistributed in this repo):**
- [`OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored`](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored) (Apache-2.0) / [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (Apache-2.0)

*(No raw audio datasets, private media, or named-person voice profiles are redistributed here.)*

---

## License & Use Notice

Private, personal-use release. Upstream model and dataset components retain their own respective licenses (see links above). Do not redistribute copyrighted upstream audio or violate upstream dataset licenses.
