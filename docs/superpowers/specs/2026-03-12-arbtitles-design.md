# ArbTitles — Swiss German Subtitle Generator

**Date:** 2026-03-12
**Status:** Approved
**Approach:** Pre-trained Swiss German Whisper + LLM polish (Approach A)

## Problem

Swiss German (Schweizerdeutsch) videos need accurate High German subtitles. Existing tools like the "Captions" app handle this, but the goal is a lightweight, self-owned CLI tool that fits into a CapCut editing workflow.

## User Workflow

1. Edit video in CapCut on Mac
2. Export as video (.mp4/.mov) or audio (.wav/.mp3/.m4a)
3. Run `arbtitles transcribe <file>` → produces `.srt` file
4. Import `.srt` back into CapCut

## Content Profile

- **Speaker dialect:** Züridütsch (Zurich Swiss German)
- **Content types:** Sales cold calls (phone audio, both sides captured in single stream) and whiteboard tutorials
- **Video length:** 1–20 minutes
- **Audio characteristics:** Single audio stream, no speaker diarization needed. Phone calls may have lower audio quality than whiteboard sessions.

## Architecture

```
┌─────────────┐    ┌──────────────────┐    ┌──────────────────┐    ┌───────────┐
│ Input file   │───▶│ Audio extraction  │───▶│ Whisper ASR      │───▶│ LLM polish│───▶ .srt
│ .mp4/.wav/…  │    │ (ffmpeg)          │    │ (local, HF model)│    │ (Claude)   │
└─────────────┘    └──────────────────┘    └──────────────────┘    └───────────┘
```

### Stage 1: Input Handling

- Accept video formats: `.mp4`, `.mov`, `.mkv`
- Accept audio formats: `.wav`, `.mp3`, `.m4a`, `.flac`
- Validate file exists and is a supported format

### Stage 2: Audio Extraction

- Use `ffmpeg` to extract and normalize audio
- Output: 16kHz mono WAV (Whisper's expected input format)
- If input is already audio, just resample/convert as needed

### Stage 3: Transcription (Swiss German Whisper)

**Model:** `nizarmichaud/whisper-large-v3-turbo-swissgerman`
- QLoRA fine-tuned Whisper Large V3 Turbo
- 17.5% WER, 65.0 BLEU on Swiss German benchmarks
- Architecturally efficient (fewer decoder layers), fits comfortably in 16GB RAM

**Runtime:**
- Local inference via `transformers` + `torch` with MPS (Apple Silicon) acceleration
- `pipeline("automatic-speech-recognition")` with `chunk_length_s=30`, `stride_length_s=5`
- Produces timestamped segments in rough German

**Model configurability:** The model path is configurable so it can be swapped to:
- `Flurin17/whisper-large-v3-turbo-swiss-german` (alternative fine-tune, 350+ hours training data)
- `openai/whisper-large-v3` (baseline, no Swiss German fine-tuning)
- A custom fine-tuned model (future Approach C upgrade path)

### Stage 4: LLM Polish

**Purpose:** Clean up raw Whisper output into readable High German subtitles.

**What it does:**
- Fixes grammar and spelling errors from transcription
- Normalizes leaked Swiss German words into proper High German
- Ensures subtitle segments read naturally
- Preserves original meaning — cleanup only, no paraphrasing

**Implementation:**
- Batch 10–20 segments per API call to reduce cost and latency
- Use Claude API via `anthropic` SDK
- System prompt: "You are a subtitle editor. Clean up this Swiss German transcription into proper, readable High German. Fix grammar and spelling. Do not change meaning or add content. Preserve segment numbering and timestamps exactly."
- Claude returns cleaned segments mapped to their original timestamps

**Cost estimate (20-minute video):**
- ~200 subtitle segments
- ~5–10 API calls in batches
- ~$0.02–0.10 total

**Bypass:** `--no-polish` flag skips this stage and outputs raw Whisper transcription.

### Stage 5: SRT Output

Standard SRT format:

```
1
00:00:01,000 --> 00:00:04,500
Guten Tag, mein Name ist Miro.

2
00:00:04,800 --> 00:00:08,200
Ich rufe an wegen unserer neuen Lösung.
```

## CLI Interface

```bash
# Basic usage
arbtitles transcribe video.mp4              # → video.srt

# Options
arbtitles transcribe video.mp4 -o out.srt   # custom output path
arbtitles transcribe video.mp4 --no-polish   # skip LLM cleanup
arbtitles transcribe audio.wav               # audio files work too
```

## Configuration

- `ANTHROPIC_API_KEY` environment variable for Claude API access
- Optional `.arbtitles.yml` config file for defaults:
  - `model`: Hugging Face model ID (default: `nizarmichaud/whisper-large-v3-turbo-swissgerman`)
  - `output_dir`: default output directory
  - `polish`: true/false (default: true)
- First run auto-downloads the Whisper model from Hugging Face (~1.5GB one-time)

## Tech Stack

- **Language:** Python 3.11+
- **CLI framework:** `click`
- **ASR:** `transformers` + `torch` (with MPS acceleration)
- **LLM:** `anthropic` SDK (Claude API)
- **Audio processing:** `ffmpeg` (external dependency)

## Error Handling

- Check `ffmpeg` is installed before running
- Validate input file exists and format is supported
- Graceful fallback if Claude API is unreachable: output raw transcription with a warning
- Clear error messages for common issues (missing API key, unsupported format, model download failure)

## Hardware Requirements

- **Target machine:** M4 MacBook Pro, 16GB RAM
- Whisper large-v3-turbo: ~1.5GB model, ~3-4GB total memory during inference
- MPS (Metal Performance Shaders) for GPU acceleration on Apple Silicon

## Upgrade Path (Approach C)

If accuracy is insufficient with the pre-trained model:
1. Record own voice reading known German texts in Züridütsch
2. Fine-tune Whisper on existing Swiss German datasets + personal recordings
3. Swap model path in config — architecture stays identical

## Available Datasets (for future fine-tuning)

- **STT4SG-350:** 343 hours, all dialect regions, Standard German annotations
- **SDS-200:** 200 hours, ~4,000 speakers, Standard German translations
- **Swiss Parliament Corpus (SPC_R):** 176 hours, Bernese parliamentary debates, CC BY 4.0
- **SRB-300:** 303 hours from Swiss German radio/TV broadcasts
- **SwissDial:** 26 hours studio-quality, 8 dialects including Züridütsch (ETH Zurich)

## Out of Scope

- Speaker diarization (who is talking)
- Real-time transcription
- Web UI (CLI only for now)
- Swiss German text output (High German only)
- Subtitle styling/formatting beyond standard SRT
