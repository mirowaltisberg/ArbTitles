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

**Model:** `Flurin17/whisper-large-v3-turbo-swiss-german`
- Full fine-tune of Whisper Large V3 Turbo on 350+ hours of Swiss German data (SwissDial, Swiss Parliament V2, ArchiMob Release 2, etc.)
- Covers all 8 major Swiss German dialect regions
- Architecturally efficient (fewer decoder layers), ~1.6GB at float16, fits comfortably in 16GB RAM
- Note: `nizarmichaud/whisper-large-v3-turbo-swissgerman` (17.5% WER, 65.0 BLEU) was taken down due to dataset licensing issues. Flurin17's model is the best available alternative.

**Runtime:**
- Local inference via `transformers` + `torch` with MPS (Apple Silicon) acceleration
- Use `torch.float16` dtype to halve memory usage (~1.6GB model weights vs. ~3.2GB at fp32)
- `pipeline("automatic-speech-recognition")` with `chunk_length_s=30`, `stride_length_s=5`
- Produces timestamped segments in rough German
- Stage-by-stage progress output: "Extracting audio... Transcribing... Polishing... Done."

**Model configurability:** The model path is configurable so it can be swapped to:
- `openai/whisper-large-v3` (baseline, no Swiss German fine-tuning)
- A custom fine-tuned model (future Approach C upgrade path)

### Stage 4: LLM Polish

**Purpose:** Clean up raw Whisper output into readable High German subtitles.

**What it does:**
- Fixes grammar and spelling errors from transcription
- Normalizes leaked Swiss German words into proper High German
- Ensures subtitle segments read naturally
- Preserves original meaning — cleanup only, no paraphrasing

**Model:** `claude-haiku-4-5-20251001` (fast, cheap, sufficient for text cleanup). Configurable in `.arbtitles.yml`.

**Implementation:**
- Batch 10–20 segments per API call to reduce cost and latency
- Use Claude API via `anthropic` SDK
- System prompt: "You are a subtitle editor. Clean up this Swiss German transcription into proper, readable High German. Fix grammar and spelling. Do not change meaning or add content. Keep each line under 42 characters, max 2 lines per segment. Return the exact same JSON structure."

**Request/response format:**
```json
// Request (user message)
{
  "segments": [
    {"index": 1, "start": "00:00:01,000", "end": "00:00:04,500", "text": "Grüezi, min Name isch Miro."},
    {"index": 2, "start": "00:00:04,800", "end": "00:00:08,200", "text": "Ich ruefe ah wäge eusere nöie Lösig."}
  ]
}

// Response
{
  "segments": [
    {"index": 1, "start": "00:00:01,000", "end": "00:00:04,500", "text": "Guten Tag, mein Name ist Miro."},
    {"index": 2, "start": "00:00:04,800", "end": "00:00:08,200", "text": "Ich rufe an wegen\nunserer neuen Lösung."}
  ]
}
```

**Cost estimate (20-minute video):**
- ~200 subtitle segments
- ~5–10 API calls in batches
- ~$0.02–0.10 total (using Haiku)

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
- Optional config file, searched in order: `./.arbtitles.yml` (project-local), `~/.config/arbtitles/config.yml` (global)
  - `model`: Hugging Face model ID (default: `Flurin17/whisper-large-v3-turbo-swiss-german`)
  - `claude_model`: Claude model for LLM polish (default: `claude-haiku-4-5-20251001`)
  - `output_dir`: default output directory
  - `polish`: true/false (default: true)
- First run auto-downloads the Whisper model from Hugging Face (~1.6GB one-time)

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
- Whisper large-v3-turbo: ~1.6GB model at float16, ~3-4GB total memory during inference
- MPS (Metal Performance Shaders) for GPU acceleration on Apple Silicon
- Use `torch.float16` dtype for inference to keep memory footprint manageable

## Upgrade Path (Approach C)

If accuracy is insufficient with the pre-trained model:
1. Record own voice reading known German texts in Züridütsch
2. Fine-tune Whisper on existing Swiss German datasets + personal recordings
3. Swap model path in config — architecture stays identical

## Available Datasets (for future fine-tuning)

- **STT4SG-350:** 343 hours, all dialect regions, Standard German annotations. META-SHARE NonCommercial NoRedistribution License — contact info@swissnlp.org for commercial use.
- **SDS-200:** 200 hours, ~4,000 speakers, Standard German translations. Check license before fine-tuning.
- **Swiss Parliament Corpus (SPC_R):** 176 hours, Bernese parliamentary debates. CC BY 4.0 — freely usable.
- **SRB-300:** 303 hours from Swiss German radio/TV broadcasts. Check license before fine-tuning.
- **SwissDial:** 26 hours studio-quality, 8 dialects including Züridütsch (ETH Zurich). Check license before fine-tuning.

**Note:** Some datasets have restrictive licenses. The `nizarmichaud` model was taken down due to dataset licensing issues. Always verify dataset licenses before fine-tuning.

## Out of Scope

- Speaker diarization (who is talking)
- Real-time transcription
- Web UI (CLI only for now)
- Swiss German text output (High German only)
- Subtitle styling/formatting beyond standard SRT
