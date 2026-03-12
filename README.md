# ArbTitles

**Swiss German to High German subtitle generator.** Transcribes Schweizerdeutsch audio/video into clean, readable Hochdeutsch SRT subtitles.

Built for creators who record in Swiss German dialect and need professional High German subtitles for their content.

## How it works

```
Video/Audio (Swiss German) → Whisper ASR → Claude LLM Polish → .srt file
```

1. **Audio extraction** — ffmpeg normalizes input to 16kHz mono WAV
2. **Transcription** — Whisper (fine-tuned for Swiss German) generates timestamped segments
3. **LLM polish** — Claude corrects dialect leakage, ASR errors, and grammar into clean High German

## Quick start

```bash
# Install
pip install -e .

# Transcribe a video
arbtitles transcribe recording.mov

# Output: recording.srt

# Skip LLM polish (raw Whisper output only)
arbtitles transcribe recording.mov --no-polish
```

### Requirements

- Python 3.11+
- ffmpeg (`brew install ffmpeg`)
- `ANTHROPIC_API_KEY` environment variable (for LLM polish step)

## Configuration

ArbTitles looks for config in this order:
1. `.arbtitles.yml` in the current directory
2. `~/.config/arbtitles/config.yml`

```yaml
# Default values
model: "Flurin17/whisper-large-v3-turbo-swiss-german"
claude_model: "claude-sonnet-4-20250514"
polish: true
```

Override the Whisper model, Claude model, or disable polish entirely.

## What makes it good

**Swiss German-aware masterprompt** — The LLM polish step isn't a generic "fix grammar" prompt. It understands Swiss German phonetic patterns, knows that "Basque" is probably "Baustelle", that "vorbeschäftigt" means "voll beschäftigt", and that Swiss German speakers don't use "Sie" in casual conversation.

**Full-context correction** — Segments are sent to Claude all at once (up to 100 segments), so the LLM can use conversation flow to resolve ambiguous words.

**Native Whisper segmentation** — Uses Whisper's built-in timestamp generation via `model.generate(return_timestamps=True)` for natural segment boundaries.

## Model comparison

Compare the Swiss German fine-tuned model against base Whisper:

```bash
python scripts/compare_models.py recording.mov
```

Outputs a side-by-side terminal comparison and saves both `.srt` files.

## Development

```bash
# Set up
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Run tests
pytest -v
```

## License

MIT
