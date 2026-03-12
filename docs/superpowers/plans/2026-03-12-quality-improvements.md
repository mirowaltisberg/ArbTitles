# ArbTitles Quality Improvements Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close the accuracy gap between ArbTitles and the Captions app by fixing segmentation, improving transcription, and adding a powerful LLM correction pass.

**Architecture:** Replace pipeline-based transcription with Whisper's native generate method; upgrade LLM polish to a two-pass full-context approach with a domain-specific masterprompt.

**Tech Stack:** transformers (WhisperProcessor, WhisperForConditionalGeneration), anthropic SDK, librosa

**Spec:** `docs/superpowers/specs/2026-03-12-arbtitles-design.md`

---

## Task A: Switch to Whisper's native `generate` method

Replaces the experimental `pipeline(chunk_length_s=...)` with Whisper's own long-form transcription, which handles segmentation natively via its sequential decoding mechanism.

**Files:**
- Modify: `src/arbtitles/transcribe.py`
- Modify: `tests/test_transcribe.py`

- [ ] **Step 1: Write failing test for new transcription approach**

Add to `tests/test_transcribe.py`:
```python
def test_transcribe_audio_uses_generate(mocker):
    """Verify we use model.generate instead of pipeline."""
    mock_processor = mocker.MagicMock()
    mock_model = mocker.MagicMock()

    # Mock processor output
    mock_inputs = mocker.MagicMock()
    mock_inputs.input_features = mocker.MagicMock()
    mock_processor.return_value = mock_inputs

    # Mock model.generate output
    mock_result = mocker.MagicMock()
    mock_model.generate.return_value = mock_result

    # Mock processor.batch_decode
    mock_processor.batch_decode.return_value = [" Test segment."]

    mocker.patch("arbtitles.transcribe.WhisperProcessor.from_pretrained", return_value=mock_processor)
    mocker.patch("arbtitles.transcribe.WhisperForConditionalGeneration.from_pretrained", return_value=mock_model)
    mocker.patch("arbtitles.transcribe.librosa.load", return_value=(mocker.MagicMock(), 16000))

    segments = transcribe_audio("/fake/audio.wav", model_id="test-model")
    mock_model.generate.assert_called_once()
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_transcribe.py::test_transcribe_audio_uses_generate -v
```

- [ ] **Step 3: Rewrite transcribe.py**

```python
import torch
import librosa
from pathlib import Path
from transformers import WhisperProcessor, WhisperForConditionalGeneration

_model_cache = {}


def _get_model_and_processor(model_id: str):
    """Load and cache Whisper model and processor."""
    if model_id not in _model_cache:
        processor = WhisperProcessor.from_pretrained(model_id)
        model = WhisperForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=torch.float32
        )
        model.eval()
        _model_cache[model_id] = (model, processor)
    return _model_cache[model_id]


def _format_timestamp(seconds: float) -> str:
    """Convert seconds to SRT timestamp format HH:MM:SS,mmm."""
    total_ms = round(seconds * 1000)
    millis = total_ms % 1000
    total_secs = total_ms // 1000
    hours = total_secs // 3600
    minutes = (total_secs % 3600) // 60
    secs = total_secs % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _raw_to_segments(raw: dict) -> list[dict]:
    """Convert raw Whisper output to our segment format."""
    segments = []
    for i, chunk in enumerate(raw["chunks"], start=1):
        start_time, end_time = chunk["timestamp"]
        if end_time is None:
            end_time = start_time
        segments.append({
            "index": i,
            "start": _format_timestamp(start_time),
            "end": _format_timestamp(end_time),
            "text": chunk["text"].strip(),
        })
    return segments


def transcribe_audio(audio_path: str | Path, model_id: str) -> list[dict]:
    """Transcribe audio file using Whisper's native generate method."""
    model, processor = _get_model_and_processor(model_id)

    # Load audio with librosa (handles any format, resamples to 16kHz)
    audio, sr = librosa.load(str(audio_path), sr=16000)

    # Process audio
    input_features = processor(
        audio, sampling_rate=sr, return_tensors="pt"
    ).input_features

    # Generate with timestamps using Whisper's native mechanism
    with torch.no_grad():
        predicted_ids = model.generate(
            input_features,
            language="de",
            task="transcribe",
            return_timestamps=True,
        )

    # Decode with timestamps
    result = processor.batch_decode(
        predicted_ids, output_offsets=True, skip_special_tokens=True
    )

    # Convert to our segment format
    # batch_decode with output_offsets returns list of dicts with 'text' and 'offsets'
    chunks = []
    if result and "offsets" in result[0]:
        for offset in result[0]["offsets"]:
            chunks.append({
                "timestamp": (offset["timestamp"][0], offset["timestamp"][1]),
                "text": offset["text"],
            })
    else:
        # Fallback: single segment with full text
        full_text = result[0]["text"] if result else ""
        chunks.append({
            "timestamp": (0.0, len(audio) / sr),
            "text": full_text,
        })

    return _raw_to_segments({"chunks": chunks})
```

- [ ] **Step 4: Add `librosa` to dependencies**

In `pyproject.toml`, add `"librosa>=0.10"` to dependencies.

- [ ] **Step 5: Run tests, fix any issues**

```bash
pip install -e ".[dev]" && pytest -v
```

- [ ] **Step 6: Test with real audio**

```bash
arbtitles transcribe /Users/miro/Downloads/Captions_94FC16.MOV -o /tmp/test_native.srt --no-polish
```

Compare segmentation against the Captions app output.

- [ ] **Step 7: Commit**

```bash
git add -A && git commit -m "feat: switch to Whisper native generate for better segmentation"
```

---

## Task B: Get LLM polish working

Verify the Claude API integration works end-to-end with a valid key.

- [ ] **Step 1: Test the polish step manually**

```bash
arbtitles transcribe /Users/miro/Downloads/Captions_94FC16.MOV -o /tmp/test_polished.srt
```

If 401 persists, debug the API key. If it works, compare polished vs raw output.

- [ ] **Step 2: Commit if any fixes needed**

---

## Task C: Masterprompt for Swiss German correction

Replace the simple system prompt with a domain-specific masterprompt that understands Swiss German → High German conversion patterns.

**Files:**
- Modify: `src/arbtitles/polish.py`
- Modify: `tests/test_polish.py`

- [ ] **Step 1: Replace SYSTEM_PROMPT with masterprompt**

```python
SYSTEM_PROMPT = """You are an expert Swiss German (Schweizerdeutsch) subtitle editor, specializing in converting Züridütsch speech transcriptions into clean, readable High German (Hochdeutsch) subtitles.

## Your Task
You receive JSON segments from a Whisper ASR model that transcribed Swiss German audio. The transcription contains:
- Swiss German words that leaked through (e.g. "isch" → "ist", "hät" → "hat", "chönne" → "können")
- ASR misrecognitions where Swiss German phonetics confused the model
- Grammar errors from dialect-to-standard conversion
- Wrong register (formal "Sie" when the speaker uses informal "du/ihr")

## Critical Rules
1. **Fix ASR misrecognitions using Swiss German phonetic knowledge.** Common patterns:
   - "ch" sounds misheard: "Basque" → "Baustelle", "geschlafen" → "geschafft"
   - Vowel shifts: "vorbeschäftigt" → "voll beschäftigt"
   - Number/word confusion: "4,90 Jahren" → "welcher Firma"
   - Compound words split wrong: "anwaltiges Vierbecken" → "am Abend ein Feedback geben"
   - Swiss German particles: "zwangt" → "fangt ... an", "wiele" → "wie viel"

2. **Preserve the speaker's register.** If the transcript mixes "Sie" and "du/ihr", normalize to informal "du/ihr" (Swiss German speakers almost never use "Sie" in casual conversation). Sales calls between Swiss Germans use "du/ihr".

3. **Keep subtitles natural and readable:**
   - Max 42 characters per line, max 2 lines per segment
   - Break at natural phrase boundaries
   - Remove filler words only if they hurt readability (keep "ähm" if it adds natural feel)

4. **Never invent content.** If a segment is unclear, clean up what you can and leave the rest. Don't add words that weren't spoken.

5. **Preserve timestamps exactly.** Only modify the "text" field.

6. **Use context across segments.** The segments are in order — use the conversation flow to resolve ambiguous words. This is a Swiss German sales/business phone call.

## Common Swiss German → High German Patterns
| Swiss German | High German | Note |
|---|---|---|
| isch | ist | Copula |
| hät/het | hat | Auxiliary |
| chönne/chöne | können | Modal |
| wele/weli | welche | Interrogative |
| z'Züri | in Zürich | Place |
| Baustell | Baustelle | Noun ending |
| gschafft | geschafft | Past participle |
| aluege | anschauen | Verb |
| am Morge | am Morgen | Time |
| öppis | etwas | Pronoun |
| nöd/nöt | nicht | Negation |
| etz/jetz | jetzt | Adverb |
| de/dä | der/dann | Article/adverb |

## Response Format
Return ONLY the JSON object with the same structure. No markdown fences, no explanation."""
```

- [ ] **Step 2: Update polish to send full context, not isolated batches**

Modify `polish_segments` to send ALL segments in one call when under 100 segments (most videos), falling back to large batches of 50 for longer content. This gives the LLM full conversation context.

```python
def polish_segments(
    segments: list[dict],
    claude_model: str,
    batch_size: int = 50,
) -> list[dict]:
    """Send segments to Claude API for High German cleanup."""
    client = anthropic.Anthropic()
    all_polished = []

    # Send all at once if under 100 segments (~10 min video)
    if len(segments) <= 100:
        batches = [segments]
    else:
        batches = _batch_segments(segments, batch_size)

    for batch in batches:
        response = client.messages.create(
            model=claude_model,
            max_tokens=8192,
            system=SYSTEM_PROMPT,
            messages=_build_messages(batch),
        )

        try:
            response_text = response.content[0].text
            fence_match = _FENCE_RE.search(response_text)
            if fence_match:
                response_text = fence_match.group(1)
            parsed = json.loads(response_text)
            polished_batch = parsed["segments"]
            if len(polished_batch) != len(batch):
                raise ValueError(f"Expected {len(batch)} segments, got {len(polished_batch)}")
            all_polished.extend(polished_batch)
        except (json.JSONDecodeError, KeyError, ValueError):
            all_polished.extend(batch)

    return all_polished
```

- [ ] **Step 3: Update config default to use Sonnet instead of Haiku**

In `config.py`, change default `claude_model` to `claude-sonnet-4-20250514`. Sonnet is much better at understanding context and Swiss German patterns than Haiku.

- [ ] **Step 4: Run with real audio and compare**

```bash
arbtitles transcribe /Users/miro/Downloads/Captions_94FC16.MOV -o /tmp/test_masterprompt.srt
```

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: masterprompt for Swiss German correction + full-context polish"
```

---

## Task D: Model comparison — Flurin17 vs base Whisper

Create a comparison script that runs both models on the same audio and outputs a side-by-side comparison.

**Files:**
- Create: `scripts/compare_models.py`

- [ ] **Step 1: Write comparison script**

```python
#!/usr/bin/env python3
"""Compare transcription quality between two Whisper models."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from arbtitles.audio import extract_audio, check_ffmpeg
from arbtitles.transcribe import transcribe_audio, _model_cache


def run_comparison(audio_path: str):
    check_ffmpeg()
    input_path = Path(audio_path)
    print(f"Input: {input_path.name}\n")

    # Extract audio once
    print("Extracting audio...")
    wav_path = extract_audio(input_path)

    models = {
        "Flurin17 (Swiss German fine-tune)": "Flurin17/whisper-large-v3-turbo-swiss-german",
        "OpenAI (base Whisper v3)": "openai/whisper-large-v3",
    }

    results = {}
    for label, model_id in models.items():
        print(f"\nTranscribing with {label}...")
        _model_cache.clear()  # clear cache to force reload
        segments = transcribe_audio(wav_path, model_id=model_id)
        results[label] = segments

    # Clean up
    wav_path.unlink(missing_ok=True)

    # Print side-by-side comparison
    max_segs = max(len(s) for s in results.values())
    labels = list(results.keys())

    print("\n" + "=" * 120)
    print(f"{'#':<4} | {'Timestamp':<30} | {labels[0]:<40} | {labels[1]:<40}")
    print("=" * 120)

    for i in range(max_segs):
        for j, label in enumerate(labels):
            segs = results[label]
            if i < len(segs):
                seg = segs[i]
                ts = f"{seg['start']} → {seg['end']}"
                text = seg['text'][:38]
                if j == 0:
                    print(f"{i+1:<4} | {ts:<30} | {text:<40} |", end=" ")
                else:
                    print(f"{text:<40}")
            else:
                if j == 0:
                    print(f"{i+1:<4} | {'—':<30} | {'—':<40} |", end=" ")
                else:
                    print(f"{'—':<40}")

    print("=" * 120)

    # Save both outputs
    for label, segs in results.items():
        safe_name = label.split("(")[0].strip().lower().replace(" ", "_")
        out_path = input_path.with_name(f"comparison_{safe_name}.srt")
        from arbtitles.srt import format_srt
        out_path.write_text(format_srt(segs), encoding="utf-8")
        print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python scripts/compare_models.py <audio_or_video_file>")
        sys.exit(1)
    run_comparison(sys.argv[1])
```

- [ ] **Step 2: Run comparison**

```bash
source .venv/bin/activate
python scripts/compare_models.py /Users/miro/Downloads/Captions_94FC16.MOV
```

Note: This will download the base Whisper large-v3 model (~3GB) on first run.

- [ ] **Step 3: Evaluate results and update default model if needed**

Compare both `.srt` files against the Captions app reference. If base Whisper wins, update `config.py` default. If Flurin17 wins, keep as-is.

- [ ] **Step 4: Commit**

```bash
git add scripts/ && git commit -m "feat: model comparison script for quality evaluation"
```

---

## Execution Order

A → C → B → D

- **A first**: fixes segmentation (biggest quality gap)
- **C second**: upgrades the prompt (ready for when API works)
- **B third**: verify polish works end-to-end
- **D last**: compare models to pick the best base
