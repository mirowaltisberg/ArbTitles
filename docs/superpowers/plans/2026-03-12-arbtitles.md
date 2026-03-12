# ArbTitles Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** CLI tool that converts Swiss German audio/video into High German SRT subtitles using a local Whisper model + Claude API polish.

**Architecture:** Four-stage pipeline — audio extraction (ffmpeg) → Whisper transcription (local HF model) → LLM polish (Claude Haiku) → SRT output. Each stage is an independent module with a clean interface. The CLI wires them together.

**Tech Stack:** Python 3.11+, click, transformers, torch (MPS), anthropic SDK, ffmpeg

**Spec:** `docs/superpowers/specs/2026-03-12-arbtitles-design.md`

---

## File Structure

```
arbtitles/
├── pyproject.toml              # Dependencies, CLI entry point, project metadata
├── src/
│   └── arbtitles/
│       ├── __init__.py         # Version only
│       ├── cli.py              # Click CLI: `transcribe` command, arg parsing, progress output
│       ├── audio.py            # ffmpeg audio extraction: input file → 16kHz mono WAV
│       ├── transcribe.py       # Whisper inference: WAV → list of timestamped segments
│       ├── polish.py           # Claude API: raw segments → polished High German segments
│       ├── srt.py              # SRT formatting: segments → .srt file content
│       └── config.py           # YAML config loading with defaults
├── tests/
│   ├── __init__.py
│   ├── test_srt.py
│   ├── test_config.py
│   ├── test_audio.py
│   ├── test_transcribe.py
│   ├── test_polish.py
│   └── test_cli.py
```

**Module boundaries:**
- Each module exposes one primary function (e.g., `extract_audio(input_path) → wav_path`)
- Segments are passed between stages as `list[dict]` with keys: `index`, `start`, `end`, `text`
- No module imports another module except `cli.py` which orchestrates all of them

---

## Chunk 1: Project Setup and Pure Logic Modules

### Task 1: Project scaffolding

**Files:**
- Create: `pyproject.toml`
- Create: `src/arbtitles/__init__.py`
- Create: `tests/__init__.py`

- [ ] **Step 1: Create pyproject.toml**

```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "arbtitles"
version = "0.1.0"
description = "Swiss German to High German subtitle generator"
requires-python = ">=3.11"
dependencies = [
    "click>=8.1",
    "transformers>=4.40",
    "torch>=2.2",
    "anthropic>=0.25",
    "pyyaml>=6.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.0",
    "pytest-mock>=3.12",
]

[project.scripts]
arbtitles = "arbtitles.cli:main"

[tool.hatch.build.targets.wheel]
packages = ["src/arbtitles"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

- [ ] **Step 2: Create __init__.py files**

`src/arbtitles/__init__.py`:
```python
__version__ = "0.1.0"
```

`tests/__init__.py`: empty file.

- [ ] **Step 3: Create virtual environment and install**

```bash
cd /Users/miro/Desktop/Personal_Projects/ArbTitles
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Expected: installs successfully, `arbtitles` command available (will fail since `cli.py` doesn't exist yet — that's fine).

- [ ] **Step 4: Verify pytest runs**

```bash
pytest --co
```

Expected: "no tests ran" or similar — confirms pytest is configured.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml src/ tests/__init__.py
git commit -m "feat: project scaffolding with dependencies"
```

---

### Task 2: SRT formatter

The simplest module — pure logic, no external dependencies. Takes a list of segments and produces SRT-formatted text.

**Files:**
- Create: `src/arbtitles/srt.py`
- Create: `tests/test_srt.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_srt.py`:
```python
from arbtitles.srt import format_srt


def test_single_segment():
    segments = [
        {"index": 1, "start": "00:00:01,000", "end": "00:00:04,500", "text": "Guten Tag."}
    ]
    result = format_srt(segments)
    assert result == "1\n00:00:01,000 --> 00:00:04,500\nGuten Tag.\n"


def test_multiple_segments():
    segments = [
        {"index": 1, "start": "00:00:01,000", "end": "00:00:04,500", "text": "Guten Tag."},
        {"index": 2, "start": "00:00:05,000", "end": "00:00:08,200", "text": "Wie geht es Ihnen?"},
    ]
    result = format_srt(segments)
    expected = (
        "1\n00:00:01,000 --> 00:00:04,500\nGuten Tag.\n"
        "\n"
        "2\n00:00:05,000 --> 00:00:08,200\nWie geht es Ihnen?\n"
    )
    assert result == expected


def test_multiline_text():
    segments = [
        {"index": 1, "start": "00:00:01,000", "end": "00:00:04,500", "text": "Erste Zeile\nZweite Zeile"}
    ]
    result = format_srt(segments)
    assert "Erste Zeile\nZweite Zeile" in result


def test_empty_segments():
    assert format_srt([]) == ""
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_srt.py -v
```

Expected: FAIL — `ModuleNotFoundError: No module named 'arbtitles.srt'`

- [ ] **Step 3: Write implementation**

`src/arbtitles/srt.py`:
```python
def format_srt(segments: list[dict]) -> str:
    """Format segments into SRT subtitle format."""
    blocks = []
    for seg in segments:
        block = f"{seg['index']}\n{seg['start']} --> {seg['end']}\n{seg['text']}\n"
        blocks.append(block)
    return "\n".join(blocks)
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_srt.py -v
```

Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add src/arbtitles/srt.py tests/test_srt.py
git commit -m "feat: SRT formatter with tests"
```

---

### Task 3: Config loader

Loads config from YAML files with sensible defaults. Pure logic + file reading.

**Files:**
- Create: `src/arbtitles/config.py`
- Create: `tests/test_config.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_config.py`:
```python
import os
from pathlib import Path
from arbtitles.config import load_config

DEFAULTS = {
    "model": "Flurin17/whisper-large-v3-turbo-swiss-german",
    "claude_model": "claude-haiku-4-5-20251001",
    "polish": True,
}


def test_defaults_when_no_config_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = load_config()
    assert config["model"] == DEFAULTS["model"]
    assert config["claude_model"] == DEFAULTS["claude_model"]
    assert config["polish"] is True


def test_local_config_overrides_defaults(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config_file = tmp_path / ".arbtitles.yml"
    config_file.write_text("model: openai/whisper-large-v3\npolish: false\n")
    config = load_config()
    assert config["model"] == "openai/whisper-large-v3"
    assert config["polish"] is False
    assert config["claude_model"] == DEFAULTS["claude_model"]  # unchanged


def test_global_config_used_when_no_local(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    global_dir = tmp_path / ".config" / "arbtitles"
    global_dir.mkdir(parents=True)
    (global_dir / "config.yml").write_text("claude_model: claude-sonnet-4-20250514\n")
    monkeypatch.setenv("HOME", str(tmp_path))
    config = load_config()
    assert config["claude_model"] == "claude-sonnet-4-20250514"
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_config.py -v
```

Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Write implementation**

`src/arbtitles/config.py`:
```python
from pathlib import Path
import yaml


DEFAULTS = {
    "model": "Flurin17/whisper-large-v3-turbo-swiss-german",
    "claude_model": "claude-haiku-4-5-20251001",
    "polish": True,
}


def load_config() -> dict:
    """Load config from YAML file, falling back to defaults."""
    config = dict(DEFAULTS)

    config_path = _find_config_file()
    if config_path:
        with open(config_path) as f:
            user_config = yaml.safe_load(f) or {}
        config.update(user_config)

    return config


def _find_config_file() -> Path | None:
    """Search for config file: local first, then global."""
    local = Path(".arbtitles.yml")
    if local.exists():
        return local

    global_path = Path.home() / ".config" / "arbtitles" / "config.yml"
    if global_path.exists():
        return global_path

    return None
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_config.py -v
```

Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add src/arbtitles/config.py tests/test_config.py
git commit -m "feat: YAML config loader with defaults"
```

---

## Chunk 2: Audio Extraction and Transcription

### Task 4: Audio extraction

Wraps ffmpeg to extract and normalize audio from video/audio files.

**Files:**
- Create: `src/arbtitles/audio.py`
- Create: `tests/test_audio.py`

**Note:** Tests use `subprocess` mocking since we don't want to require ffmpeg in CI. One integration test validates the real ffmpeg path.

- [ ] **Step 1: Write the failing tests**

`tests/test_audio.py`:
```python
import subprocess
from pathlib import Path
from arbtitles.audio import extract_audio, check_ffmpeg, SUPPORTED_FORMATS


def test_supported_formats_include_video_and_audio():
    assert ".mp4" in SUPPORTED_FORMATS
    assert ".mov" in SUPPORTED_FORMATS
    assert ".wav" in SUPPORTED_FORMATS
    assert ".mp3" in SUPPORTED_FORMATS
    assert ".xyz" not in SUPPORTED_FORMATS


def test_extract_audio_rejects_unsupported_format(tmp_path):
    bad_file = tmp_path / "file.xyz"
    bad_file.touch()
    try:
        extract_audio(bad_file)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "Unsupported" in str(e)


def test_extract_audio_rejects_missing_file(tmp_path):
    try:
        extract_audio(tmp_path / "nonexistent.mp4")
        assert False, "Should have raised FileNotFoundError"
    except FileNotFoundError:
        pass


def test_extract_audio_builds_correct_ffmpeg_command(tmp_path, mocker):
    input_file = tmp_path / "video.mp4"
    input_file.touch()
    mock_run = mocker.patch("arbtitles.audio.subprocess.run")
    mock_run.return_value = subprocess.CompletedProcess(args=[], returncode=0)

    result = extract_audio(input_file)

    mock_run.assert_called_once()
    cmd = mock_run.call_args[0][0]
    assert cmd[0] == "ffmpeg"
    assert "-ar" in cmd
    assert "16000" in cmd
    assert "-ac" in cmd
    assert "1" in cmd
    assert str(result).endswith(".wav")


def test_check_ffmpeg_raises_when_missing(mocker):
    mocker.patch("arbtitles.audio.shutil.which", return_value=None)
    try:
        check_ffmpeg()
        assert False, "Should have raised"
    except RuntimeError as e:
        assert "ffmpeg" in str(e)
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_audio.py -v
```

Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Write implementation**

`src/arbtitles/audio.py`:
```python
import shutil
import subprocess
import tempfile
from pathlib import Path


SUPPORTED_FORMATS = {".mp4", ".mov", ".mkv", ".wav", ".mp3", ".m4a", ".flac"}


def check_ffmpeg() -> None:
    """Raise RuntimeError if ffmpeg is not installed."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "ffmpeg is not installed. Install it with: brew install ffmpeg"
        )


def extract_audio(input_path: Path, output_path: Path | None = None) -> Path:
    """Extract and normalize audio to 16kHz mono WAV."""
    input_path = Path(input_path)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    if input_path.suffix.lower() not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported format: {input_path.suffix}. "
            f"Supported: {', '.join(sorted(SUPPORTED_FORMATS))}"
        )

    if output_path is None:
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.close()
        output_path = Path(tmp.name)

    subprocess.run(
        [
            "ffmpeg", "-i", str(input_path),
            "-ar", "16000",
            "-ac", "1",
            "-c:a", "pcm_s16le",
            "-y",
            str(output_path),
        ],
        capture_output=True,
        check=True,
    )

    return output_path
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_audio.py -v
```

Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add src/arbtitles/audio.py tests/test_audio.py
git commit -m "feat: audio extraction via ffmpeg"
```

---

### Task 5: Whisper transcription

Loads the Swiss German Whisper model and transcribes audio to timestamped segments.

**Files:**
- Create: `src/arbtitles/transcribe.py`
- Create: `tests/test_transcribe.py`

**Note:** We mock the transformers pipeline in unit tests to avoid downloading the 1.6GB model. The actual model loading is tested manually or in integration tests.

- [ ] **Step 1: Write the failing tests**

`tests/test_transcribe.py`:
```python
from arbtitles.transcribe import transcribe_audio, _raw_to_segments, _format_timestamp


def test_format_timestamp_zero():
    assert _format_timestamp(0.0) == "00:00:00,000"


def test_format_timestamp_simple():
    assert _format_timestamp(3.5) == "00:00:03,500"


def test_format_timestamp_minutes():
    assert _format_timestamp(65.123) == "00:01:05,123"


def test_format_timestamp_hours():
    assert _format_timestamp(3661.5) == "01:01:01,500"


def test_raw_to_segments_converts_whisper_output():
    raw = {
        "chunks": [
            {"timestamp": (0.0, 3.5), "text": " Grüezi mitenand."},
            {"timestamp": (3.8, 7.2), "text": " Wie gaats?"},
        ]
    }
    segments = _raw_to_segments(raw)
    assert len(segments) == 2
    assert segments[0] == {
        "index": 1,
        "start": "00:00:00,000",
        "end": "00:00:03,500",
        "text": "Grüezi mitenand.",
    }
    assert segments[1] == {
        "index": 2,
        "start": "00:00:03,800",
        "end": "00:00:07,200",
        "text": "Wie gaats?",
    }


def test_raw_to_segments_handles_none_end_timestamp():
    """Whisper sometimes returns None for the last chunk's end timestamp."""
    raw = {
        "chunks": [
            {"timestamp": (10.0, None), "text": " Tschüss."},
        ]
    }
    segments = _raw_to_segments(raw)
    assert segments[0]["end"] == "00:00:10,000"


def test_raw_to_segments_strips_whitespace():
    raw = {
        "chunks": [
            {"timestamp": (0.0, 1.0), "text": "  Hello  "},
        ]
    }
    segments = _raw_to_segments(raw)
    assert segments[0]["text"] == "Hello"


def test_transcribe_audio_calls_pipeline(mocker):
    mock_pipeline = mocker.MagicMock()
    mock_pipeline.return_value = {
        "chunks": [
            {"timestamp": (0.0, 2.0), "text": " Test."},
        ]
    }
    mocker.patch("arbtitles.transcribe._get_pipeline", return_value=mock_pipeline)

    segments = transcribe_audio("/fake/audio.wav", model_id="test-model")

    mock_pipeline.assert_called_once()
    assert len(segments) == 1
    assert segments[0]["text"] == "Test."
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_transcribe.py -v
```

Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Write implementation**

`src/arbtitles/transcribe.py`:
```python
import torch
from pathlib import Path
from transformers import pipeline


_pipeline_cache = {}


def _get_pipeline(model_id: str):
    """Load and cache the Whisper pipeline."""
    if model_id not in _pipeline_cache:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        _pipeline_cache[model_id] = pipeline(
            "automatic-speech-recognition",
            model=model_id,
            torch_dtype=torch.float16,
            device=device,
        )
    return _pipeline_cache[model_id]


def _format_timestamp(seconds: float) -> str:
    """Convert seconds to SRT timestamp format HH:MM:SS,mmm."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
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
    """Transcribe audio file to timestamped segments."""
    pipe = _get_pipeline(model_id)
    raw = pipe(
        str(audio_path),
        chunk_length_s=30,
        stride_length_s=5,
        return_timestamps=True,
        generate_kwargs={"language": "de", "task": "transcribe"},
    )
    return _raw_to_segments(raw)
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_transcribe.py -v
```

Expected: 8 passed.

- [ ] **Step 5: Commit**

```bash
git add src/arbtitles/transcribe.py tests/test_transcribe.py
git commit -m "feat: Whisper transcription with timestamp conversion"
```

---

## Chunk 3: LLM Polish, CLI, and Integration

### Task 6: LLM polish

Sends raw segments to Claude API for High German cleanup.

**Files:**
- Create: `src/arbtitles/polish.py`
- Create: `tests/test_polish.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_polish.py`:
```python
import json
from arbtitles.polish import polish_segments, _build_messages, SYSTEM_PROMPT, _batch_segments


def test_build_messages_creates_correct_structure():
    segments = [
        {"index": 1, "start": "00:00:01,000", "end": "00:00:04,500", "text": "Grüezi."},
    ]
    messages = _build_messages(segments)
    assert messages[0]["role"] == "user"
    payload = json.loads(messages[0]["content"])
    assert payload["segments"] == segments


def test_batch_segments_splits_correctly():
    segments = [{"index": i, "start": "00:00:00,000", "end": "00:00:01,000", "text": f"Seg {i}"} for i in range(1, 26)]
    batches = _batch_segments(segments, batch_size=10)
    assert len(batches) == 3
    assert len(batches[0]) == 10
    assert len(batches[1]) == 10
    assert len(batches[2]) == 5


def test_polish_segments_calls_api_and_returns_cleaned(mocker):
    input_segments = [
        {"index": 1, "start": "00:00:01,000", "end": "00:00:04,500", "text": "Grüezi."},
    ]
    cleaned = [
        {"index": 1, "start": "00:00:01,000", "end": "00:00:04,500", "text": "Guten Tag."},
    ]

    mock_client = mocker.MagicMock()
    mock_response = mocker.MagicMock()
    mock_response.content = [mocker.MagicMock(text=json.dumps({"segments": cleaned}))]
    mock_client.messages.create.return_value = mock_response
    mocker.patch("arbtitles.polish.anthropic.Anthropic", return_value=mock_client)

    result = polish_segments(input_segments, claude_model="claude-haiku-4-5-20251001")

    assert result == cleaned
    mock_client.messages.create.assert_called_once()


def test_polish_segments_reassembles_batches(mocker):
    input_segments = [
        {"index": i, "start": "00:00:00,000", "end": "00:00:01,000", "text": f"Seg {i}"}
        for i in range(1, 6)
    ]

    mock_client = mocker.MagicMock()

    def fake_create(**kwargs):
        user_msg = kwargs["messages"][0]["content"]
        payload = json.loads(user_msg)
        resp = mocker.MagicMock()
        resp.content = [mocker.MagicMock(text=json.dumps({"segments": payload["segments"]}))]
        return resp

    mock_client.messages.create.side_effect = fake_create
    mocker.patch("arbtitles.polish.anthropic.Anthropic", return_value=mock_client)

    result = polish_segments(input_segments, claude_model="test", batch_size=2)

    assert len(result) == 5
    assert result[0]["index"] == 1
    assert result[4]["index"] == 5
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_polish.py -v
```

Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Write implementation**

`src/arbtitles/polish.py`:
```python
import json
import anthropic


SYSTEM_PROMPT = (
    "You are a subtitle editor. Clean up this Swiss German transcription into "
    "proper, readable High German. Fix grammar and spelling. Do not change meaning "
    "or add content. Keep each line under 42 characters, max 2 lines per segment. "
    "Return the exact same JSON structure with only the 'text' field modified."
)


def _batch_segments(segments: list[dict], batch_size: int = 15) -> list[list[dict]]:
    """Split segments into batches."""
    return [segments[i:i + batch_size] for i in range(0, len(segments), batch_size)]


def _build_messages(segments: list[dict]) -> list[dict]:
    """Build Claude API messages for a batch of segments."""
    return [{"role": "user", "content": json.dumps({"segments": segments})}]


def polish_segments(
    segments: list[dict],
    claude_model: str,
    batch_size: int = 15,
) -> list[dict]:
    """Send segments to Claude API for High German cleanup."""
    client = anthropic.Anthropic()
    all_polished = []

    for batch in _batch_segments(segments, batch_size):
        response = client.messages.create(
            model=claude_model,
            max_tokens=4096,
            system=SYSTEM_PROMPT,
            messages=_build_messages(batch),
        )

        response_text = response.content[0].text
        parsed = json.loads(response_text)
        all_polished.extend(parsed["segments"])

    return all_polished
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_polish.py -v
```

Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add src/arbtitles/polish.py tests/test_polish.py
git commit -m "feat: LLM polish via Claude API with batching"
```

---

### Task 7: CLI wiring

Wires all modules together behind the `arbtitles transcribe` command.

**Files:**
- Create: `src/arbtitles/cli.py`
- Create: `tests/test_cli.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_cli.py`:
```python
from click.testing import CliRunner
from arbtitles.cli import main


def test_transcribe_missing_file():
    runner = CliRunner()
    result = runner.invoke(main, ["transcribe", "nonexistent.mp4"])
    assert result.exit_code != 0
    assert "does not exist" in result.output.lower()


def test_transcribe_unsupported_format(tmp_path):
    bad_file = tmp_path / "file.xyz"
    bad_file.touch()
    runner = CliRunner()
    result = runner.invoke(main, ["transcribe", str(bad_file)])
    assert result.exit_code != 0
    assert "unsupported format" in result.output.lower()


def test_transcribe_end_to_end(tmp_path, mocker):
    """Mock all stages and verify the CLI wires them together."""
    input_file = tmp_path / "video.mp4"
    input_file.touch()
    output_file = tmp_path / "video.srt"

    mocker.patch("arbtitles.cli.check_ffmpeg")
    mocker.patch("arbtitles.cli.extract_audio", return_value=tmp_path / "audio.wav")
    mocker.patch(
        "arbtitles.cli.transcribe_audio",
        return_value=[
            {"index": 1, "start": "00:00:00,000", "end": "00:00:02,000", "text": "Hallo."},
        ],
    )
    mocker.patch(
        "arbtitles.cli.polish_segments",
        return_value=[
            {"index": 1, "start": "00:00:00,000", "end": "00:00:02,000", "text": "Hallo."},
        ],
    )

    runner = CliRunner()
    result = runner.invoke(main, ["transcribe", str(input_file), "-o", str(output_file)])

    assert result.exit_code == 0
    assert output_file.exists()
    content = output_file.read_text()
    assert "Hallo." in content
    assert "00:00:00,000 --> 00:00:02,000" in content


def test_transcribe_graceful_fallback_on_polish_failure(tmp_path, mocker):
    """When Claude API fails, CLI should output raw transcription with a warning."""
    input_file = tmp_path / "video.mp4"
    input_file.touch()
    output_file = tmp_path / "video.srt"

    mocker.patch("arbtitles.cli.check_ffmpeg")
    mocker.patch("arbtitles.cli.extract_audio", return_value=tmp_path / "audio.wav")
    mocker.patch(
        "arbtitles.cli.transcribe_audio",
        return_value=[
            {"index": 1, "start": "00:00:00,000", "end": "00:00:02,000", "text": "Raw text."},
        ],
    )
    mocker.patch("arbtitles.cli.polish_segments", side_effect=Exception("API unreachable"))

    runner = CliRunner()
    result = runner.invoke(main, ["transcribe", str(input_file), "-o", str(output_file)])

    assert result.exit_code == 0
    assert output_file.exists()
    assert "Raw text." in output_file.read_text()
    assert "warning" in result.output.lower() or "failed" in result.output.lower()


def test_transcribe_no_polish_skips_llm(tmp_path, mocker):
    input_file = tmp_path / "video.mp4"
    input_file.touch()

    mocker.patch("arbtitles.cli.check_ffmpeg")
    mocker.patch("arbtitles.cli.extract_audio", return_value=tmp_path / "audio.wav")
    mocker.patch(
        "arbtitles.cli.transcribe_audio",
        return_value=[
            {"index": 1, "start": "00:00:00,000", "end": "00:00:02,000", "text": "Raw."},
        ],
    )
    mock_polish = mocker.patch("arbtitles.cli.polish_segments")

    runner = CliRunner()
    result = runner.invoke(main, ["transcribe", str(input_file), "--no-polish", "-o", str(tmp_path / "out.srt")])

    assert result.exit_code == 0
    mock_polish.assert_not_called()
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_cli.py -v
```

Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Write implementation**

`src/arbtitles/cli.py`:
```python
from pathlib import Path
import click

from arbtitles.audio import extract_audio, check_ffmpeg, SUPPORTED_FORMATS
from arbtitles.transcribe import transcribe_audio
from arbtitles.polish import polish_segments
from arbtitles.srt import format_srt
from arbtitles.config import load_config


@click.group()
def main():
    """ArbTitles — Swiss German subtitle generator."""
    pass


@main.command()
@click.argument("input_file", type=click.Path(exists=True))
@click.option("-o", "--output", "output_path", type=click.Path(), default=None, help="Output SRT file path")
@click.option("--no-polish", is_flag=True, default=False, help="Skip LLM cleanup, output raw transcription")
def transcribe(input_file: str, output_path: str | None, no_polish: bool):
    """Transcribe a Swiss German audio/video file to High German subtitles."""
    input_path = Path(input_file)
    config = load_config()

    # Validate format
    if input_path.suffix.lower() not in SUPPORTED_FORMATS:
        raise click.ClickException(
            f"Unsupported format '{input_path.suffix}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_FORMATS))}"
        )

    # Default output path
    if output_path is None:
        output_path = input_path.with_suffix(".srt")
    else:
        output_path = Path(output_path)

    # Check ffmpeg
    try:
        check_ffmpeg()
    except RuntimeError as e:
        raise click.ClickException(str(e))

    # Stage 1: Extract audio
    click.echo("Extracting audio...")
    wav_path = extract_audio(input_path)

    try:
        # Stage 2: Transcribe
        click.echo("Transcribing...")
        segments = transcribe_audio(wav_path, model_id=config["model"])

        # Stage 3: Polish (optional)
        if not no_polish and config.get("polish", True):
            click.echo("Polishing subtitles...")
            try:
                segments = polish_segments(segments, claude_model=config["claude_model"])
            except Exception as e:
                click.echo(f"Warning: LLM polish failed ({e}). Using raw transcription.", err=True)

        # Stage 4: Write SRT
        srt_content = format_srt(segments)
        output_path.write_text(srt_content, encoding="utf-8")
        click.echo(f"Done. Subtitles saved to {output_path}")
    finally:
        # Clean up temp WAV file
        if wav_path.exists():
            wav_path.unlink()
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_cli.py -v
```

Expected: 5 passed.

- [ ] **Step 5: Run full test suite**

```bash
pytest -v
```

Expected: All tests pass (29 total across all test files).

- [ ] **Step 6: Commit**

```bash
git add src/arbtitles/cli.py tests/test_cli.py
git commit -m "feat: CLI wiring with transcribe command"
```

---

### Task 8: Manual integration test

This is a manual test to verify the full pipeline works end-to-end with a real file.

- [ ] **Step 1: Verify CLI entry point works**

```bash
arbtitles --help
arbtitles transcribe --help
```

Expected: help text displays correctly with all options.

- [ ] **Step 2: Test with a real video/audio file**

```bash
# Export a short (30-60 second) clip from CapCut
arbtitles transcribe /path/to/test-clip.mp4
```

Expected: Model downloads on first run (~1.6GB), then produces a `.srt` file.

- [ ] **Step 3: Verify SRT output quality**

Open the generated `.srt` file. Check:
- Timestamps look reasonable
- German text is readable (not garbled)
- Segment breaks make sense

- [ ] **Step 4: Test --no-polish flag**

```bash
arbtitles transcribe /path/to/test-clip.mp4 --no-polish -o raw.srt
```

Compare `raw.srt` vs the polished version to see the LLM cleanup effect.

- [ ] **Step 5: Import into CapCut**

Import the `.srt` file into CapCut and verify subtitles align with the video.

- [ ] **Step 6: Final commit**

```bash
git add -A
git commit -m "feat: ArbTitles v0.1.0 — Swiss German subtitle generator"
```
