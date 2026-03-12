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
