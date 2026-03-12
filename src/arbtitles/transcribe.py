import torch
from pathlib import Path
from transformers import pipeline


_pipeline_cache = {}


def _get_pipeline(model_id: str):
    """Load and cache the Whisper pipeline."""
    if model_id not in _pipeline_cache:
        # MPS has known issues with Whisper beam search, so use CPU
        # float32 is more stable for CPU inference
        _pipeline_cache[model_id] = pipeline(
            "automatic-speech-recognition",
            model=model_id,
            torch_dtype=torch.float32,
            device="cpu",
        )
    return _pipeline_cache[model_id]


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
