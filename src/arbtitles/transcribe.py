import torch
import librosa
from pathlib import Path
from transformers import WhisperProcessor, WhisperForConditionalGeneration


_model_cache = {}


def _get_model(model_id: str):
    """Load and cache the Whisper processor and model."""
    if model_id not in _model_cache:
        processor = WhisperProcessor.from_pretrained(model_id)
        model = WhisperForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=torch.float32,
        )
        model.eval()
        _model_cache[model_id] = (processor, model)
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
    """Transcribe audio file to timestamped segments."""
    processor, model = _get_model(model_id)

    # Load audio at 16kHz (required by Whisper)
    audio, _ = librosa.load(str(audio_path), sr=16000)

    # Prepare input features (processes up to 30s chunks; for long audio the
    # model uses its own long-form decoding via timestamp tokens)
    inputs = processor(
        audio,
        sampling_rate=16000,
        return_tensors="pt",
    )
    input_features = inputs.input_features  # shape: (1, 80, 3000)

    # Generate with timestamp tokens using Whisper's native long-form decoding
    with torch.no_grad():
        predicted_ids = model.generate(
            input_features,
            return_timestamps=True,
            language="de",
            task="transcribe",
        )

    # Decode the token sequence; output_offsets=True extracts (text, timestamp)
    # pairs from the embedded timestamp tokens in the output
    decoded = processor.tokenizer.decode(predicted_ids[0], output_offsets=True)
    # decoded = {"text": "...", "offsets": [{"text": "...", "timestamp": (start, end)}, ...]}
    offsets = decoded.get("offsets", [])

    # Normalise into the format _raw_to_segments expects
    raw = {"chunks": [{"text": o["text"], "timestamp": o["timestamp"]} for o in offsets]}
    return _raw_to_segments(raw)
