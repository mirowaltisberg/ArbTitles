#!/usr/bin/env python3
"""Compare transcription quality between two Whisper models."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from arbtitles.audio import extract_audio, check_ffmpeg
from arbtitles.transcribe import transcribe_audio, _model_cache
from arbtitles.srt import format_srt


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
        out_path.write_text(format_srt(segs), encoding="utf-8")
        print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python scripts/compare_models.py <audio_or_video_file>")
        sys.exit(1)
    run_comparison(sys.argv[1])
