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
        try:
            wav_path.unlink(missing_ok=True)
        except Exception:
            pass
