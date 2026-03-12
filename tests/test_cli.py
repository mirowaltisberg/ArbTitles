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
