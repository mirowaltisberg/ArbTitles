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
