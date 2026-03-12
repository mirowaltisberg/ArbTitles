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


def test_transcribe_audio_calls_model(mocker):
    # Mock librosa.load to return a fake audio array
    fake_audio = mocker.MagicMock()
    mocker.patch("arbtitles.transcribe.librosa.load", return_value=(fake_audio, 16000))

    # Mock tokenizer.decode to return offsets format
    mock_tokenizer = mocker.MagicMock()
    mock_tokenizer.decode.return_value = {
        "text": " Test.",
        "offsets": [
            {"text": " Test.", "timestamp": (0.0, 2.0)},
        ],
    }

    # Mock processor (callable → returns input_features)
    mock_processor = mocker.MagicMock()
    mock_inputs = mocker.MagicMock()
    mock_inputs.input_features = mocker.MagicMock()
    mock_processor.return_value = mock_inputs
    mock_processor.tokenizer = mock_tokenizer

    # Mock model
    mock_model = mocker.MagicMock()
    fake_ids = mocker.MagicMock()
    fake_ids.__getitem__ = mocker.MagicMock(return_value=mocker.MagicMock())
    mock_model.generate.return_value = fake_ids

    mocker.patch(
        "arbtitles.transcribe._get_model",
        return_value=(mock_processor, mock_model),
    )

    segments = transcribe_audio("/fake/audio.wav", model_id="test-model")

    mock_model.generate.assert_called_once()
    mock_tokenizer.decode.assert_called_once()
    assert len(segments) == 1
    assert segments[0]["text"] == "Test."
