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
