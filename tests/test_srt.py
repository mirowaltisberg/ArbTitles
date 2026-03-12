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
