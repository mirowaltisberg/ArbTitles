def format_srt(segments: list[dict]) -> str:
    """Format segments into SRT subtitle format."""
    blocks = []
    for seg in segments:
        block = f"{seg['index']}\n{seg['start']} --> {seg['end']}\n{seg['text']}\n"
        blocks.append(block)
    return "\n".join(blocks)
