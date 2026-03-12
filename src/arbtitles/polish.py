import json
import re
import anthropic


SYSTEM_PROMPT = (
    "You are a subtitle editor. Clean up this Swiss German transcription into "
    "proper, readable High German. Fix grammar and spelling. Do not change meaning "
    "or add content. Keep each line under 42 characters, max 2 lines per segment. "
    "Return the exact same JSON structure with only the 'text' field modified."
)

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def _batch_segments(segments: list[dict], batch_size: int = 15) -> list[list[dict]]:
    """Split segments into batches."""
    return [segments[i:i + batch_size] for i in range(0, len(segments), batch_size)]


def _build_messages(segments: list[dict]) -> list[dict]:
    """Build Claude API messages for a batch of segments."""
    return [{"role": "user", "content": json.dumps({"segments": segments})}]


def polish_segments(
    segments: list[dict],
    claude_model: str,
    batch_size: int = 15,
) -> list[dict]:
    """Send segments to Claude API for High German cleanup."""
    client = anthropic.Anthropic()
    all_polished = []

    for batch in _batch_segments(segments, batch_size):
        response = client.messages.create(
            model=claude_model,
            max_tokens=4096,
            system=SYSTEM_PROMPT,
            messages=_build_messages(batch),
        )

        try:
            response_text = response.content[0].text
            # Strip markdown code fences if present
            fence_match = _FENCE_RE.search(response_text)
            if fence_match:
                response_text = fence_match.group(1)
            parsed = json.loads(response_text)
            polished_batch = parsed["segments"]
            if len(polished_batch) != len(batch):
                raise ValueError(f"Expected {len(batch)} segments, got {len(polished_batch)}")
            all_polished.extend(polished_batch)
        except (json.JSONDecodeError, KeyError, ValueError):
            # Fallback: use original batch if LLM response is malformed
            all_polished.extend(batch)

    return all_polished
