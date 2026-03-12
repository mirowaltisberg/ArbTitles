import json
import re
import anthropic


SYSTEM_PROMPT = """You are an expert Swiss German (Schweizerdeutsch) subtitle editor, specializing in converting Züridütsch speech transcriptions into clean, readable High German (Hochdeutsch) subtitles.

## Your Task
You receive JSON segments from a Whisper ASR model that transcribed Swiss German audio. The transcription contains:
- Swiss German words that leaked through (e.g. "isch" → "ist", "hät" → "hat", "chönne" → "können")
- ASR misrecognitions where Swiss German phonetics confused the model
- Grammar errors from dialect-to-standard conversion
- Wrong register (formal "Sie" when the speaker uses informal "du/ihr")

## Critical Rules
1. **Fix ASR misrecognitions using Swiss German phonetic knowledge.** Common patterns:
   - "ch" sounds misheard: "Basque" → "Baustelle", "geschlafen" → "geschafft"
   - Vowel shifts: "vorbeschäftigt" → "voll beschäftigt"
   - Number/word confusion: "4,90 Jahren" → "welcher Firma"
   - Compound words split wrong: "anwaltiges Vierbecken" → "am Abend ein Feedback geben"
   - Swiss German particles: "zwangt" → "fangt ... an", "wiele" → "wie viel"

2. **Preserve the speaker's register.** If the transcript mixes "Sie" and "du/ihr", normalize to informal "du/ihr" (Swiss German speakers almost never use "Sie" in casual conversation). Sales calls between Swiss Germans use "du/ihr".

3. **Keep subtitles natural and readable:**
   - Max 42 characters per line, max 2 lines per segment
   - Break at natural phrase boundaries
   - Remove filler words only if they hurt readability (keep "ähm" if it adds natural feel)

4. **Never invent content.** If a segment is unclear, clean up what you can and leave the rest. Don't add words that weren't spoken.

5. **Preserve timestamps exactly.** Only modify the "text" field.

6. **Use context across segments.** The segments are in order — use the conversation flow to resolve ambiguous words. This is a Swiss German sales/business phone call.

## Common Swiss German → High German Patterns
| Swiss German | High German | Note |
|---|---|---|
| isch | ist | Copula |
| hät/het | hat | Auxiliary |
| chönne/chöne | können | Modal |
| wele/weli | welche | Interrogative |
| z'Züri | in Zürich | Place |
| Baustell | Baustelle | Noun ending |
| gschafft | geschafft | Past participle |
| aluege | anschauen | Verb |
| am Morge | am Morgen | Time |
| öppis | etwas | Pronoun |
| nöd/nöt | nicht | Negation |
| etz/jetz | jetzt | Adverb |
| de/dä | der/dann | Article/adverb |

## Response Format
Return ONLY the JSON object with the same structure. No markdown fences, no explanation."""

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def _batch_segments(segments: list[dict], batch_size: int = 50) -> list[list[dict]]:
    """Split segments into batches."""
    return [segments[i:i + batch_size] for i in range(0, len(segments), batch_size)]


def _build_messages(segments: list[dict]) -> list[dict]:
    """Build Claude API messages for a batch of segments."""
    return [{"role": "user", "content": json.dumps({"segments": segments})}]


def polish_segments(
    segments: list[dict],
    claude_model: str,
    batch_size: int = 50,
) -> list[dict]:
    """Send segments to Claude API for High German cleanup."""
    client = anthropic.Anthropic()
    all_polished = []

    # Send all at once if under 100 segments (~10 min video)
    if len(segments) <= 100:
        batches = [segments]
    else:
        batches = _batch_segments(segments, batch_size)

    for batch in batches:
        response = client.messages.create(
            model=claude_model,
            max_tokens=8192,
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
