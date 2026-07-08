import requests
import base64
import json
from pipeline.styles import STYLE_PROMPTS, STYLE_TEMPERATURES, STYLE_EMOJIS

OLLAMA_URL = "http://localhost:11434"


def _check_ollama_running():
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


def build_prompt(style: str, transcript: str) -> str:
    """Build prompt that forces strict JSON output."""
    base_prompt = STYLE_PROMPTS[style].strip()

    if transcript:
        base_prompt += f'\n\nAudio transcript: "{transcript}"'

    # Force structured JSON output — no filler, no explanation
    base_prompt += """

You MUST respond in this exact JSON format only:
{
  "caption": "your caption text here"
}

No other text. No explanation. Just the JSON."""

    return base_prompt


def _parse_caption_from_response(text: str, style: str) -> str:
    """Extract caption from JSON response safely."""
    text = text.strip()

    # Try parsing as JSON first
    try:
        # Handle cases where model wraps in markdown code blocks
        if "```" in text:
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]

        data = json.loads(text)
        caption = data.get("caption", "").strip()
        if caption:
            return caption
    except (json.JSONDecodeError, KeyError):
        pass

    # Fallback — extract caption value manually
    if '"caption"' in text:
        try:
            start = text.index('"caption"') + len('"caption"')
            rest = text[start:].strip().lstrip(":").strip()
            if rest.startswith('"'):
                end = rest.index('"', 1)
                return rest[1:end].strip()
        except (ValueError, IndexError):
            pass

    # Last resort — return raw text cleaned up
    return text.strip().strip('"').strip("'")


def generate_caption_ollama(
    frames_b64: list,
    style: str,
    transcript: str = ""
) -> str:
    """Generate caption using Ollama + llava with structured JSON output."""
    if not _check_ollama_running():
        print("  [ERROR] Ollama not running.")
        return None

    prompt = build_prompt(style, transcript)

    # Convert frames to base64 strings
    images = []
    for frame in frames_b64:
        if isinstance(frame, bytes):
            images.append(base64.b64encode(frame).decode("utf-8"))
        elif isinstance(frame, str):
            images.append(frame)

    payload = {
        "model": "llava",
        "prompt": prompt,
        "images": images,
        "stream": False,
        "format": "json",        # ← forces JSON output mode
        "options": {
            "temperature": STYLE_TEMPERATURES[style],
            "num_predict": 200,  # enough for JSON + caption
            "stop": ["}"]        # stop after JSON closes
        }
    }

    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json=payload,
            timeout=120
        )
        response.raise_for_status()
        raw_text = response.json().get("response", "").strip()

        # Add closing brace if stop token removed it
        if raw_text and not raw_text.rstrip().endswith("}"):
            raw_text += "}"

        caption = _parse_caption_from_response(raw_text, style)
        emoji = STYLE_EMOJIS.get(style, "")
        print(f"  {emoji} [{style.upper()}] (Ollama/llava): {caption}")
        return caption

    except Exception as e:
        print(f"  [ERROR] Ollama vision failed for {style}: {e}")
        return None


def judge_caption_ollama(caption: str, style: str) -> tuple[int, str]:
    """Judge caption using gemma2:2b with structured JSON output."""
    if not _check_ollama_running():
        return 7, "Ollama not running."

    judge_prompt = f"""Rate this caption for the '{style}' style.

Caption: "{caption}"

Style requirements:
- formal: professional, factual, objective, no humor
- sarcastic: dry, ironic, deadpan wit
- humorous_tech: funny with tech/programming references
- humorous_non_tech: funny, relatable, no jargon

Respond in this exact JSON format only:
{{
  "score": 8,
  "feedback": "one sentence on how to improve"
}}"""

    payload = {
        "model": "gemma2:2b",
        "prompt": judge_prompt,
        "stream": False,
        "format": "json",        # ← forces JSON output
        "options": {
            "temperature": 0.1,
            "num_predict": 100
        }
    }

    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json=payload,
            timeout=60
        )
        raw = response.json().get("response", "{}").strip()

        # Parse JSON response
        try:
            if "```" in raw:
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            data = json.loads(raw)
            score = int(data.get("score", 7))
            feedback = str(data.get("feedback", "Looks good."))
            return score, feedback
        except (json.JSONDecodeError, ValueError):
            return 7, "Could not parse score."

    except Exception:
        return 7, "Could not evaluate."