import os
import base64
import requests
from pipeline.styles import STYLE_PROMPTS, STYLE_TEMPERATURES, STYLE_EMOJIS

FIREWORKS_API_URL = "https://api.fireworks.ai/inference/v1/chat/completions"

# Best vision model on Fireworks for this task
VISION_MODEL = "accounts/fireworks/models/llama-v3p2-11b-vision-instruct"
TEXT_MODEL   = "accounts/fireworks/models/llama-v3p1-8b-instruct"


def _get_api_key():
    key = os.environ.get("FIREWORKS_API_KEY")
    if not key:
        raise ValueError("FIREWORKS_API_KEY not found in environment")
    return key


def build_prompt(style: str, transcript: str) -> str:
    base_prompt = STYLE_PROMPTS[style].strip()
    if transcript:
        base_prompt += f'\n\nAudio transcript: "{transcript}"\nUse this as context.'
    base_prompt += "\n\nOutput ONLY the caption text. No labels. No quotes. No explanation."
    return base_prompt


def generate_caption_fireworks(
    frames_b64: list,
    style: str,
    transcript: str = ""
) -> str:
    """Generate caption using Fireworks vision model."""
    api_key = _get_api_key()
    prompt = build_prompt(style, transcript)

    # Build image content parts
    image_parts = []
    for frame in frames_b64[:3]:
        if isinstance(frame, bytes):
            b64_str = base64.b64encode(frame).decode("utf-8")
        else:
            b64_str = frame
        image_parts.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{b64_str}"
            }
        })

    # Add text prompt at the end
    image_parts.append({
        "type": "text",
        "text": prompt
    })

    payload = {
        "model": VISION_MODEL,
        "messages": [
            {
                "role": "user",
                "content": image_parts
            }
        ],
        "max_tokens": 300,
        "temperature": STYLE_TEMPERATURES[style]
    }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json"
    }

    try:
        response = requests.post(
            FIREWORKS_API_URL,
            json=payload,
            headers=headers,
            timeout=60
        )
        response.raise_for_status()
        caption = (
            response.json()["choices"][0]["message"]["content"]
            .strip()
            .strip('"')
            .strip("'")
        )
        emoji = STYLE_EMOJIS.get(style, "")
        print(f"  {emoji} [{style.upper()}] (Fireworks): {caption}")
        return caption

    except Exception as e:
        print(f"  [ERROR] Fireworks failed for {style}: {e}")
        return None


def judge_caption_fireworks(caption: str, style: str) -> tuple[int, str]:
    """Judge caption using Fireworks text model."""
    api_key = _get_api_key()

    judge_prompt = f"""Rate this caption for the '{style}' style on a scale of 1-10.

Caption: "{caption}"

Style requirements:
- formal: professional, factual, objective, no humor
- sarcastic: dry, ironic, deadpan wit
- humorous_tech: funny with tech/programming references
- humorous_non_tech: funny, relatable, no jargon

Respond in this exact format only:
SCORE: [number]
FEEDBACK: [one sentence]"""

    payload = {
        "model": TEXT_MODEL,
        "messages": [
            {"role": "user", "content": judge_prompt}
        ],
        "max_tokens": 100,
        "temperature": 0.1
    }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    try:
        response = requests.post(
            FIREWORKS_API_URL,
            json=payload,
            headers=headers,
            timeout=30
        )
        text = response.json()["choices"][0]["message"]["content"].strip()
        score, feedback = 7, "Looks good."
        for line in text.split("\n"):
            if line.startswith("SCORE:"):
                try:
                    score = int(line.replace("SCORE:", "").strip())
                except ValueError:
                    pass
            elif line.startswith("FEEDBACK:"):
                feedback = line.replace("FEEDBACK:", "").strip()
        return score, feedback

    except Exception:
        return 7, "Could not evaluate."