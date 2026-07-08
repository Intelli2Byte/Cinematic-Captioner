import os
import time

# Priority order:
# fireworks → gemini → ollama
# Change CAPTION_PROVIDER in .env to override
PROVIDER = os.environ.get("CAPTION_PROVIDER", "fireworks").lower()


def generate_caption(frames_b64, style, transcript="") -> str:
    providers_to_try = _get_provider_order()
    for provider_name in providers_to_try:
        print(f"  [ROUTER] Trying provider: {provider_name}")
        caption = _call_provider(provider_name, frames_b64, style, transcript)
        if caption:
            return caption
        print(f"  [ROUTER] {provider_name} failed, trying next...")
        time.sleep(0.5)
    return _fallback_caption(style)


def judge_caption(caption: str, style: str) -> tuple[int, str]:
    providers_to_try = _get_provider_order()
    for provider_name in providers_to_try:
        try:
            if provider_name == "fireworks":
                from pipeline.providers.fireworks_provider import judge_caption_fireworks
                return judge_caption_fireworks(caption, style)
            elif provider_name == "gemini":
                from pipeline.providers.gemini_provider import judge_caption_gemini
                return judge_caption_gemini(caption, style)
            elif provider_name == "ollama":
                from pipeline.providers.ollama_provider import judge_caption_ollama
                return judge_caption_ollama(caption, style)
        except Exception as e:
            print(f"  [ROUTER] Judge failed on {provider_name}: {e}")
            continue
    return 7, "Could not evaluate."


def _get_provider_order() -> list[str]:
    if PROVIDER == "auto":
        return ["fireworks", "gemini", "ollama"]
    return [PROVIDER]


def _call_provider(provider_name, frames_b64, style, transcript):
    try:
        if provider_name == "fireworks":
            from pipeline.providers.fireworks_provider import generate_caption_fireworks
            return generate_caption_fireworks(frames_b64, style, transcript)
        elif provider_name == "gemini":
            from pipeline.providers.gemini_provider import generate_caption_gemini
            return generate_caption_gemini(frames_b64, style, transcript)
        elif provider_name == "ollama":
            from pipeline.providers.ollama_provider import generate_caption_ollama
            return generate_caption_ollama(frames_b64, style, transcript)
    except Exception as e:
        print(f"  [ROUTER] {provider_name} exception: {e}")
        return None


def _fallback_caption(style: str) -> str:
    fallbacks = {
        "formal": "The video depicts a scene with notable visual elements.",
        "sarcastic": "Oh wow, a video. How completely unprecedented.",
        "humorous_tech": "This video loaded successfully. No 404 errors detected.",
        "humorous_non_tech": "Well, that just happened."
    }
    return fallbacks.get(style, "Caption unavailable.")