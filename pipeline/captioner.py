import time
import queue
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pipeline.providers.router import generate_caption, judge_caption


def _fallback_caption(style: str) -> str:
    fallbacks = {
        "formal": "The video depicts a scene with notable visual elements.",
        "sarcastic": "Oh wow, a video. How completely unprecedented.",
        "humorous_tech": "This video loaded successfully. No 404 errors detected.",
        "humorous_non_tech": "Well, that just happened."
    }
    return fallbacks.get(style, "Caption unavailable.")


def _generate_and_judge(frames_b64, style, transcript) -> tuple[str, str]:
    """
    Generate caption then immediately judge it.
    Returns (style, final_caption).
    Runs in its own thread.
    """
    try:
        # Generate
        caption = generate_caption(frames_b64, style, transcript)
        if not caption:
            return style, _fallback_caption(style)

        # Judge
        score, feedback = judge_caption(caption, style)
        print(f"  [JUDGE] {style}: {score}/10")

        # One rewrite if score too low
        if score < 7:
            print(f"  [REWRITE] {style}: score {score} < 7, rewriting...")
            improved = f"{transcript}\n[Feedback: {feedback}]" if feedback else transcript
            caption = generate_caption(frames_b64, style, improved)
            if not caption:
                caption = _fallback_caption(style)

        return style, caption

    except Exception as e:
        print(f"  [ERROR] {style} failed: {e}")
        return style, _fallback_caption(style)


def generate_all_styles(
    frames_b64, transcript, styles, use_agent_loop=True
) -> dict:
    """
    Assembly line pipeline:
    - All styles generate IN PARALLEL
    - Judge runs immediately after each caption finishes
    - No waiting for other styles
    """
    results = {}
    result_queue = queue.Queue()

    print(f"  [PIPELINE] Starting {len(styles)} styles in parallel...")
    start = time.time()

    def worker(style):
        """Each style runs in its own thread."""
        if use_agent_loop:
            style_result, caption = _generate_and_judge(
                frames_b64, style, transcript
            )
        else:
            caption = generate_caption(frames_b64, style, transcript)
            if not caption:
                caption = _fallback_caption(style)
            style_result = style

        result_queue.put((style_result, caption))

    # Launch all styles simultaneously
    threads = []
    for style in styles:
        t = threading.Thread(target=worker, args=(style,))
        t.start()
        threads.append(t)

    # Collect results as they finish
    for _ in styles:
        style, caption = result_queue.get()
        results[style] = caption
        elapsed = time.time() - start
        print(f"  ✅ {style} done ({elapsed:.1f}s)")

    # Wait for all threads
    for t in threads:
        t.join()

    total = time.time() - start
    print(f"  [PIPELINE] All {len(styles)} captions done in {total:.1f}s")

    return results
