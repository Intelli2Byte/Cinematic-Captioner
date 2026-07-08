import os
import time
import json
from dotenv import load_dotenv

load_dotenv()

from pipeline.downloader import download_video
from pipeline.processor import get_video_info, compress_video, extract_frames
from pipeline.transcriber import transcribe_video
from pipeline.captioner import generate_all_styles
from utils.helpers import (
    read_tasks, write_results,
    cleanup_temp, print_banner, print_summary
)


def process_task(task: dict) -> dict:
    """Process a single video task. Returns result dict."""
    task_id = task["task_id"]
    video_url = task["video_url"]
    styles = task.get(
        "styles",
        ["formal", "sarcastic", "humorous_tech", "humorous_non_tech"]
    )

    print(f"\n{'─' * 50}")
    print(f"📹 Processing Task: {task_id}")
    print(f"{'─' * 50}")

    # Step 1: Download
    print("\n[STEP 1] Downloading video...")
    video_path = download_video(video_url, task_id)
    if not video_path:
        return {
            "task_id": task_id,
            "captions": {s: "Video could not be downloaded." for s in styles}
        }

    # Step 2: Video info
    print("\n[STEP 2] Analyzing video...")
    info = get_video_info(video_path)

    # Step 3: Compress
    print("\n[STEP 3] Processing video...")
    processed_path = compress_video(video_path, task_id)

    # Step 4: Extract frames
    print("\n[STEP 4] Extracting keyframes...")
    frames = extract_frames(processed_path)
    if not frames:
        return {
            "task_id": task_id,
            "captions": {s: "Could not extract frames." for s in styles}
        }

    # Step 5: Transcribe
    print("\n[STEP 5] Transcribing audio...")
    transcript = ""
    if info.get("has_audio"):
        transcript = transcribe_video(processed_path, task_id)
    else:
        print("  [INFO] No audio, skipping transcription")

    # Step 6: Generate captions
    print("\n[STEP 6] Generating captions...")
    captions = generate_all_styles(
        frames_b64=frames,
        transcript=transcript,
        styles=styles,
        use_agent_loop=True
    )

    # Step 7: Cleanup
    cleanup_temp(task_id)

    print(f"\n  ✅ Task {task_id} complete")
    return {"task_id": task_id, "captions": captions}


def main():
    start_time = time.time()
    print_banner()

    try:
        tasks = read_tasks("input/tasks.json")
    except FileNotFoundError as e:
        print(f"[ERROR] {e}")
        exit(1)

    results = []
    total = len(tasks)

    for i, task in enumerate(tasks, 1):
        print(f"\n[{i}/{total}] Starting: {task['task_id']}")
        try:
            result = process_task(task)
            results.append(result)
        except Exception as e:
            print(f"[ERROR] Task {task['task_id']} crashed: {e}")
            results.append({
                "task_id": task["task_id"],
                "captions": {
                    s: "Processing error occurred."
                    for s in task.get(
                        "styles",
                        ["formal", "sarcastic",
                         "humorous_tech", "humorous_non_tech"]
                    )
                }
            })

    write_results(results, "output/results.json")
    print_summary(results, total, start_time)


if __name__ == "__main__":
    main()