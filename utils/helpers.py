import os
import json
import time
from datetime import datetime


def read_tasks(input_path: str = "input/tasks.json") -> list[dict]:
    """Read and parse tasks.json file."""
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"tasks.json not found at: {input_path}")

    with open(input_path, "r") as f:
        tasks = json.load(f)

    print(f"[OK] Loaded {len(tasks)} task(s) from {input_path}")
    return tasks


def write_results(
    results: list[dict],
    output_path: str = "output/results.json"
):
    """Write results to output JSON file."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"[OK] Results saved to {output_path}")


def cleanup_temp(task_id: str, temp_dir: str = "temp"):
    """Remove temp files for a specific task."""
    if not os.path.exists(temp_dir):
        return
    for filename in os.listdir(temp_dir):
        if filename.startswith(task_id):
            try:
                os.remove(os.path.join(temp_dir, filename))
            except Exception:
                pass


def print_banner():
    """Print startup banner."""
    print("")
    print("=" * 60)
    print("   🎬 AI Video Captioning Agent")
    print("   Powered by Gemini 1.5 Flash + Whisper")
    print(f"   Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    print("")


def print_summary(results: list[dict], total: int, start_time: float):
    """Print final summary."""
    elapsed = time.time() - start_time
    success = len([r for r in results if "captions" in r])

    print("")
    print("=" * 60)
    print(f"   ✅ Processed: {success}/{total} videos")
    print(f"   ⏱️  Total time: {elapsed:.1f} seconds")
    print(f"   📋 Output: output/results.json")
    print("=" * 60)
    print("")
