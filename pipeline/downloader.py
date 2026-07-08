import os
import requests
from tqdm import tqdm


def download_video(url: str, task_id: str, save_dir: str = "temp") -> str | None:
    """
    Download a video from URL and save to temp folder.
    Returns local file path or None if failed.
    """
    os.makedirs(save_dir, exist_ok=True)
    filename = f"{task_id}_video.mp4"
    save_path = os.path.join(save_dir, filename)

    # Skip if already downloaded
    if os.path.exists(save_path):
        size_mb = os.path.getsize(save_path) / (1024 * 1024)
        print(f"  [SKIP] Already downloaded: {save_path} ({size_mb:.1f} MB)")
        return save_path

    print(f"  [DOWNLOAD] Downloading {task_id} from URL...")

    try:
        response = requests.get(url, stream=True, timeout=60)
        response.raise_for_status()

        total_size = int(response.headers.get("content-length", 0))
        block_size = 8192

        with open(save_path, "wb") as f, tqdm(
            desc=f"  {task_id}",
            total=total_size,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
        ) as bar:
            for chunk in response.iter_content(block_size):
                f.write(chunk)
                bar.update(len(chunk))

        size_mb = os.path.getsize(save_path) / (1024 * 1024)
        print(f"  [OK] Downloaded: {save_path} ({size_mb:.1f} MB)")
        return save_path

    except Exception as e:
        print(f"  [ERROR] Download failed for {task_id}: {e}")
        if os.path.exists(save_path):
            os.remove(save_path)
        return None