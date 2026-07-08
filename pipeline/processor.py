import os
import sys
import cv2
import base64
import subprocess

# Fix FFmpeg path on Windows
if sys.platform == "win32":
    ffmpeg_paths = [
        r"C:\ffmpeg\bin",
        r"C:\Program Files\ffmpeg\bin",
        r"C:\ProgramData\chocolatey\bin",
    ]
    for p in ffmpeg_paths:
        if os.path.exists(p):
            os.environ["PATH"] = p + os.pathsep + os.environ.get("PATH", "")
            break
MAX_SIZE_MB = 50
MAX_WIDTH = 1920
MAX_HEIGHT = 1080
MAX_DURATION_SEC = 120


def get_video_info(video_path: str) -> dict:
    """
    Get video metadata using OpenCV.
    Returns dict with duration, resolution, fps, size, audio info.
    """
    cap = cv2.VideoCapture(video_path)

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = frame_count / fps if fps > 0 else 0
    cap.release()

    size_mb = os.path.getsize(video_path) / (1024 * 1024)

    # Check for audio using ffprobe
    has_audio = False
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json",
             "-show_streams", video_path],
            capture_output=True, text=True, timeout=15
        )
        has_audio = "audio" in result.stdout
    except Exception:
        has_audio = False

    info = {
        "duration": round(duration, 2),
        "width": width,
        "height": height,
        "fps": round(fps, 2),
        "size_mb": round(size_mb, 2),
        "has_audio": has_audio,
        "frame_count": int(frame_count)
    }

    print(f"  [INFO] Duration: {info['duration']}s | "
          f"Resolution: {width}x{height} | "
          f"Size: {size_mb:.1f}MB | "
          f"Audio: {has_audio}")
    return info


def compress_video(video_path: str, task_id: str, save_dir: str = "temp") -> str:
    """
    Compress, resize, and trim video if needed.
    Returns path to processed video.
    """
    info = get_video_info(video_path)
    output_path = os.path.join(save_dir, f"{task_id}_processed.mp4")

    if os.path.exists(output_path):
        print(f"  [SKIP] Already processed: {output_path}")
        return output_path

    needs_resize = info["width"] > MAX_WIDTH or info["height"] > MAX_HEIGHT
    needs_trim = info["duration"] > MAX_DURATION_SEC
    needs_compress = info["size_mb"] > MAX_SIZE_MB

    if not needs_resize and not needs_trim and not needs_compress:
        print(f"  [OK] No processing needed, using original")
        return video_path

    print(f"  [PROCESS] Compressing video...")
    original_size = info["size_mb"]

    ffmpeg_cmd = ["ffmpeg", "-i", video_path, "-y"]

    # Trim if too long
    if needs_trim:
        ffmpeg_cmd += ["-t", str(MAX_DURATION_SEC)]
        print(f"  [TRIM] Cutting to {MAX_DURATION_SEC}s")

    # Resize if too large
    vf_filters = []
    if needs_resize:
        vf_filters.append(
            f"scale={MAX_WIDTH}:{MAX_HEIGHT}:force_original_aspect_ratio=decrease"
        )
        print(f"  [RESIZE] {info['width']}x{info['height']} → {MAX_WIDTH}x{MAX_HEIGHT}")

    if vf_filters:
        ffmpeg_cmd += ["-vf", ",".join(vf_filters)]

    # Compress with lower bitrate
    if needs_compress:
        ffmpeg_cmd += ["-crf", "28", "-preset", "fast"]
        print(f"  [COMPRESS] Reducing bitrate")

    ffmpeg_cmd += ["-c:a", "aac", output_path]

    try:
        subprocess.run(ffmpeg_cmd, capture_output=True, timeout=120, check=True)
        new_size = os.path.getsize(output_path) / (1024 * 1024)
        reduction = ((original_size - new_size) / original_size) * 100
        print(f"  [OK] {original_size:.1f}MB → {new_size:.1f}MB ({reduction:.0f}% reduction)")
        return output_path
    except Exception as e:
        print(f"  [WARN] Compression failed: {e}, using original")
        return video_path

def extract_frames(video_path: str, num_frames: int = 3) -> list[bytes]:
    """
    Extract 3 keyframes and combine into ONE grid image.
    Single image = single LLaVA call = 66% faster inference.
    """
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    positions = [int(total_frames * p) for p in [0.25, 0.50, 0.75]]

    frames = []
    for pos in positions:
        cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
        ret, frame = cap.read()
        if not ret:
            continue
        # Small size = faster Ollama processing
        frame = cv2.resize(frame, (640, 360))
        frames.append(frame)

    cap.release()

    if not frames:
        print("  [WARN] No frames extracted")
        return []

    # ── Combine all frames into ONE horizontal grid ──
    # Instead of 3 separate images → 1 wide image
    grid = cv2.hconcat(frames)  # joins side by side horizontally

    # Encode grid as single JPEG
    _, buffer = cv2.imencode(
        ".jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 85]
    )
    grid_bytes = bytes(buffer)

    print(f"  [OK] Extracted {len(frames)} frames → combined into 1 grid image")
    print(f"  [OK] Grid size: {grid.shape[1]}x{grid.shape[0]}px")

    # Return as list with ONE item — the grid
    return [grid_bytes]