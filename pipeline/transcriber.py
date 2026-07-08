import os
import subprocess
import whisper

_whisper_model = None


def _get_model():
    """Load Whisper model once and reuse."""
    global _whisper_model
    if _whisper_model is None:
        print("  [WHISPER] Loading Whisper tiny model...")
        _whisper_model = whisper.load_model("tiny")
        print("  [OK] Whisper model loaded")
    return _whisper_model


def extract_audio(
    video_path: str, task_id: str, save_dir: str = "temp"
) -> str | None:
    """
    Check for audio stream FIRST using ffprobe.
    Skip extraction entirely if no audio — saves 5-10 seconds.
    """
    # Fast check: does audio stream exist?
    try:
        probe = subprocess.run(
            ["ffprobe", "-v", "quiet",
             "-select_streams", "a",
             "-show_entries", "stream=codec_type",
             "-of", "csv=p=0",
             video_path],
            capture_output=True, text=True, timeout=10
        )
        if "audio" not in probe.stdout:
            print("  [INFO] ffprobe: no audio stream, skipping Whisper")
            return None
    except Exception:
        pass  # ffprobe failed — try extraction anyway

    # Audio exists — extract it
    audio_path = os.path.join(save_dir, f"{task_id}_audio.wav")

    try:
        cmd = [
            "ffmpeg", "-i", video_path,
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", "16000",
            "-ac", "1",
            "-y",
            audio_path
        ]
        result = subprocess.run(cmd, capture_output=True, timeout=60)

        if result.returncode != 0 or not os.path.exists(audio_path):
            return None

        size = os.path.getsize(audio_path)
        if size < 1000:
            os.remove(audio_path)
            return None

        return audio_path

    except Exception as e:
        print(f"  [WARN] Audio extraction failed: {e}")
        return None


def transcribe_video(
    video_path: str, task_id: str, save_dir: str = "temp"
) -> str:
    """
    Transcribe audio from video using Whisper.
    Returns transcript string or empty string if no audio.
    """
    print(f"  [TRANSCRIBE] Checking for audio...")
    audio_path = extract_audio(video_path, task_id, save_dir)

    if not audio_path:
        print(f"  [INFO] No audio track found, skipping transcription")
        return ""

    try:
        model = _get_model()
        print(f"  [TRANSCRIBE] Running Whisper...")
        result = model.transcribe(audio_path, fp16=False)
        transcript = result["text"].strip()

        # Cleanup audio file
        if os.path.exists(audio_path):
            os.remove(audio_path)

        print(f"  [OK] Transcript ({len(transcript.split())} words): "
              f"{transcript[:100]}...")
        return transcript

    except Exception as e:
        print(f"  [WARN] Transcription failed: {e}")
        if os.path.exists(audio_path):
            os.remove(audio_path)
        return ""