import os
import json
import time
import gradio as gr
from dotenv import load_dotenv

load_dotenv()

from pipeline.downloader import download_video
from pipeline.processor import get_video_info, compress_video, extract_frames
from pipeline.transcriber import transcribe_video
from pipeline.captioner import generate_all_styles


# ── process one video ─────────────────────────────────────────────
def process_video(
    video_url: str,
    video_file,
    styles: list[str],
    progress=gr.Progress()
):
    """Accept either a URL or an uploaded file."""

    task_id = f"ui_{int(time.time())}"
    logs = []

    def log(msg):
        logs.append(msg)
        print(msg)

    # ── Decide source ──
    if video_file is not None:
        log("📁 Using uploaded video file...")
        video_path = video_file
        progress(0.2, desc="Analyzing video...")
        info = get_video_info(video_path)
        log(f"📊 Duration: {info['duration']}s | "
            f"{info['width']}x{info['height']} | "
            f"Audio: {info['has_audio']}")
        progress(0.3, desc="Compressing...")
        processed_path = compress_video(video_path, task_id)
        log("✅ Video ready")

    elif video_url and video_url.strip():
        log("🔗 Using video URL...")
        log("📥 Step 1 — Downloading video...")
        progress(0.1, desc="Downloading video...")
        video_path = download_video(video_url.strip(), task_id)
        if not video_path:
            return "❌ Download failed. Check the URL.", "", "", "", "", None
        log("✅ Downloaded successfully")
        progress(0.25, desc="Analyzing...")
        info = get_video_info(video_path)
        log(f"📊 Duration: {info['duration']}s | "
            f"{info['width']}x{info['height']} | "
            f"Audio: {info['has_audio']}")
        progress(0.35, desc="Compressing...")
        processed_path = compress_video(video_path, task_id)
        log("✅ Video processed")

    else:
        return "❌ Please paste a URL or upload a video file.", "", "", "", "", None

    # Extract frames
    log("🖼️  Extracting keyframes...")
    progress(0.45, desc="Extracting frames...")
    frames = extract_frames(processed_path)
    if not frames:
        return "❌ Could not extract frames.", "", "", "", "", None
    log("✅ 3 frames → combined into 1 grid")

    # Transcribe
    transcript = ""
    if info.get("has_audio"):
        log("🎙️  Transcribing audio with Whisper...")
        progress(0.55, desc="Transcribing audio...")
        transcript = transcribe_video(processed_path, task_id)
        log(f"✅ Transcript: {transcript[:80]}...")
    else:
        log("🔇 No audio track, skipping Whisper")

    # Generate captions
    log("🤖 Generating 4 captions in parallel...")
    progress(0.7, desc="Generating captions...")
    captions = generate_all_styles(
        frames_b64=frames,
        transcript=transcript,
        styles=styles,
        use_agent_loop=True
    )
    log("✅ All captions generated!")

    # Cleanup
    progress(0.95, desc="Cleaning up...")
    if os.path.exists("temp"):
        for f in os.listdir("temp"):
            if f.startswith(task_id):
                try:
                    os.remove(os.path.join("temp", f))
                except Exception:
                    pass

    progress(1.0, desc="Done!")

    return (
        "\n".join(logs),
        captions.get("formal", "—"),
        captions.get("sarcastic", "—"),
        captions.get("humorous_tech", "—"),
        captions.get("humorous_non_tech", "—"),
        processed_path
    )


# ── process batch ─────────────────────────────────────────────────
def process_batch(file_obj, progress=gr.Progress()):
    if file_obj is None:
        return "❌ Please upload a tasks.json file", ""

    try:
        with open(file_obj.name, "r") as f:
            tasks = json.load(f)
    except Exception as e:
        return f"❌ Invalid JSON file: {e}", ""

    results = []
    total = len(tasks)

    for i, task in enumerate(tasks):
        task_id = task["task_id"]
        video_url = task["video_url"]
        styles = task.get(
            "styles",
            ["formal", "sarcastic", "humorous_tech", "humorous_non_tech"]
        )

        progress((i / total), desc=f"Processing {task_id} ({i+1}/{total})...")

        video_path = download_video(video_url, task_id)
        if not video_path:
            results.append({
                "task_id": task_id,
                "captions": {s: "Download failed." for s in styles}
            })
            continue

        info = get_video_info(video_path)
        processed_path = compress_video(video_path, task_id)
        frames = extract_frames(processed_path)

        transcript = ""
        if info.get("has_audio"):
            transcript = transcribe_video(processed_path, task_id)

        captions = generate_all_styles(
            frames_b64=frames,
            transcript=transcript,
            styles=styles,
            use_agent_loop=True
        )

        results.append({"task_id": task_id, "captions": captions})

        if os.path.exists("temp"):
            for f in os.listdir("temp"):
                if f.startswith(task_id):
                    try:
                        os.remove(os.path.join("temp", f))
                    except Exception:
                        pass

    progress(1.0, desc="Done!")
    os.makedirs("output", exist_ok=True)
    with open("output/results.json", "w") as f:
        json.dump(results, f, indent=2)

    return (
        f"✅ Processed {len(results)}/{total} videos — saved to output/results.json",
        json.dumps(results, indent=2)
    )


# ── helpers ───────────────────────────────────────────────────────
def load_results():
    try:
        with open("output/results.json", "r") as f:
            return json.load(f)
    except FileNotFoundError:
        return {"message": "No results yet."}


def load_results_table():
    try:
        with open("output/results.json", "r") as f:
            data = json.load(f)
    except FileNotFoundError:
        return "<p style='color:#999; padding:20px;'>No results yet. Run the pipeline first.</p>"

    html = """
    <style>
        .rt {
            width: 100%;
            border-collapse: collapse;
            font-family: 'Segoe UI', sans-serif;
            font-size: 14px;
            border-radius: 10px;
            overflow: hidden;
            box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        }
        .rt th {
            background: #ff6b35;
            color: white;
            padding: 12px 16px;
            text-align: left;
            font-weight: 600;
        }
        .rt td {
            padding: 12px 16px;
            border-bottom: 1px solid #f0ece6;
            vertical-align: top;
            line-height: 1.6;
            color: #333;
        }
        .rt tr:nth-child(even) { background: #fdf8f4; }
        .rt tr:hover { background: #fff3ec; }
        .tid {
            font-weight: bold;
            color: #ff6b35;
            white-space: nowrap;
        }
    </style>
    <table class="rt">
        <thead>
            <tr>
                <th>Video</th>
                <th>📋 Formal</th>
                <th>😏 Sarcastic</th>
                <th>💻 Humorous Tech</th>
                <th>😂 Non-Tech</th>
            </tr>
        </thead>
        <tbody>
    """

    for item in data:
        task_id = item.get("task_id", "—")
        c = item.get("captions", {})
        html += f"""
        <tr>
            <td class="tid">{task_id}</td>
            <td>{c.get("formal", "—")}</td>
            <td>{c.get("sarcastic", "—")}</td>
            <td>{c.get("humorous_tech", "—")}</td>
            <td>{c.get("humorous_non_tech", "—")}</td>
        </tr>"""

    html += "</tbody></table>"
    return html


def refresh_results():
    return load_results_table(), load_results()


# ── CSS ───────────────────────────────────────────────────────────
CUSTOM_CSS = """
/* Overall background — warm white */
body, .gradio-container {
    background-color: #fffaf7 !important;
    font-family: 'Segoe UI', sans-serif !important;
}

/* Tab styling */
.tab-nav button {
    background: #fff3ec !important;
    color: #333 !important;
    border: none !important;
    font-weight: 500 !important;
}
.tab-nav button.selected {
    background: #ff6b35 !important;
    color: white !important;
    border-radius: 8px 8px 0 0 !important;
}

/* Buttons */
.gr-button-primary {
    background: #ff6b35 !important;
    border: none !important;
    color: white !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
}
.gr-button-primary:hover {
    background: #e85a25 !important;
}
.gr-button-secondary {
    background: #fff3ec !important;
    border: 1px solid #ff6b35 !important;
    color: #ff6b35 !important;
    border-radius: 8px !important;
}

/* Input boxes */
.gr-textbox textarea, .gr-textbox input {
    background: #ffffff !important;
    border: 1px solid #e8ddd5 !important;
    border-radius: 8px !important;
    color: #333 !important;
}

/* Caption boxes */
.caption-box textarea {
    font-size: 15px !important;
    line-height: 1.7 !important;
    background: #ffffff !important;
    border: 1px solid #e8ddd5 !important;
    border-radius: 8px !important;
}

/* Labels */
label span {
    color: #555 !important;
    font-weight: 600 !important;
}

/* Accordion */
.gr-accordion {
    background: #fff8f4 !important;
    border: 1px solid #f0e6de !important;
    border-radius: 8px !important;
}
"""


# ── Build UI ──────────────────────────────────────────────────────
def build_ui():
    with gr.Blocks() as demo:

        # ── Header ──
        gr.HTML("""
        <div style="
            text-align: center;
            padding: 32px 0 16px 0;
            background: linear-gradient(135deg, #fff5f0 0%, #fffaf7 100%);
            border-radius: 12px;
            margin-bottom: 8px;
        ">
            <div style="font-size: 48px; margin-bottom: 8px;">🎬</div>
            <h1 style="
                font-size: 2rem;
                font-weight: 700;
                color: #222;
                margin: 0 0 8px 0;
            ">
                AI Video Captioning Agent
            </h1>
            <p style="color: #777; font-size: 15px; margin: 0 0 16px 0;">
                Upload a video or paste a URL → get 4 styled captions instantly
            </p>
            <div style="display:flex; justify-content:center;
                        gap:10px; flex-wrap:wrap;">
                <span style="background:#fff0e8; color:#ff6b35;
                             padding:5px 14px; border-radius:20px;
                             font-size:13px; font-weight:500;
                             border:1px solid #ffd4bc;">
                    🤖 LLaVA Vision
                </span>
                <span style="background:#f0fff0; color:#2d8a2d;
                             padding:5px 14px; border-radius:20px;
                             font-size:13px; font-weight:500;
                             border:1px solid #b8e6b8;">
                    ✍️ Gemma2 Judge
                </span>
                <span style="background:#f0f8ff; color:#2266cc;
                             padding:5px 14px; border-radius:20px;
                             font-size:13px; font-weight:500;
                             border:1px solid #b8d4f0;">
                    🎙️ Whisper Audio
                </span>
                <span style="background:#fff8f0; color:#cc7700;
                             padding:5px 14px; border-radius:20px;
                             font-size:13px; font-weight:500;
                             border:1px solid #f0d4a0;">
                    ⚡ Parallel AI
                </span>
            </div>
        </div>
        """)

        with gr.Tabs():

            # ────────────────────────────────────────────
            # Tab 1 — Single Video
            # ────────────────────────────────────────────
            with gr.Tab("🎥 Single Video"):

                gr.HTML("""
                <p style="color:#777; font-size:14px; margin:8px 0 16px 0;">
                    Paste a video URL <b>or</b> upload a file from your computer
                </p>
                """)

                with gr.Row():
                    with gr.Column(scale=4):

                        video_url_input = gr.Textbox(
                            label="🔗 Option 1 — Paste Video URL",
                            placeholder="https://storage.googleapis.com/.../video.mp4",
                            lines=1
                        )

                        gr.HTML("""
                        <div style="text-align:center; color:#bbb;
                                    font-size:13px; margin:8px 0;">
                            ── OR ──
                        </div>
                        """)

                        video_file_input = gr.Video(
                            label="📁 Option 2 — Upload Video File",
                            height=180
                        )

                    with gr.Column(scale=1):
                        styles_input = gr.CheckboxGroup(
                            choices=[
                                "formal",
                                "sarcastic",
                                "humorous_tech",
                                "humorous_non_tech"
                            ],
                            value=[
                                "formal",
                                "sarcastic",
                                "humorous_tech",
                                "humorous_non_tech"
                            ],
                            label="🎨 Caption Styles"
                        )

                generate_btn = gr.Button(
                    "🚀 Generate Captions",
                    variant="primary",
                    size="lg"
                )

                with gr.Row():

                    # Left — video preview + log
                    with gr.Column(scale=1):
                        gr.HTML("""
                        <h3 style="color:#333; margin:8px 0;">
                            🎬 Video Preview
                        </h3>
                        """)
                        video_preview = gr.Video(
                            label="Processed Video",
                            height=260
                        )
                        log_output = gr.Textbox(
                            label="📋 Pipeline Log",
                            lines=8,
                            interactive=False
                        )

                    # Right — captions
                    with gr.Column(scale=1):
                        gr.HTML("""
                        <h3 style="color:#333; margin:8px 0;">
                            📝 Generated Captions
                        </h3>
                        """)
                        formal_out = gr.Textbox(
                            label="📋 Formal",
                            lines=3,
                            elem_classes=["caption-box"]
                        )
                        sarcastic_out = gr.Textbox(
                            label="😏 Sarcastic",
                            lines=3,
                            elem_classes=["caption-box"]
                        )
                        tech_out = gr.Textbox(
                            label="💻 Humorous Tech",
                            lines=3,
                            elem_classes=["caption-box"]
                        )
                        nontech_out = gr.Textbox(
                            label="😂 Humorous Non-Tech",
                            lines=3,
                            elem_classes=["caption-box"]
                        )

                generate_btn.click(
                    fn=process_video,
                    inputs=[video_url_input, video_file_input, styles_input],
                    outputs=[
                        log_output,
                        formal_out,
                        sarcastic_out,
                        tech_out,
                        nontech_out,
                        video_preview
                    ]
                )

                gr.HTML("<hr style='border:none; border-top:1px solid #f0e6de; margin:16px 0;'>")
                gr.Markdown("### 🎬 Example URLs — Click to Load")
                gr.Examples(
                    examples=[
                        ["https://storage.googleapis.com/amd-hackathon-clips/1860079-uhd_2560_1440_25fps.mp4"],
                        ["https://storage.googleapis.com/amd-hackathon-clips/13825391-uhd_3840_2160_30fps.mp4"],
                        ["https://storage.googleapis.com/amd-hackathon-clips/3044693-uhd_3840_2160_24fps.mp4"],
                    ],
                    inputs=[video_url_input],
                    label="Click any row to load that URL"
                )

            # ────────────────────────────────────────────
            # Tab 2 — Batch Processing
            # ────────────────────────────────────────────
            with gr.Tab("📦 Batch Processing"):

                gr.HTML("""
                <p style="color:#777; font-size:14px; margin:8px 0 16px 0;">
                    Upload a <b>tasks.json</b> file to process multiple videos at once.
                    Results are saved to <code>output/results.json</code>.
                </p>
                """)

                with gr.Row():
                    with gr.Column():
                        file_input = gr.File(
                            label="📂 Upload tasks.json",
                            file_types=[".json"]
                        )
                        batch_btn = gr.Button(
                            "🚀 Process All Videos",
                            variant="primary",
                            size="lg"
                        )
                        batch_status = gr.Textbox(
                            label="Status",
                            lines=2,
                            interactive=False
                        )

                    with gr.Column():
                        gr.Markdown("**Expected tasks.json format:**")
                        gr.Code(
                            value='''[
  {
    "task_id": "v1",
    "video_url": "https://.../clip.mp4",
    "styles": [
      "formal",
      "sarcastic",
      "humorous_tech",
      "humorous_non_tech"
    ]
  }
]''',
                            language="json",
                            label="Format"
                        )

                batch_output = gr.Code(
                    label="📄 Results JSON",
                    language="json",
                    lines=20
                )

                batch_btn.click(
                    fn=process_batch,
                    inputs=[file_input],
                    outputs=[batch_status, batch_output]
                )

            # ────────────────────────────────────────────
            # Tab 3 — View Results
            # ────────────────────────────────────────────
            with gr.Tab("📊 View Results"):

                gr.HTML("""
                <p style="color:#777; font-size:14px; margin:8px 0 16px 0;">
                    View captions from your last pipeline run in a clean table.
                </p>
                """)

                refresh_btn = gr.Button(
                    "🔄 Load Latest Results",
                    variant="secondary"
                )

                results_table = gr.HTML(
                    value="""
                    <div style="text-align:center; padding:40px;
                                color:#bbb; font-size:15px;">
                        Click 'Load Latest Results' to view your captions
                    </div>
                    """
                )

                with gr.Accordion("📄 Raw JSON", open=False):
                    results_json = gr.JSON(label="results.json")

                refresh_btn.click(
                    fn=refresh_results,
                    outputs=[results_table, results_json]
                )

        # ── Footer ──
        gr.HTML("""
        <div style="
            text-align: center;
            padding: 20px 0 10px 0;
            color: #bbb;
            font-size: 12px;
            border-top: 1px solid #f0e6de;
            margin-top: 24px;
        ">
            Built with ❤️ &nbsp;·&nbsp;
            Ollama &nbsp;·&nbsp;
            LLaVA &nbsp;·&nbsp;
            Gemma2 &nbsp;·&nbsp;
            Whisper &nbsp;·&nbsp;
            OpenCV &nbsp;·&nbsp;
            FFmpeg
        </div>
        """)

    return demo


# ── Entry point ───────────────────────────────────────────────────
if __name__ == "__main__":
    os.makedirs("temp", exist_ok=True)
    os.makedirs("output", exist_ok=True)
    print("\n" + "="*50)
    print("  🎬 AI Video Captioning Agent")
    print("  Open browser: http://localhost:7860")
    print("="*50 + "\n")
    demo = build_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        theme=gr.themes.Base(),
        css=CUSTOM_CSS
    )
