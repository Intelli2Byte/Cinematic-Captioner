# Video Processing & AI Pipeline

A modular, Python-based pipeline for downloading, transcribing, and processing video content. This project leverages multiple LLM providers to handle complex reasoning and captioning tasks.

**Key Features:**
* **Multi-Provider Support:** Intelligently routes requests between local and cloud AI models (Groq, Fireworks).
* **Local AI Integration:** Uses `Ollama` running the `gemma2:2b` model for efficient, private, local processing of transcription and captioning tasks.
* **Automated Pipeline:** Includes dedicated modules for downloading, transcribing, and generating captions.