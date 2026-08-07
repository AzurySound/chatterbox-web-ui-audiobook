# Chatterbox Audiobook Studio

Chatterbox Audiobook Studio is a powerful, local TTS (Text-To-Speech) pipeline designed to convert EPUB files into high-quality, fully compiled M4B audiobooks. 

It leverages advanced zero-shot voice cloning AI (based on the ResembleAI Chatterbox architecture) to generate natural, human-like speech. It is built from the ground up for high-performance offline generation, featuring multi-worker GPU parallelization, persistent project states, and a modular Gradio Web UI.

---

## ✨ Features

- **📖 Native EPUB Parsing:** Upload an EPUB file and the studio automatically parses it into logical chapters, preserving metadata and structure.
- **⚡ Persistent Disk Caching:** Parsed EPUB structures and metadata are cached to disk as JSON. Subsequent project loads and list refreshes are near-instantaneous, avoiding costly BeautifulSoup parsing.
- **🎙️ Zero-Shot Voice Cloning:** Clone any voice using a short 5–15 second reference audio file (WAV). Supports saving reusable voice presets.
- **❄️ Lazy-Loaded Engine:** The heavy TTS model only loads into VRAM when you first generate audio or test a voice, keeping the app lightweight during text editing and project management.
- **🎛️ Tabbed UI Design:** A sleek tab-based workspace separating **📁 Studio & Projects** from **🎙️ Voice Setup & Library** to maximize viewport space.
- **🔊 Chapter Audio Player:** An in-browser audio player lets you listen to generated chapter `.wav` files directly in the Web UI before compiling the final audiobook.
- **📜 Scrolling Status Log:** A real-time, scrolling console log formatted from bottom-to-top so the absolute latest generation milestones are always visible at the top.
- **⚙️ Project Operations**: Rename or delete projects cleanly from the interface with built-in confirmation prompts.
- **⏸️ Resumable Parallel GPU Generation:** Generation checkpoints at the chunk level. Multi-worker threads handle disk-based parallel inference safely.
- **📚 Pronunciation Dictionary:** Global find-and-replace dictionary to ensure complex names, acronyms, or fantasy terms are pronounced correctly.
- **📦 M4B Compilation:** Automatically compiles audio chunks using FFmpeg into an optimized `.m4b` file with embedded chapter markers and metadata.

---

## 🛠️ Architecture Overview

The codebase is split into dedicated, decoupled modules:

- **`web_ui.py`**: The Gradio frontend handling layout and UI event bindings.
- **`app_state.py`**: A singleton state manager housing active configurations, the in-memory cache, and the lazy-loading TTS wrapper.
- **`project_controller.py`**: The core business logic controller bridging UI events to file modifications and the generation pipeline.
- **`epub_cache_manager.py`**: Manages the JSON disk caches for parsed books to bypass BeautifulSoup rendering.
- **`tts_generator.py`**: Handles text chunking, tokenization, GPU allocation, and parallelized worker threads.
- **`m4b_builder.py`**: Stitches audio chunks into M4Bs. Safely routes FFmpeg output to log files to prevent subprocess pipe deadlocks.
- **`progress_manager.py`**: Handles saving and loading dictionary, voice, and pacing settings per project directory.
- **`epub_parser.py`**: Underlying parser utilizing `BeautifulSoup` and `ebooklib`.

---

## 🚀 Getting Started

### Prerequisites
- **Python 3.10+** (Python 3.10 or 3.11 recommended)
- **CUDA-capable GPU** (Tested on RTX series / 16GB VRAM recommended for multi-worker parallelization)
- **[FFmpeg](https://ffmpeg.org/)** installed and added to your system `PATH` (essential for stitching audio and encoding `.m4b` files).

---

### 📦 Installation & Setup (First Launch)

1. **Clone the repository:**
   ```bash
   git clone https://github.com/YoloAsh/chatterbox-web-ui-audiobook.git
   cd chatterbox-web-ui-audiobook
   ```

2. **Create a virtual environment:**
   Create a virtual environment named `venv_cuda` (matching the startup script):
   ```cmd
   python -m venv venv_cuda
   ```

3. **Activate the virtual environment:**
   ```cmd
   call .\venv_cuda\Scripts\activate.bat
   ```

4. **Install PyTorch with CUDA support:**
   Install PyTorch matching your CUDA version (e.g. CUDA 12.1):
   ```cmd
   pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
   ```

5. **Install dependencies:**
   ```cmd
   pip install -r requirements.txt
   ```

---

### 🏃 Launching the Studio

Once installation is complete, launch the application anytime by running the batch script:
```cmd
start_web_ui.bat
```
*(Or manually activate the environment and run `python web_ui.py`)*

1. Open your browser and navigate to `http://127.0.0.1:7860`.
2. **Create a project:** Upload an EPUB file under the **📁 Studio & Projects** tab.
3. **Configure voice:** Go to the **🎙️ Voice Setup & Library** tab to upload a 5–15s reference `.wav` file or select a saved preset.
4. **Generate:** Adjust your pacing and generation mode, click **Generate Selected Chapters**, and monitor real-time progress!


---

## 🧠 Memory & Performance

### Generation Modes
When triggering a generation, you can select between three performance profiles:
1. **🐢 Standard**: Runs at **FP32** precision. Generates audio chunk-by-chunk and writes temporary files to disk. Highly stable and fully resumable if paused or interrupted.
2. **🚀 Turbo (Resumable)**: Runs at **FP16** precision for much faster inference times. Writes temporary chunks to disk, making it fully resumable at any point. Recommended for most books.
3. **⚡ Turbo (In-Memory)**: Runs at **FP16** precision and synthesizes all chunks in system RAM before writing the final chapter file. Fastest inference speed (avoids all disk write overhead), but is not resumable if synthesis is interrupted.

### Hardware Tuning
- On an RTX 5090 (16GB), **4 parallel workers** is the recommended sweet spot for maximum throughput without risking CUDA Out-Of-Memory (OOM) errors.
- Setting parallel workers > 1 enables parallel disk-based generation for all modes (always resumable).
- Setting parallel workers = 1 enables in-memory processing in Turbo mode.
- The application utilizes a lazy-loading singleton TTS generator, loading the model into GPU memory only when synthesis starts.

---

## 📝 License
This project relies on the Chatterbox TTS library and diffusers. Ensure you comply with the respective model licenses for generated audio.
