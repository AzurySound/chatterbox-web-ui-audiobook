# Chatterbox Audiobook Studio

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/backend-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![Ollama](https://img.shields.io/badge/LLM_director-Ollama-000000.svg)](https://ollama.com/)
[![CUDA](https://img.shields.io/badge/GPU-CUDA_BF16%2FFP16-76b900.svg)](https://developer.nvidia.com/cuda-zone)

**Chatterbox Audiobook Studio** is a local, offline-first **Full-Cast Multi-Voice AI Audiobook** studio that turns EPUB books into studio-mastered M4B audiobooks.

Built on top of **ResembleAI Chatterbox** (`Original 500M` and `Turbo 350M`), it pairs an **isolated multi-worker CUDA TTS engine** with a **100% lossless Tag-Only LLM Director** (local Ollama or external LLMs), **automated Whisper QA verification**, **acoustic voice profiling**, and a modern **FastAPI + Vanilla JS SPA** web interface.

---

## Screenshots

| Main Workspace & Chapter Queue | Director & Casting — Script Director |
| :---: | :---: |
| ![Main Workspace](docs/screenshots/01_studio_workspace.png) | ![Script Director](docs/screenshots/02_director_script.png) |
| **Director & Casting — Casting Passport** | **Voice Studio & Library** |
| ![Casting Passport](docs/screenshots/03_director_casting.png) | ![Voice Studio](docs/screenshots/04_voice_studio.png) |

---

## Key Features

- **Full-Cast Multi-Voice Audiobooks:** Assign distinct voices, emotions, and DSP roles (`title`, `narration`, `dialogue`, `internal_thought`, `system`) per character with automatic book-wide Casting Passports.
- **100% Lossless Tag-Only LLM Attribution:**
  - Works with local **Ollama** models (`qwen2.5:14b`, `gemma4:26b`, `gemma4:e4b`, auto-discovered from server/disk) using **strict JSON Schema**, flexible fallback parsing, automatic **coverage retry**, and **vocative guardrails** (`"Zorian! Over here!"` is never misattributed to Zorian).
  - Benchmarked **~98% real accuracy** on *Mother of Learning* Chapter 2 with `qwen2.5:14b` (~2 min for 201 dialogue lines, `100%` coverage).
  - Live **window-by-window progress bar**, **pre-run time estimate**, **Elapsed / ETA**, calibrated speed (`scratch/llm_speed_stats.json`), soft **Stop**, and automatic VRAM protection (blocks during TTS generation, unloads idle TTS before Ollama runs).
  - Also supports external LLMs (Gemini / ChatGPT / Claude) with a guided **3-step batch Tag-Only workflow** (`~800 dlg` / `~400 dlg` / `1 ch` / `All remaining`, copy/download prompt, paste & import JSON with partial salvage) so web chats never truncate mid-chapter.
- **Performance Profiles (Benchmark-Tuned):**
  - **🌿 Eco (Background):** `Original 500M · BF16 · 1w` (~5–7 GB VRAM) — safe while working, browsing, or running on a laptop with a second monitor.
  - **🚀 Fast Quality** *(default)*: `Original 500M · BF16 · 3w` (~13–16 GB VRAM) — best quality/speed balance on the measured RTX 5090 scaling plateau.
  - **⚡ Express (Turbo):** `Turbo 350M · BF16 · 3w` (~12–15 GB VRAM, ~1.7× faster, supports `[laugh]`/`[sigh]` tags). *Trade-off: flatter intonation and lower voice expressiveness than Original 500M (best for non-fiction or drafts).*
  - Legacy `studio_settings.json` files auto-migrate to the matching profile on load.
- **Two-Phase Parallel GPU Synthesis & Whisper QA:**
  - Isolated GPU worker subprocess (`tts_worker.py`) with automatic **CUDA crash/OOM recovery** and lazy VRAM auto-unload.
  - **Dynamic LPT queue** (longest segments first) for both Solo and Full-Cast synthesis, **shared thread-safe LRU `conds` cache** across workers and chapters, **parallel Phase B retries** across all active workers, async disk cache writes, and cross-thread RNG race fix.
  - Hash-keyed per-segment disk caching (`seg_XXXX_<hash8>.wav`): editing a single character's voice or speaker tag re-synthesizes only the changed lines.
  - Batched **Whisper QA Gate** (`off` / `fast` / `strict`), preferring **`faster-whisper` (CPU INT8, 0 GB GPU VRAM)** when installed with automatic `transformers` fallback and **offline local-cache retry**.
  - **Context Padding** for short lines (`"Advice?"`), clipping/CPS checks, targeted retries, and clickable `⚠ N QA` badges in the chapter list.
  - Clean studio post-processing: RMS-normalized reference voices (`-23.0 dBFS`), edge click/breath trimming (`smart_trim_edges`), smooth fades (`14 ms`), contextual pacing pauses, pure silence between lines, and optional **-16.4 LUFS** M4B mastering (`44.1 kHz / 128k AAC`).
- **Voice Studio & Smart Multi-Factor Casting:**
  - Acoustic **F0 pitch / RMS / duration profiler** (`voice_library_tools.py`), auto-run on upload.
  - **FFmpeg `rubberband` age-variant generator** (`presets/derived/`): create natural `child_girl`, `teen_girl`, `elder_female`, `child_boy`, or `elder_male` reference variants without modifying original clips.
  - Weighted casting scorer matching characters by **gender, language, age group, F0 range, style tags, and book description (`note`)** — preventing mismatches like assigning a gritty adult voice to a young child.
  - Per-book voice exclusions (chips in `Director`), cached voice previews (`Play` / `↻`), and inline `M/F`, `EN/RU`, `Age`, and `Tags` editing.
- **Modern Web UI (FastAPI + SSE):** Real-time Server-Sent Events progress telemetry, chapter audio player, pronunciation dictionary, pacing controls, opening credits prelude, and one-click chapter audio/cache reset.

---

## Architecture

### 1. System Overview

```mermaid
flowchart LR
    UI["Web UI SPA<br/>(index.html, app.js,<br/>director.js, voice_studio.js)"] <-->|"REST + SSE (/api/events)"| API["FastAPI Server<br/>(api_server.py)"]
    API --> SVC["Studio Service & JobManager<br/>(studio_service.py)"]
    API --> LLM["LLM Director & TaggingManager<br/>(llm_director.py)"]
    API --> VL["Voice Library Tools<br/>(voice_library_tools.py)"]
    API --> SD["Smart Casting Engine<br/>(script_director.py)"]

    LLM <-->|"Strict JSON Schema"| OLLAMA["Local Ollama<br/>(qwen2.5:14b / gemma4:26b)"]
    SVC -->|"IPC Queue"| WORKER["Isolated GPU Worker<br/>(tts_worker.py)"]
    WORKER --> TTS["Chatterbox TTS<br/>(tts_generator.py + qa_gate.py)"]
    SVC --> M4B["M4B Builder<br/>(m4b_builder.py + FFmpeg)"]

    SVC --- DISK[("projects/ & presets/<br/>(scripts, cache, qa_reports, .m4b)")]
```

### 2. Tag-Only LLM Attribution Pipeline

```mermaid
flowchart TD
    RAW["Raw Chapter Text"] --> NORM["EPUB Quote Normalizer<br/>(fixes mismatched curly quotes)"]
    NORM --> SEG["Lossless Segmenter<br/>(100% prose preserved, IDs D001..DN)"]
    SEG --> WIN["Scene-Aware Windows<br/>(~28 dialogues/window, --- breaks)"]
    WIN --> CALL["Ollama (/api/chat)<br/>Strict JSON Schema · think: false · num_ctx: 4096"]
    CALL --> PARSE["Flexible Attribution Parser<br/>(handles int/'Dxxx' IDs, list/dict)"]
    PARSE --> GATE{"Coverage >= 75%?"}
    GATE -- "No" --> RETRY["1x Retry for Missing IDs"]
    RETRY --> GUARD
    GATE -- "Yes" --> GUARD["Vocative Guardrail & Alias Map<br/>(reads aliases from characters.json)"]
    GUARD --> SAVE["scripts/<hash>.json<br/>tagged_by + coverage_pct"]
    SAVE --> CAST["Auto-Cast + Casting Passport"]
```

### 3. Two-Phase Full-Cast Synthesis & QA Pipeline

```mermaid
flowchart LR
    SC["Validated Script<br/>(scripts/*.json)"] --> CACHE{"Segment Hash Cache<br/>seg_XXXX_<hash8>.wav"}
    CACHE -- "Hit" --> PHB
    CACHE -- "Miss" --> PHA["Phase A: Parallel GPU Workers<br/>(CUDA streams + cached conds<br/>+ Context Padding)"]
    PHA --> TRIM["smart_trim_edges +<br/>clipping / CPS checks"]
    TRIM --> PHB["Phase B: Batched Whisper QA<br/>(off / fast / strict)"]
    PHB -- "Fail (up to 2 retries)" --> PHA
    PHB -- "Pass / Flag NEEDS_REVIEW" --> PHC["Phase C: In-RAM Assembly<br/>RMS -21 dB · Role FX · 14 ms fade<br/>Pure silence pauses"]
    PHC --> WAV["chapter_XXXX.wav + qa_reports/*.json"]
    WAV --> M4B["FFmpeg M4B Mastering<br/>(-16.4 LUFS · 44.1 kHz · 128k AAC)"]
```

### 4. Voice Studio & Smart Multi-Factor Casting

```mermaid
flowchart TD
    IN["Uploaded Clip /<br/>Harvested Clip"] --> PROF["Acoustic Profiler<br/>(F0 Hz · Duration · RMS dBFS)"]
    PROF --> META["presets/presets_meta.json<br/>(gender, lang, age, tags, f0_hz)"]
    IN --> DER["FFmpeg rubberband<br/>Age Variant Generator<br/>(presets/derived/*.wav)"]
    DER --> PROF

    CHAR["Character Bible<br/>(characters.json: note, age, tags)"] --> INF["infer_character_traits()"]
    META --> SCORE["Weighted Casting Scorer<br/>+30 age match · -45/-80 child mismatch<br/>+10/tag · +10 F0 fit · -8×usage"]
    INF --> SCORE
    SCORE --> MAP["voice_map.json<br/>(preserves manual picks & exclusions)"]
```

---

## Project Structure

| Module | Responsibility |
| --- | --- |
| `api_server.py` | FastAPI REST & SSE server (`/api/projects`, `/api/director/*`, `/api/casting/*`, `/api/voices/*`, `/api/events`). |
| `studio_service.py` | Project lifecycle, chapter/QA caches, voice test cache, GPU telemetry, and `JobManager` (audio & M4B jobs). |
| `tts_worker.py` | Isolated GPU subprocess host with IPC, lazy model loading, and clean VRAM teardown. |
| `tts_generator.py` | Chunking, dynamic LPT multi-worker CUDA synthesis, shared LRU `conds` cache, async segment cache writes, parallel Phase B QA retries. |
| `qa_gate.py` | Clipping & CPS checks, Context Padding for short lines, `WhisperVerifier` (`faster-whisper` CPU INT8 + `transformers` offline fallback). |
| `benchmark_workers.py` | Standalone isolated-subprocess GPU benchmark harness (`--suite 1..4`) with `nvidia-smi` telemetry & Markdown/CSV/JSON reports. |
| `audio_postprocess.py` | Reference RMS normalization, `smart_trim_edges`, fades, contextual pauses, DSP `role_fx`, `STUDIO_MASTERING_AF`. |
| `llm_director.py` | Lossless segmenter, EPUB quote normalizer, Ollama schema caller, vocative guardrails, `TaggingManager`, ETA estimator. |
| `script_director.py` | External prompt builder, script validator, Casting Passport, and multi-factor `score_voice_for_character` casting. |
| `voice_library_tools.py` | Autocorrelation F0 pitch profiler and FFmpeg `rubberband` age-variant preset generator. |
| `batch_voice_harvester.py` | Clean silence-snapped reference voice harvester for local audiobooks (`.m4b` / `.wav`). |
| `m4b_builder.py` | FFmpeg M4B compiler with chapter markers, metadata, and optional `-16.4 LUFS` mastering. |
| `progress_manager.py` | Per-project JSON persistence (`studio_settings.json`, `voice_map.json`, `characters.json`, `scripts/`, `qa_reports/`). |
| `static/app.js` | Main SPA workspace, library sidebar, chapter list, audio player, SSE client, and dock telemetry. |
| `static/director.js` | Director & Casting drawer (`Casting Passport`, `Script Director`, `QA Inspector`, live tagging ETA). |
| `static/voice_studio.js` | Voice Studio drawer (sticky preview, search, inline metadata, `Profile F0`, `Create Age Variant`). |

---

## Getting Started

### Prerequisites
- **Python 3.10+** (Windows tested with Python 3.10–3.13)
- **NVIDIA CUDA GPU** (16–24 GB VRAM recommended for parallel workers & local LLMs)
- **[FFmpeg](https://ffmpeg.org/)** in `PATH` (with `rubberband` filter recommended for age variants)
- *(Optional)* **[Ollama](https://ollama.com/)** for local LLM speaker attribution (recommended: `ollama pull qwen2.5:14b`)

### Installation

```bash
git clone https://github.com/AzurySound/chatterbox-web-ui-audiobook.git
cd chatterbox-web-ui-audiobook

python -m venv venv_cuda
.\venv_cuda\Scripts\activate.bat

pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### Launching the Web Studio

```cmd
start_web_ui.bat
```
Open **`http://127.0.0.1:7860`** in your browser.

---

## CLI Utilities

| Command | Description |
| --- | --- |
| `.\venv_cuda\Scripts\python.exe tag_book_llm.py --project "<Book>" --chapter 2 --model qwen2.5:14b` | Tag a single chapter using a local Ollama model (use `--all` for the whole book). |
| `.\venv_cuda\Scripts\python.exe run_book_v2.py --project "<Book>" --chapter 1 --workers 4 --qa-mode fast` | Run Full-Cast synthesis and optional M4B build (`--build-m4b`) from CLI. |
| `.\venv_cuda\Scripts\python.exe benchmark_workers.py --suite 1` | Run isolated worker-scaling benchmarks with live `nvidia-smi` telemetry (outputs to `scratch/benchmarks/`). |
| `.\venv_cuda\Scripts\python.exe batch_voice_harvester.py` | Harvest clean voice reference clips from a local audiobook. |

### Optional: Zero-VRAM Whisper QA (`faster-whisper`)
```powershell
.\venv_cuda\Scripts\python.exe -m pip install faster-whisper
```
When installed, `WhisperVerifier` automatically switches to CTranslate2 `INT8` on CPU (**0 GB GPU VRAM**).

### Parallel Worker Benchmarks (RTX 5090 Laptop GPU, 24 GB)
Across 20 isolated subprocess runs (40-segment Full-Cast slice + 40 uniform Solo chunks from *Mother of Learning*):
- **Original 500M BF16 (Full-Cast, `qa=off`):** `1w` 239.6s (0.90× RTF) → `2w` 189.7s (1.26×) → **`3w` 122.5s (1.96×, 1.74× RTF)** → `4w` 118.6s (+3.2% vs 3w) → `5w` 124.8s (slower, `21.6–23.4 GB` VRAM WDDM spillover zone).
- **Original 500M BF16 (Solo long chunks):** `1w` 693.1s (0.67× RTF) → **`3w` 310.2s (2.23× speedup, 74% efficiency, 1.50× RTF)**.
- **Turbo 350M BF16 (Full-Cast, `qa=fast`):** **`3w` 85.2s (2.54× RTF, 42.3 ch/s, ~39 W)** vs Original `3w` 147.0s (1.47× RTF).
- **Bottleneck:** RTX 5090 averaged only **20–41% GPU utilization (39–68 W)** — Chatterbox's autoregressive Python loop is CPU/GIL/launch-latency bound, making **`3w`** the clear practical sweet spot.

---

## Verification & Tests

```powershell
# Frontend JS syntax checks
node --check static/app.js
node --check static/director.js
node --check static/voice_studio.js

# Backend unit & contract tests (38 tests)
.\venv_cuda\Scripts\python.exe -m unittest tests/test_studio_v2_pipeline.py tests/test_cuda_resilience.py
```

---

## License

This project builds on ResembleAI Chatterbox TTS, Diffusers, FastAPI, and Faster-Whisper/Transformers. Ensure you comply with the respective licenses and voice-cloning rights for any audio you generate.
