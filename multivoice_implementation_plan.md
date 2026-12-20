# Multi-Voice EPUB Generation Implementation Plan

This plan introduces full **Multi-Voice (Multi-Speaker) generation** to Chatterbox Audiobook Studio, enabling audiobooks to be voiced by a default narrator alongside distinct character voices for dialogues.

---

## User Review & Key Design Decisions

> [!IMPORTANT]
> **Dialogue & Speaker Attribution Model**
> How should character speech be identified in the text? We propose supporting both:
> 1. **Explicit Speaker Tags in Chapter Text Editor:** Users can format or tag chapter text with `[Character Name] Text...` or `[Narrator] Text...`.
> 2. **Automated Dialogue Separation (Quotes vs Narration):** An optional auto-segmenter that separates narration from quoted dialogue (`"..."` / `“...”`) and routes dialogue to assigned character voices or a generic dialogue voice.
> 3. **Character-to-Voice Assignment UI:** A visual table where characters are mapped to voice presets (`presets/*.mp3/wav`).

---

## Architecture & Workflow Overview

```mermaid
flowchart TD
    A[EPUB Chapter Text] --> B[Multi-Voice Segmenter]
    B -->|Speaker Tags e.g. [Alice]| C[Tagged Text Chunks]
    B -->|Quote Detection / Heuristics| C
    C --> D[Character Voice Map]
    D -->|Speaker: Alice -> Preset: Alice.wav| E[TTS Generator Multi-Voice Engine]
    D -->|Speaker: Narrator -> Preset: Default.wav| E
    E --> F[Per-Speaker Conditionals Cache]
    F --> G[Segment Audio Synthesis]
    G --> H[Conversational Pacing & Concatenation]
    H --> I[Output Chapter WAV / M4B]
```

---

## Proposed Changes

### 1. Data & Persistence Layer (`progress_manager.py`)
- Add functions to save and load character voice mappings per project:
  - `save_character_voices(book_title, character_map)` -> saves to `projects/<book>/characters.json`
  - `load_character_voices(book_title)` -> loads `{ "Narrator": "Default Voice", "Character1": "Voice Preset A", ... }`
- Support storing multi-voice pacing configurations (e.g., `dialogue_pause`, `speaker_switch_pause`).

---

### 2. Multi-Voice Text Parsing & Chunking (`tts_generator.py` & new parser helper)
- **Speaker Tag Parsing:**
  - Support syntax: `[Speaker Name] Text to speak...` or `[Speaker Name]: Text...`.
  - Also support inline tags: `The detective smiled. [Alice] "I knew it was you." [Narrator] She turned away.`
- **Chunking with Voice Boundaries:**
  - Modify `chunk_text()` to never combine text across different speaker boundaries into the same chunk.
  - Returns chunks as a structured list: `[{"text": "...", "speaker": "Narrator"}, {"text": "...", "speaker": "Alice"}, ...]`
- **Voice Conditionals Caching per Speaker:**
  - Update `TTSGenerator` to cache speaker conditionals (`prepare_conditionals`) for all active project voices so switching voices during chapter synthesis occurs without re-encoding delays.
  - Multi-worker parallelization: workers receive `(chunk_text, speaker_ref_audio_path)` tuples.

---

### 3. Audio Stitching & Pacing (`tts_generator.py`)
- Apply differentiated pause durations:
  - **Standard chunk pause:** between sentences from the same speaker.
  - **Speaker switch pause:** natural dialogue turn pause (e.g., 200–350ms) when the speaker changes.
  - **Paragraph / Chapter pause:** for major section breaks.

---

### 4. Controller & Generation Flow (`project_controller.py`)
- Update `generate_selected_chapters()`:
  - Resolve voice references per chunk based on the project's character map.
  - Handle single-voice fallback seamlessly if no character tags are present.
  - Update preview calculations to reflect multi-voice chunks.

---

### 5. Web UI Enhancements (`web_ui.py`)
- **🎭 Character Voice Mapping Tab / Panel:**
  - A character table: `[Character Name] | [Voice Preset Dropdown] | [Actions: Add/Delete]`.
  - Default "Narrator" entry mapped to the primary book voice.
  - "Scan Chapter for Characters" button (detects all `[Tags]` in edited text or quoted patterns).
- **Chapter Text Editor Integration:**
  - Quick-insert buttons or tag helpers for easy character tagging while editing chapter text.
- **Generation Modal Options:**
  - Multi-Voice Toggle: "Enable Multi-Voice Synthesis" (on by default if character mappings exist).

---

## Verification Plan

### Automated / Local Tests
1. **Unit Test for Multi-Voice Parser:**
   - Test text containing tags: `[Narrator] Intro. [Alice] "Hello." [Narrator] Outro.`
   - Verify proper splitting into 3 distinct chunks with correct speaker attributes.
2. **TTS Conditionals Caching Test:**
   - Run synthesis on multi-voice chunks with 2 different reference voices.
   - Verify smooth voice switching and correct output WAV generation.

### Manual Verification in Web UI
1. Open a book in the Web UI.
2. Create two character voice presets in "Voice Setup & Library".
3. In the Text Editor, add `[Narrator]` and `[Character]` tags to a test chapter.
4. Run "Generate Selected Chapters" and listen to the result in the Chapter Audio Player to verify distinct voices and natural dialogue pacing.
