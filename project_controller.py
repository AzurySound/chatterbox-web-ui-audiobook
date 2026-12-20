import os
import queue
import shutil
import threading
import time
import gradio as gr
import soundfile as sf

from app_state import app_state, check_windows_gpu_warnings, check_windows_tdr_status
from m4b_builder import build_m4b
from tts_generator import is_cuda_fatal_error, prepare_chapter_chunks

MAX_CUDA_RECOVERY_ATTEMPTS = 3
MAX_CHAPTER_CUDA_RECOVERIES = 25
CUDA_RECOVERY_COOLDOWN_SEC = 8.0
from progress_manager import (
    PRESETS_DIR,
    get_default_prelude_text,
    get_presets,
    get_project_dir,
    list_projects,
    load_chapter_text,
    load_chapter_titles,
    load_chapters,
    load_dictionary,
    load_model_type_setting,
    load_pacing,
    load_prelude_settings,
    load_voice_setting,
    resolve_ref_audio,
    save_chapter_text,
    save_chapter_title,
    save_chapters,
    save_dictionary,
    save_pacing,
    save_prelude_settings,
    save_preset_file,
    save_voice_setting,
)
from text_utils import (
    apply_dictionary,
    format_prelude_text,
    normalize_dict_table,
    sanitize_filename,
)


def _find_project_epub(pdir: str):
    """Returns the path to the first .epub file in pdir, or None."""
    if not os.path.exists(pdir):
        return None
    epubs = [f for f in os.listdir(pdir) if f.lower().endswith(".epub")]
    return os.path.join(pdir, epubs[0]) if epubs else None


def get_project_metadata_and_chapters(book_title: str):
    """Returns (meta_title, meta_author, chapters_with_edits) using cached EPUB data."""
    if not book_title:
        return None, None, []
    pdir = get_project_dir(book_title)
    epub_path = _find_project_epub(pdir)
    if not epub_path:
        return None, None, []

    meta_title, meta_author, raw_chapters = app_state.get_epub_data_cached(epub_path)
    edited_titles = load_chapter_titles(book_title)

    processed = []
    for c in raw_chapters:
        orig_title = c["title"]
        custom_title = edited_titles.get(orig_title, orig_title)
        custom_text = load_chapter_text(book_title, orig_title)
        processed.append({
            "original_title": orig_title,
            "title": custom_title,
            "text": custom_text if custom_text is not None else c["text"],
        })
    return meta_title, meta_author, processed


def get_project_chapters(book_title: str):
    """Returns the list of chapters (with user title/text edits applied) for book_title."""
    _, _, chapters = get_project_metadata_and_chapters(book_title)
    return chapters


# --- Progress Bar & Status Table Helpers ---

def get_progress_bar_html(percent, title="Overall Progress"):
    percent = float(percent)
    return f"""
    <div style="margin-bottom: 10px; font-family: system-ui, -apple-system, sans-serif;">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
            <span style="font-size: 0.85em; font-weight: 600; color: var(--body-text-color, #374151); letter-spacing: 0.05em; text-transform: uppercase;">{title}</span>
            <span style="font-size: 0.95em; font-weight: 700; color: var(--primary-500, #3b82f6);">{int(percent)}%</span>
        </div>
        <div style="width: 100%; background: var(--block-background-fill, #e5e7eb); border-radius: 9999px; height: 8px; overflow: hidden;">
            <div style="width: {percent}%; background: linear-gradient(90deg, var(--primary-400, #60a5fa) 0%, var(--primary-600, #2563eb) 100%); height: 100%; border-radius: 9999px; transition: width 0.3s ease;"></div>
        </div>
    </div>
    """


def get_book_progress_html(book_title):
    if not book_title:
        return get_progress_bar_html(0.0, "Entire Book Progress")
    chapters = get_project_chapters(book_title)
    if not chapters:
        return get_progress_bar_html(0.0, "Entire Book Progress")

    pdir = get_project_dir(book_title)
    completed = sum(
        1 for i in range(len(chapters))
        if os.path.exists(os.path.join(pdir, f"chapter_{i:04d}.wav"))
    )
    pct = (completed / len(chapters)) * 100.0 if chapters else 0.0
    return get_progress_bar_html(pct, "Entire Book Progress")


def get_projects_overview():
    projects = list_projects()
    overview = []
    for proj in projects:
        pdir = get_project_dir(proj)
        total_ch = 0
        if _find_project_epub(pdir):
            try:
                total_ch = len(get_project_chapters(proj))
            except Exception:
                pass

        files = os.listdir(pdir) if os.path.exists(pdir) else []
        gen_count = sum(
            1 for f in files
            if f.startswith("chapter_") and f.endswith(".wav") and "_chunk_" not in f
        )
        has_m4b = "Yes" if any(f.endswith(".m4b") for f in files) else "No"
        progress_str = f"{gen_count} / {total_ch} Chapters" if total_ch > 0 else f"{gen_count} Chapters"
        overview.append([proj, progress_str, has_m4b])
    return overview


def refresh_projects_ui():
    return get_projects_overview()


def get_completed_chapters(book_title):
    if not book_title:
        return gr.update(choices=[], value=None)
    pdir = get_project_dir(book_title)
    chapters = get_project_chapters(book_title)
    if not chapters:
        return gr.update(choices=[], value=None)

    completed = []
    prelude_settings = load_prelude_settings(book_title)
    prelude_wav = os.path.join(pdir, "prelude.wav")
    if os.path.exists(prelude_wav):
        prelude_name = f"📜 {prelude_settings.get('chapter_name', 'Opening Credits')} (Prelude)"
        completed.append(prelude_name)

    for i, c in enumerate(chapters):
        out_wav = os.path.join(pdir, f"chapter_{i:04d}.wav")
        if os.path.exists(out_wav):
            completed.append(c["title"])

    val = completed[0] if completed else None
    return gr.update(choices=completed, value=val)


def load_chapter_audio_ui(active_project, chapter_title):
    if not active_project or not chapter_title:
        return None, "No chapter selected."
    pdir = get_project_dir(active_project)

    if "(Prelude)" in chapter_title or chapter_title.startswith("📜"):
        prelude_wav = os.path.join(pdir, "prelude.wav")
        if os.path.exists(prelude_wav):
            return prelude_wav, f"🔊 Loaded audio for: {chapter_title}"

    chapters = get_project_chapters(active_project)
    if not chapters:
        return None, "No EPUB found."

    for i, c in enumerate(chapters):
        if c["title"] == chapter_title or c["original_title"] == chapter_title:
            wav_path = os.path.join(pdir, f"chapter_{i:04d}.wav")
            if os.path.exists(wav_path):
                return wav_path, f"🔊 Loaded audio for: {c['title']}"
            break

    return None, f"❌ Audio for '{chapter_title}' has not been generated yet."


def get_chapter_status_table(book_title):
    if not book_title:
        return []
    pdir = get_project_dir(book_title)
    chapters = get_project_chapters(book_title)
    if not chapters:
        return []

    files = os.listdir(pdir) if os.path.exists(pdir) else []
    status_data = []

    prelude_settings = load_prelude_settings(book_title)
    if prelude_settings.get("enabled", False):
        prelude_wav = os.path.join(pdir, "prelude.wav")
        prelude_name = f"📜 {prelude_settings.get('chapter_name', 'Opening Credits')} (Prelude)"
        if os.path.exists(prelude_wav):
            status_data.append([prelude_name, "✅ Generated"])
        else:
            chunk_files = [f for f in files if f.startswith("prelude_chunk_")]
            if chunk_files:
                status_data.append([prelude_name, f"⏳ In Progress ({len(chunk_files)} chunks)"])
            else:
                status_data.append([prelude_name, "❌ Pending"])

    for i, c in enumerate(chapters):
        out_wav = os.path.join(pdir, f"chapter_{i:04d}.wav")
        if os.path.exists(out_wav):
            status_data.append([c["title"], "✅ Generated"])
        else:
            prefix = f"chapter_{i:04d}_chunk_"
            chunk_files = [f for f in files if f.startswith(prefix)]
            if chunk_files:
                status_data.append([c["title"], f"⏳ In Progress ({len(chunk_files)} chunks)"])
            else:
                status_data.append([c["title"], "❌ Pending"])

    return status_data


# --- Voice & Preset Handlers ---

def save_preset_ui(audio_path, preset_name):
    if not audio_path or not preset_name:
        return gr.update(choices=get_presets()), "Provide both an audio file and a name."
    filename = save_preset_file(audio_path, preset_name)
    presets = get_presets()
    return gr.update(choices=presets, value=filename), f"Saved as {filename}"


MODEL_TYPE_CHOICES = [
    "🎙️ Chatterbox Original (500M)",
    "⚡ Chatterbox Turbo (350M)",
]


def resolve_model_type(model_choice: str) -> str:
    if model_choice and "Turbo" in model_choice:
        return "turbo"
    return "original"


def model_type_to_choice(model_type: str) -> str:
    return MODEL_TYPE_CHOICES[1] if model_type == "turbo" else MODEL_TYPE_CHOICES[0]


def test_voice(ref_audio, preset_dropdown, model_choice=MODEL_TYPE_CHOICES[0]):
    resolved_audio = resolve_ref_audio(ref_audio, preset_dropdown)
    if not resolved_audio and preset_dropdown != "Default Voice":
        return None, "Please upload a reference audio file or select a preset."

    model_type = resolve_model_type(model_choice)
    test_text = "Hello! This is a test of your custom voice using the Chatterbox text-to-speech model. I hope it sounds great!"
    output_path = "temp_voice_test.wav"

    for attempt in range(2):
        try:
            tts = app_state.get_tts(model_type=model_type)
            tts.test_voice(resolved_audio, test_text, output_path)
            app_state.touch_activity()
            return output_path, f"Success ({model_type})! Listen to the sample below."
        except AssertionError as e:
            app_state.touch_activity()
            return None, f"Reference audio error (Turbo requires > 5.0s clip): {e}"
        except Exception as e:
            app_state.touch_activity()
            if is_cuda_fatal_error(e):
                app_state.unload_tts(force=True)
                if attempt == 0:
                    continue
                return None, f"Error generating audio (GPU reset/worker crash — automatic recovery failed): {e}"
            return None, f"Error generating audio: {e}"


# --- M4B Compilation ---

def _collect_chapters_for_m4b(active_project, m4b_title="", m4b_author="", selected_chapters=None):
    """
    Resolves the ordered list of (chapter_title, wav_path) to include in the M4B.
    Returns (chapter_wavs, error_message).
    """
    if not active_project:
        return None, "❌ No active project."

    pdir = get_project_dir(active_project)
    chapters = get_project_chapters(active_project)
    if not chapters:
        return None, "❌ No EPUB found."

    if selected_chapters is None:
        selected_chapters = load_chapters(active_project)

    if selected_chapters is not None and len(selected_chapters) == 0:
        return None, "⚠️ No chapters marked in Chapter Selection. Please mark at least one chapter to compile."

    chapter_wavs = []
    prelude_settings = load_prelude_settings(active_project, m4b_title, m4b_author)
    prelude_wav = os.path.join(pdir, "prelude.wav")
    if prelude_settings.get("enabled", False) and os.path.exists(prelude_wav):
        chapter_wavs.append((prelude_settings.get("chapter_name", "Opening Credits"), prelude_wav))

    for i, c in enumerate(chapters):
        if selected_chapters is not None:
            if c["title"] not in selected_chapters and c["original_title"] not in selected_chapters:
                continue
        wav = os.path.join(pdir, f"chapter_{i:04d}.wav")
        if os.path.exists(wav):
            chapter_wavs.append((c["title"], wav))

    if not chapter_wavs:
        if selected_chapters is not None:
            return None, "❌ None of the marked chapters have generated audio files yet."
        return None, "❌ No generated chapters found to compile."

    return chapter_wavs, None


def _compile_m4b_core(active_project, m4b_title="", m4b_author="", progress_callback=None, selected_chapters=None):
    chapter_wavs, err_msg = _collect_chapters_for_m4b(
        active_project, m4b_title, m4b_author, selected_chapters=selected_chapters
    )
    if err_msg:
        return None, err_msg

    pdir = get_project_dir(active_project)
    final_title = m4b_title.strip() if m4b_title and m4b_title.strip() else active_project
    final_author = m4b_author.strip() if m4b_author and m4b_author.strip() else "Chatterbox TTS"
    safe_filename = sanitize_filename(final_title, default="audiobook")

    output_m4b = os.path.join(pdir, f"{safe_filename}.m4b")
    success = build_m4b(
        chapter_wavs, final_title, output_m4b, author=final_author, progress_callback=progress_callback
    )

    if success and os.path.exists(output_m4b):
        return output_m4b, f"✅ M4B compiled successfully ({len(chapter_wavs)} chapters included)! File is ready for download."
    return None, "❌ Failed to compile M4B. Check terminal logs for FFmpeg errors."


def compile_m4b_ui(active_project, m4b_title="", m4b_author="", selected_chapters=None):
    if selected_chapters is not None and active_project:
        save_chapters(active_project, selected_chapters)

    chapter_wavs, err_msg = _collect_chapters_for_m4b(
        active_project, m4b_title, m4b_author, selected_chapters=selected_chapters
    )
    if err_msg:
        yield get_progress_bar_html(0.0, "Current Job Progress"), get_book_progress_html(active_project), None, err_msg
        return

    n_chapters = len(chapter_wavs)
    yield (
        get_progress_bar_html(0.0, "Current Job Progress"),
        get_book_progress_html(active_project),
        None,
        f"🎬 Step 3/3: Starting M4B compilation ({n_chapters} chapters marked)...",
    )

    status_q = queue.Queue()
    result_holder = [None, None]

    def _progress_cb(percent, elapsed_str, total_str):
        status_q.put(("progress", percent, elapsed_str, total_str))

    def _compile_thread():
        file_path, msg = _compile_m4b_core(
            active_project, m4b_title, m4b_author, progress_callback=_progress_cb, selected_chapters=selected_chapters
        )
        result_holder[0] = file_path
        result_holder[1] = msg
        status_q.put(("done",))

    t = threading.Thread(target=_compile_thread, daemon=True)
    t.start()

    while True:
        item = status_q.get()
        if item[0] == "done":
            break
        elif item[0] == "progress":
            _, percent, elapsed_str, total_str = item
            bar_filled = int(percent / 5)
            bar_empty = 20 - bar_filled
            bar = "█" * bar_filled + "░" * bar_empty
            status_line = f"🎬 Encoding M4B... [{bar}] {percent:.1f}% | Elapsed: {elapsed_str} / {total_str}"
            yield get_progress_bar_html(percent, "Current Job Progress"), get_book_progress_html(active_project), None, status_line

    m4b_path, msg = result_holder
    final_pct = 100.0 if m4b_path else 0.0
    yield get_progress_bar_html(final_pct, "Current Job Progress"), get_book_progress_html(active_project), m4b_path, msg


# --- Project Settings & Editor UI Handlers ---

def clear_temp_files(active_project):
    if not active_project:
        return "❌ No active project.", []

    pdir = get_project_dir(active_project)
    count = 0
    if os.path.exists(pdir):
        for f in os.listdir(pdir):
            if (f.startswith("chapter_") and f.endswith(".wav")) or (f.startswith("prelude") and f.endswith(".wav")):
                try:
                    os.remove(os.path.join(pdir, f))
                    count += 1
                except Exception:
                    pass

    status_data = get_chapter_status_table(active_project)
    return f"🗑️ Cleared {count} temporary audio files.", status_data


def save_dict_ui(project_name, dict_data):
    if not project_name:
        return "❌ No project loaded. Please load a project first."
    save_dictionary(project_name, dict_data)
    return "💾 Dictionary saved successfully!"


def save_pacing_ui(project_name, speed, chunk_pause, chapter_pause, title_pause):
    if not project_name:
        return "❌ No project loaded."
    save_pacing(project_name, speed, chunk_pause, chapter_pause, title_pause)
    return "⏱️ Pacing settings saved successfully!"


def save_prelude_ui(project_name, enabled, text, chapter_name):
    if not project_name:
        return "❌ No project loaded.", []
    save_prelude_settings(project_name, enabled, text, chapter_name)
    status_table = get_chapter_status_table(project_name)
    return "💾 Prelude settings saved successfully!", status_table


def reset_prelude_ui(project_name, m4b_title, m4b_author, preset_dropdown):
    if not project_name:
        return gr.update(), gr.update()
    default_text = get_default_prelude_text(m4b_title or project_name, m4b_author, preset_dropdown)
    save_prelude_settings(project_name, True, default_text, "Opening Credits")
    return gr.update(value=default_text), gr.update(value="Opening Credits")


def load_chapter_editor(book_title, chapter_title):
    if not book_title or not chapter_title:
        return "", ""
    for c in get_project_chapters(book_title):
        if c["title"] == chapter_title or c["original_title"] == chapter_title:
            return c["title"], c["text"]
    return "", ""


def save_chapter_edits_ui(project_name, selected_title, new_title, text):
    if not project_name or not selected_title:
        return "❌ Please select a project and chapter first.", gr.update(), gr.update(), gr.update(), []

    chapters = get_project_chapters(project_name)
    orig_title = selected_title
    for c in chapters:
        if c["title"] == selected_title or c["original_title"] == selected_title:
            orig_title = c["original_title"]
            break

    display_title = new_title.strip() if new_title and new_title.strip() else orig_title
    save_chapter_text(project_name, orig_title, text)
    save_chapter_title(project_name, orig_title, display_title)

    chapters_updated = get_project_chapters(project_name)
    all_titles = [c["title"] for c in chapters_updated]

    status_table = get_chapter_status_table(project_name)
    completed_dropdown = get_completed_chapters(project_name)

    return (
        f"💾 Saved edits for '{display_title}'!",
        gr.update(choices=all_titles),
        gr.update(choices=all_titles, value=display_title),
        completed_dropdown,
        status_table,
    )


def select_all_chapters(project_name):
    if not project_name:
        return gr.update(value=[])
    chapters = get_project_chapters(project_name)
    all_titles = [c["title"] for c in chapters]
    save_chapters(project_name, all_titles)
    return gr.update(value=all_titles)


def select_no_chapters(project_name=""):
    if project_name:
        save_chapters(project_name, [])
    return gr.update(value=[])


def save_chapters_selection_ui(project_name, selected_chapters):
    """Saves user chapter checklist selection to chapters.json."""
    if project_name and selected_chapters is not None:
        save_chapters(project_name, selected_chapters)


def open_project_folder_ui(project_name):
    if not project_name:
        return "No project loaded."
    pdir = get_project_dir(project_name)
    if os.path.exists(pdir):
        try:
            os.startfile(pdir)
            return f"Opened folder: {pdir}"
        except Exception as e:
            return f"Failed to open folder: {e}"
    return "Project folder not found."


def unload_models_ui(current_log=""):
    """Unloads the TTS models from VRAM and appends status to the console log."""
    t_str = time.strftime("[%H:%M:%S]")
    msg = app_state.unload_tts()
    line = f"{t_str} {msg}"
    if current_log:
        return f"{line}\n{current_log}"
    return line


# --- Project Lifecycle (Create / Load / Rename / Delete) ---

def _empty_project_ui_tuple(status_msg: str, audio_msg: str = "No project selected."):
    """Returns the 23-element fallback UI state tuple for init_project / load_project."""
    return (
        None,
        status_msg,
        gr.update(choices=[], value=[]),
        [["", ""]],
        1.0,
        800.0,
        1500.0,
        1000.0,
        gr.update(choices=[]),
        None,
        get_projects_overview(),
        gr.update(),
        gr.update(),
        gr.update(),
        gr.update(choices=[], value=None),
        get_progress_bar_html(0.0, "Current Job Progress"),
        get_progress_bar_html(0.0, "Entire Book Progress"),
        None,
        audio_msg,
        gr.update(value=False),
        gr.update(value="Opening Credits"),
        gr.update(value=""),
        gr.update(value=MODEL_TYPE_CHOICES[0]),
    )


def load_project(project_name, status_override=None, is_new=False):
    if not project_name:
        return _empty_project_ui_tuple("❌ No project selected.", "No project selected.")

    pdir = get_project_dir(project_name)
    if not os.path.exists(pdir):
        return _empty_project_ui_tuple(f"❌ Project '{project_name}' not found.", "Project not found.")

    meta_title, meta_author, raw_chapters = get_project_metadata_and_chapters(project_name)
    if not raw_chapters:
        return _empty_project_ui_tuple(f"❌ Could not read chapters from EPUB in {project_name}.", "No chapters in EPUB.")

    chapter_titles = [c["title"] for c in raw_chapters]

    if is_new:
        sel_chaps = chapter_titles
        dict_table = [["", ""]]
        pacing_data = {"speed": 1.0, "chunk_pause": 800.0, "chapter_pause": 1500.0, "title_pause": 1000.0}
    else:
        saved_chaps = load_chapters(project_name)
        sel_chaps = saved_chaps if saved_chaps is not None else chapter_titles
        dict_table = load_dictionary(project_name)
        pacing_data = load_pacing(project_name)

    status_table = get_chapter_status_table(project_name)
    overview_table = get_projects_overview()

    voice_setting = load_voice_setting(project_name)
    model_type_setting = load_model_type_setting(project_name)
    t_up = gr.update(value=meta_title if meta_title else project_name)
    a_up = gr.update(value=meta_author if meta_author else "Chatterbox TTS")
    v_up = gr.update(value=voice_setting)
    mt_up = gr.update(value=model_type_to_choice(model_type_setting))

    prelude_settings = load_prelude_settings(
        project_name, meta_title or project_name, meta_author or "an Unknown Author", voice_setting
    )
    pre_en_up = gr.update(value=prelude_settings["enabled"])
    pre_title_up = gr.update(value=prelude_settings["chapter_name"])
    pre_text_up = gr.update(value=prelude_settings["text"])

    completed_dropdown = get_completed_chapters(project_name)
    initial_val = completed_dropdown.get("value")
    if initial_val:
        initial_wav, initial_status = load_chapter_audio_ui(project_name, initial_val)
    else:
        initial_wav, initial_status = None, "No chapters generated yet."

    status_msg = status_override or f"✅ Loaded project: {project_name}"
    return (
        project_name,
        status_msg,
        gr.update(choices=chapter_titles, value=sel_chaps),
        dict_table,
        pacing_data["speed"],
        pacing_data["chunk_pause"],
        pacing_data["chapter_pause"],
        pacing_data["title_pause"],
        gr.update(choices=chapter_titles),
        status_table,
        overview_table,
        t_up,
        a_up,
        v_up,
        completed_dropdown,
        get_progress_bar_html(0.0, "Current Job Progress"),
        get_book_progress_html(project_name),
        initial_wav,
        initial_status,
        pre_en_up,
        pre_title_up,
        pre_text_up,
        mt_up,
    )


def init_project(epub_file):
    if not epub_file:
        return _empty_project_ui_tuple("⚠️ Please upload an EPUB.", "No project loaded.")

    epub_path = (
        epub_file
        if isinstance(epub_file, str)
        else (getattr(epub_file, "name", None) or getattr(epub_file, "path", str(epub_file)))
    )
    book_title = os.path.basename(epub_path).replace(".epub", "")
    pdir = get_project_dir(book_title)

    try:
        dest_epub = os.path.join(pdir, os.path.basename(epub_path))
        shutil.copy2(epub_path, dest_epub)
    except Exception as e:
        return _empty_project_ui_tuple(f"❌ Error copying EPUB: {e}", "Error loading project.")

    return load_project(book_title, status_override=f"✅ Created new project: {book_title}", is_new=True)


def load_project_from_table(evt: gr.SelectData):
    row_idx = evt.index[0]
    overview = get_projects_overview()
    if row_idx < len(overview):
        project_name = overview[row_idx][0]
        return load_project(project_name)
    return _empty_project_ui_tuple("Error loading project.", "Error loading project.")


def delete_project_on_disk(project_name):
    if not project_name:
        raise ValueError("No project name specified.")
    pdir = get_project_dir(project_name)
    if not os.path.exists(pdir):
        raise FileNotFoundError(f"Project '{project_name}' does not exist.")

    shutil.rmtree(pdir)
    app_state.invalidate_epub_cache(pdir)
    app_state.invalidate_epub_cache(project_name)


def rename_project_on_disk(old_name, new_name):
    if not old_name or not new_name:
        raise ValueError("Old and new name must be specified.")

    safe_new_name = sanitize_filename(new_name, default="")
    if not safe_new_name:
        raise ValueError("New name contains only invalid characters.")

    old_pdir = get_project_dir(old_name)
    parent_dir = os.path.dirname(old_pdir)
    new_pdir = os.path.join(parent_dir, safe_new_name)

    if os.path.exists(new_pdir):
        raise FileExistsError(f"A project named '{safe_new_name}' already exists.")

    os.rename(old_pdir, new_pdir)
    app_state.invalidate_epub_cache(old_pdir)
    app_state.invalidate_epub_cache(old_name)
    return safe_new_name


def _delete_ui_noop(msg: str, active_project: str):
    """Returns the 10-element tuple when project deletion is aborted or fails."""
    return (
        msg,
        active_project,
        get_projects_overview(),
        gr.update(),
        gr.update(),
        gr.update(),
        gr.update(),
        gr.update(),
        gr.update(),
        gr.update(),
    )


def delete_project_ui(project_name, active_project, confirm):
    if not confirm:
        return _delete_ui_noop("⚠️ Please check the 'Confirm deletion' box first.", active_project)
    if not project_name:
        return _delete_ui_noop("❌ No active project loaded to delete.", active_project)

    try:
        delete_project_on_disk(project_name)
        new_active = "" if active_project == project_name else active_project
        status = f"🗑️ Project '{project_name}' deleted permanently."
        checklist_up = gr.update(choices=[], value=[]) if active_project == project_name else gr.update()
        audio_up = gr.update(choices=[], value=None) if active_project == project_name else gr.update()
        return (
            status,
            new_active,
            get_projects_overview(),
            checklist_up,
            audio_up,
            False,
            get_progress_bar_html(0.0, "Current Job Progress"),
            get_progress_bar_html(0.0, "Entire Book Progress"),
            None,
            "Project deleted.",
        )
    except Exception as e:
        return _delete_ui_noop(f"❌ Error deleting project: {e}", active_project)


def rename_project_ui(old_name, new_name, active_project):
    if not old_name:
        return "❌ No active project loaded to rename.", active_project, get_projects_overview()
    if not new_name or not new_name.strip():
        return "❌ Please enter a new name.", active_project, get_projects_overview()

    try:
        safe_new_name = rename_project_on_disk(old_name, new_name)
        new_active = safe_new_name if active_project == old_name else active_project
        status = f"✏️ Project '{old_name}' renamed to '{safe_new_name}'."
        return status, new_active, get_projects_overview()
    except Exception as e:
        return f"❌ Error renaming project: {e}", active_project, get_projects_overview()


# --- Batch Chapter Audio Generation ---

def generate_selected_chapters(
    active_project,
    ref_audio,
    preset_dropdown,
    auto_compile,
    selected_chapters,
    dict_table,
    speed,
    chunk_pause,
    chapter_pause,
    title_pause,
    gen_mode,
    num_workers,
    m4b_title,
    m4b_author,
    model_choice=MODEL_TYPE_CHOICES[0],
):
    app_state.resume_generation()

    if not active_project:
        yield (
            get_progress_bar_html(0.0, "Current Job Progress"),
            get_progress_bar_html(0.0, "Entire Book Progress"),
            "❌ No active project loaded. Please select or create a project first.",
            [],
            None,
            gr.update(choices=[], value=None),
        )
        return

    model_type = resolve_model_type(model_choice)
    save_voice_setting(active_project, preset_dropdown, model_type=model_type)

    pdir = get_project_dir(active_project)
    book_title = active_project

    epub_path = _find_project_epub(pdir)
    if not epub_path:
        yield (
            get_progress_bar_html(0.0, "Current Job Progress"),
            get_book_progress_html(book_title),
            f"❌ Error: Could not find any EPUB file in the project folder for '{active_project}'.",
            [],
            None,
            get_completed_chapters(book_title),
        )
        return

    resolved_audio = resolve_ref_audio(ref_audio, preset_dropdown)

    mode_map = {
        "🐢 Standard": "standard",
        "🐢 Standard (FP32, Resumable)": "standard",
        "🚀 Turbo (Resumable)": "turbo",
        "🚀 Fast AMP (FP16, Resumable)": "turbo",
        "⚡ Turbo (In-Memory)": "turbo_memory",
        "⚡ Fast AMP (FP16, In-Memory)": "turbo_memory",
    }
    mode = mode_map.get(gen_mode, "standard")

    dict_table = normalize_dict_table(dict_table)
    save_chapters(book_title, selected_chapters)
    save_dictionary(book_title, dict_table)
    save_pacing(book_title, speed, chunk_pause, chapter_pause, title_pause)

    pacing_params = {
        "speed": float(speed),
        "chunk_pause": float(chunk_pause),
        "chapter_pause": float(chapter_pause),
        "title_pause": float(title_pause),
    }

    log_history = []

    def log(msg):
        t_str = time.strftime("[%H:%M:%S]")
        line = f"{t_str} {msg}"
        log_history.insert(0, line)
        return "\n".join(log_history)

    log_text = log(f"📖 Step 1/3: Parsing EPUB file for '{book_title}'...")
    yield (
        get_progress_bar_html(0.0, "Current Job Progress"),
        get_book_progress_html(book_title),
        log_text,
        get_chapter_status_table(book_title),
        None,
        get_completed_chapters(book_title),
    )
    raw_chapters = get_project_chapters(book_title)

    if not raw_chapters:
        log_text = log("❌ Error: Could not read any chapters from the EPUB file.")
        yield (
            get_progress_bar_html(0.0, "Current Job Progress"),
            get_book_progress_html(book_title),
            log_text,
            [],
            None,
            get_completed_chapters(book_title),
        )
        return

    chapters_to_process = []
    for i, c in enumerate(raw_chapters):
        if c["title"] in selected_chapters or c["original_title"] in selected_chapters:
            c["text"] = apply_dictionary(c["text"], dict_table)
            chapters_to_process.append((i, c))

    if not chapters_to_process:
        log_text = log("⚠️ No chapters selected. Please check the boxes next to the chapters you want to generate.")
        yield (
            get_progress_bar_html(0.0, "Current Job Progress"),
            get_book_progress_html(book_title),
            log_text,
            get_chapter_status_table(book_title),
            None,
            get_completed_chapters(book_title),
        )
        return

    book_total_chunks = 0
    book_completed_chunks = 0
    processed_by_orig = {proc_chap["original_title"]: proc_chap["text"] for _, proc_chap in chapters_to_process}

    for i, c in enumerate(raw_chapters):
        text_to_chunk = processed_by_orig.get(c["original_title"], c["text"])
        c_chunks = prepare_chapter_chunks(c["title"], text_to_chunk)
        book_total_chunks += len(c_chunks)

        c_wav = os.path.join(pdir, f"chapter_{i:04d}.wav")
        if os.path.exists(c_wav):
            book_completed_chunks += len(c_chunks)

    total_chunks = 0
    chapters_needed = []

    prelude_settings = load_prelude_settings(book_title, m4b_title, m4b_author, preset_dropdown)
    if prelude_settings.get("enabled", False):
        prelude_wav = os.path.join(pdir, "prelude.wav")
        prelude_title = prelude_settings.get("chapter_name", "Opening Credits")
        raw_prelude_text = prelude_settings.get("text", "")
        prelude_text = format_prelude_text(raw_prelude_text, m4b_title or book_title, m4b_author, preset_dropdown)
        prelude_chunks = prepare_chapter_chunks(prelude_title, prelude_text)
        book_total_chunks += len(prelude_chunks)
        if os.path.exists(prelude_wav):
            book_completed_chunks += len(prelude_chunks)
        else:
            prelude_chap = {"title": prelude_title, "original_title": "__prelude__", "text": prelude_text}
            chapters_needed.append((-1, prelude_chap, prelude_wav, prelude_chunks))
            total_chunks += len(prelude_chunks)

    for global_idx, chapter in chapters_to_process:
        out_wav = os.path.join(pdir, f"chapter_{global_idx:04d}.wav")
        if not os.path.exists(out_wav):
            chapter_chunks = prepare_chapter_chunks(chapter["title"], chapter["text"])
            chapters_needed.append((global_idx, chapter, out_wav, chapter_chunks))
            total_chunks += len(chapter_chunks)

    if not chapters_needed:
        log_text = log("✅ All selected chapters are already fully generated!")
        book_pct = (book_completed_chunks / book_total_chunks) * 100.0 if book_total_chunks else 0.0
        yield (
            get_progress_bar_html(100.0, "Current Job Progress"),
            get_progress_bar_html(book_pct, "Entire Book Progress"),
            log_text,
            get_chapter_status_table(book_title),
            None,
            get_completed_chapters(book_title),
        )
        return

    for gpu_warning in check_windows_gpu_warnings():
        log_text = log(gpu_warning)

    book_pct = (book_completed_chunks / book_total_chunks) * 100.0 if book_total_chunks else 0.0
    log_text = log(f"⏳ Initializing TTS Model ({model_type}) in isolated GPU worker...")
    yield (
        get_progress_bar_html(0.0, "Current Job Progress"),
        get_progress_bar_html(book_pct, "Entire Book Progress"),
        log_text,
        get_chapter_status_table(book_title),
        None,
        get_completed_chapters(book_title),
    )

    try:
        tts = app_state.get_tts(model_type=model_type)
    except Exception as e:
        log_text = log(f"❌ Failed to initialize TTS GPU worker: {e}")
        yield (
            get_progress_bar_html(0.0, "Current Job Progress"),
            get_progress_bar_html(book_pct, "Entire Book Progress"),
            log_text,
            get_chapter_status_table(book_title),
            None,
            get_completed_chapters(book_title),
        )
        return

    log_text = log(f"🎙️ Step 2/3: Synthesizing Audio ({len(chapters_needed)} chapters, {total_chunks} total chunks)...")
    yield (
        get_progress_bar_html(0.0, "Current Job Progress"),
        get_progress_bar_html(book_pct, "Entire Book Progress"),
        log_text,
        get_chapter_status_table(book_title),
        None,
        get_completed_chapters(book_title),
    )

    session_start_time = time.time()
    session_generated_chunks = 0
    previous_chapters_chunks_done = 0
    current_pct = 0.0

    q = queue.Queue()

    def generator_thread_func():
        nonlocal previous_chapters_chunks_done, current_pct, session_generated_chunks, tts
        app_state.is_generating = True
        app_state.set_keep_awake(True)
        app_state.touch_activity()
        active_workers = max(1, int(num_workers))
        try:
            for _, chapter, out_wav, chapter_chunks in chapters_needed:
                if app_state.check_paused():
                    q.put((
                        "return",
                        current_pct,
                        book_pct,
                        f"⏸️ Generation paused by user before starting '{chapter['title']}'.",
                        get_chapter_status_table(book_title),
                        None,
                    ))
                    return

                title = chapter["title"]
                text = chapter["text"]
                ref_path = resolved_audio if resolved_audio else None

                q.put(("log", current_pct, book_pct, f"▶️ Starting processing for: '{title}' ({len(chapter_chunks)} chunks)"))

                last_c = 0

                def chunk_progress_callback(c, t, increment=False, is_resume=False):
                    nonlocal last_c, current_pct, session_generated_chunks, book_completed_chunks, book_pct
                    app_state.touch_activity()

                    new_chunks = c - last_c
                    if new_chunks > 0:
                        book_completed_chunks += new_chunks
                        book_pct = (book_completed_chunks / book_total_chunks) * 100.0 if book_total_chunks else 0.0
                        if not is_resume:
                            session_generated_chunks += new_chunks
                        last_c = c

                    current_global = previous_chapters_chunks_done + c

                    if session_generated_chunks > 0:
                        elapsed = time.time() - session_start_time
                        avg_time = elapsed / session_generated_chunks
                        remaining = total_chunks - current_global
                        eta_secs = int(remaining * avg_time)
                        m, s = divmod(eta_secs, 60)
                        h, m = divmod(m, 60)
                        eta_str = f"{h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"
                    else:
                        eta_str = "Estimating..."

                    p = current_global / max(1, total_chunks)
                    current_pct = min(p * 100.0, 100.0)

                    status_str = f"📦 '{title}': Chunk {c}/{t} ({current_pct:.1f}% overall) | ETA: {eta_str}"
                    table_update = get_chapter_status_table(book_title) if c == t else gr.update()
                    q.put(("yield", current_pct, book_pct, status_str, table_update, None))

                consecutive_failures = 0
                total_chapter_recoveries = 0
                result = None
                while True:
                    if app_state.check_paused():
                        result = "PAUSED"
                        break

                    session_chunks_before = session_generated_chunks
                    try:
                        if tts is None or (hasattr(tts, "is_alive") and not tts.is_alive()):
                            tts = app_state.get_tts(model_type=model_type)
                        result = tts.generate_chapter_audio(
                            text,
                            out_wav,
                            ref_audio_path=ref_path,
                            progress_callback=chunk_progress_callback,
                            is_paused_callback=app_state.check_paused,
                            pacing_params=pacing_params,
                            mode=mode,
                            num_workers=active_workers,
                            precomputed_chunks=chapter_chunks,
                        )
                    except Exception as e:
                        result = f"ERROR:\n{e}"

                    if result in ("PAUSED", "SUCCESS"):
                        break

                    if is_cuda_fatal_error(result):
                        app_state.unload_tts(force=True)
                        tts = None

                        if session_generated_chunks > session_chunks_before:
                            consecutive_failures = 0

                        if (
                            consecutive_failures < MAX_CUDA_RECOVERY_ATTEMPTS
                            and total_chapter_recoveries < MAX_CHAPTER_CUDA_RECOVERIES
                            and not app_state.check_paused()
                        ):
                            consecutive_failures += 1
                            total_chapter_recoveries += 1

                            is_oom = "out of memory" in str(result).lower()
                            if active_workers > 1 and (is_oom or consecutive_failures >= 2):
                                active_workers = 1 if consecutive_failures >= 3 else max(1, active_workers - 1)

                            recovery_msg = (
                                f"⚠️ GPU/CUDA error on '{title}' "
                                f"(stalled attempt {consecutive_failures}/{MAX_CUDA_RECOVERY_ATTEMPTS}, "
                                f"chapter recovery #{total_chapter_recoveries}). "
                                f"Restarting GPU worker with {active_workers} worker(s) in {int(CUDA_RECOVERY_COOLDOWN_SEC)}s "
                                "(chunk progress preserved)..."
                            )
                            print(f"[{time.strftime('%H:%M:%S')}] {recovery_msg}")
                            q.put(("log", current_pct, book_pct, recovery_msg))
                            cooldown_end = time.monotonic() + CUDA_RECOVERY_COOLDOWN_SEC
                            while time.monotonic() < cooldown_end:
                                if app_state.check_paused():
                                    break
                                time.sleep(0.5)
                            continue
                        print(
                            f"[{time.strftime('%H:%M:%S')}] ❌ GPU recovery limit reached on '{title}' "
                            f"(consecutive stalled: {consecutive_failures}, total chapter recoveries: {total_chapter_recoveries})."
                        )
                        result = (
                            f"{result}\n\n"
                            "💡 Recovery limit reached. To prevent Windows GPU resets (nvlddmkm Event 153 / TDR):\n"
                            "• Set Windows Power Plan → PCI Express → Link State Power Management → Plugged in: Off.\n"
                            "• Set NVIDIA Control Panel → Manage 3D Settings → Power management mode → Prefer maximum performance.\n"
                            "• Double-click fix_tdr_registry.reg and reboot Windows if TdrDelay is unset.\n"
                            "• Close or unload background GPU apps (e.g., Ollama / LLMs) to free VRAM."
                        )
                        break
                    break

                if result == "PAUSED":
                    q.put((
                        "return",
                        current_pct,
                        book_pct,
                        f"⏸️ Generation paused by user during '{title}'. Resume when ready.",
                        get_chapter_status_table(book_title),
                        None,
                    ))
                    return
                elif result != "SUCCESS":
                    error_msg = result if isinstance(result, str) and result != "ERROR" else ""
                    q.put((
                        "return",
                        current_pct,
                        book_pct,
                        f"❌ Error occurred while processing '{title}'.\n\n{error_msg}",
                        get_chapter_status_table(book_title),
                        None,
                    ))
                    return

                q.put(("log", current_pct, book_pct, f"✅ Finished chapter: '{title}'"))
                previous_chapters_chunks_done += len(chapter_chunks)

                if app_state.check_pause_after_chapter():
                    app_state.pause_after_chapter = False
                    q.put((
                        "return",
                        current_pct,
                        book_pct,
                        f"⏸️ Generation paused after chapter '{title}'. Resume when ready.",
                        get_chapter_status_table(book_title),
                        None,
                    ))
                    return

            q.put(("log", 100.0, book_pct, "✅ Step 2/3 Complete: All audio chunks generated successfully!"))
            m4b_file = None
            if auto_compile:
                q.put(("log", 0.0, book_pct, "🎬 Step 3/3: Starting M4B Compilation..."))

                def _auto_compile_cb(percent, elapsed_str, total_str):
                    bar_filled = int(percent / 5)
                    bar_empty = 20 - bar_filled
                    bar = "█" * bar_filled + "░" * bar_empty
                    status_line = f"🎬 Encoding M4B... [{bar}] {percent:.1f}% | Elapsed: {elapsed_str} / {total_str}"
                    q.put(("yield", percent, book_pct, status_line, gr.update(), None))

                m4b_file, compile_msg = _compile_m4b_core(
                    book_title,
                    m4b_title,
                    m4b_author,
                    progress_callback=_auto_compile_cb,
                    selected_chapters=selected_chapters,
                )
                q.put(("log", 100.0, book_pct, f"🎬 {compile_msg}"))
            else:
                q.put(("log", 100.0, book_pct, "⏩ Skipped Step 3/3: Auto-compile is disabled."))

            q.put(("return", 100.0, book_pct, "🎉 Generation Session Finished!", get_chapter_status_table(book_title), m4b_file))
        finally:
            app_state.set_keep_awake(False)
            app_state.is_generating = False
            app_state.touch_activity()

    t = threading.Thread(target=generator_thread_func, daemon=True)
    t.start()

    while True:
        try:
            item = q.get(timeout=0.1)
            msg_type = item[0]
            if msg_type == "log":
                pct, bpct, text_val = item[1], item[2], item[3]
                log_text = log(text_val)
                yield (
                    get_progress_bar_html(pct, "Current Job Progress"),
                    get_progress_bar_html(bpct, "Entire Book Progress"),
                    log_text,
                    gr.update(),
                    None,
                    get_completed_chapters(book_title),
                )
            elif msg_type in ("yield", "return"):
                pct, bpct, val1, val2, val3 = item[1], item[2], item[3], item[4], item[5]
                log_text = log(val1)
                yield (
                    get_progress_bar_html(pct, "Current Job Progress"),
                    get_progress_bar_html(bpct, "Entire Book Progress"),
                    log_text,
                    val2,
                    val3,
                    get_completed_chapters(book_title),
                )
                if msg_type == "return":
                    break
        except queue.Empty:
            if not t.is_alive():
                break
