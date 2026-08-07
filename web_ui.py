import os
import time
import shutil
import re
import threading
import queue
import gradio as gr
import soundfile as sf
from epub_parser import extract_chapters_from_epub, extract_metadata_from_epub
from epub_cache_manager import get_cached_epub_data
from tts_generator import TTSGenerator
from m4b_builder import build_m4b
from progress_manager import list_projects, get_project_dir, save_chapters, load_chapters, save_dictionary, load_dictionary, save_pacing, load_pacing, save_chapter_text, load_chapter_text, save_voice_setting, load_voice_setting

from app_state import app_state
from project_controller import (
    test_voice, apply_dictionary, _compile_m4b_core, compile_m4b_ui,
    get_chapter_status_table, clear_temp_files, save_dict_ui,
    save_pacing_ui, save_chapter_edits_ui, open_project_folder_ui,
    generate_selected_chapters, resolve_ref_audio, get_completed_chapters,
    load_chapter_audio_ui, delete_project_on_disk, rename_project_on_disk,
    get_progress_bar_html, get_book_progress_html, get_project_chapters
)

def pause_generation():
    return app_state.pause_generation()

def pause_chapter_generation():
    return app_state.pause_chapter_generation()

def check_paused():
    return app_state.check_paused()

def delete_project_ui(project_name, active_project, confirm):
    if not confirm:
        return "⚠️ Please check the 'Confirm deletion' box first.", active_project, get_projects_overview(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
    if not project_name:
        return "❌ No active project loaded to delete.", active_project, get_projects_overview(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
        
    try:
        delete_project_on_disk(project_name)
        new_active = "" if active_project == project_name else active_project
        status = f"🗑️ Project '{project_name}' deleted permanently."
        checklist_up = gr.update(choices=[], value=[]) if active_project == project_name else gr.update()
        audio_up = gr.update(choices=[], value=None) if active_project == project_name else gr.update()
        return status, new_active, get_projects_overview(), checklist_up, audio_up, False, get_progress_bar_html(0.0, "Current Job Progress"), get_progress_bar_html(0.0, "Entire Book Progress"), None, "Project deleted."
    except Exception as e:
        return f"❌ Error deleting project: {e}", active_project, get_projects_overview(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update()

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

# --- Preset Management ---
PRESETS_DIR = "presets"
os.makedirs(PRESETS_DIR, exist_ok=True)

def get_presets():
    presets = ["Default Voice"]
    if os.path.exists(PRESETS_DIR):
        files = sorted([f for f in os.listdir(PRESETS_DIR) if f.endswith(('.wav', '.mp3'))])
        presets.extend(files)
    return presets

def save_preset(audio_path, preset_name):
    if not audio_path or not preset_name:
        return gr.update(choices=get_presets()), "Provide both an audio file and a name."
    
    ext = os.path.splitext(audio_path)[1]
    safe_name = "".join([c for c in preset_name if c.isalnum() or c in (' ', '_', '-')]).rstrip()
    if not safe_name:
        safe_name = "custom_voice"
        
    dest_path = os.path.join(PRESETS_DIR, f"{safe_name}{ext}")
    shutil.copy2(audio_path, dest_path)
    
    presets = get_presets()
    return gr.update(choices=presets, value=f"{safe_name}{ext}"), f"Saved as {safe_name}{ext}"


# -------------------------

# --- Project Management ---
def get_projects_overview():
    projects = list_projects()
    overview = []
    for proj in projects:
        pdir = get_project_dir(proj)
        epubs = [f for f in os.listdir(pdir) if f.endswith(".epub")]
        total_ch = 0
        if epubs:
            try:
                chapters = get_project_chapters(proj)
                total_ch = len(chapters)
            except:
                pass
        
        gen_count = len([f for f in os.listdir(pdir) if f.startswith("chapter_") and f.endswith(".wav") and "_chunk_" not in f])
        has_m4b = "Yes" if any(f.endswith(".m4b") for f in os.listdir(pdir)) else "No"
        
        progress_str = f"{gen_count} / {total_ch} Chapters" if total_ch > 0 else f"{gen_count} Chapters"
        overview.append([proj, progress_str, has_m4b])
    return overview

def refresh_projects_ui():
    return get_projects_overview()

def get_chapters_for_ui(book_title, pdir):
    chapters = get_project_chapters(book_title)
    if not chapters:
        return gr.update(choices=[], value=[]), gr.update(choices=[])
    all_titles = [c['title'] for c in chapters]
    
    saved_selection = load_chapters(book_title)
    if saved_selection is not None:
        return gr.update(choices=all_titles, value=saved_selection), gr.update(choices=all_titles)
    else:
        return gr.update(choices=all_titles, value=all_titles), gr.update(choices=all_titles)

def select_all_chapters(project_name):
    if not project_name:
        return gr.update(value=[])
    chapters = get_project_chapters(project_name)
    all_titles = [c['title'] for c in chapters]
    return gr.update(value=all_titles)

def select_no_chapters():
    return gr.update(value=[])

def load_chapter_editor(book_title, chapter_title):
    if not book_title or not chapter_title:
        return "", ""
    
    chapters = get_project_chapters(book_title)
    for c in chapters:
        if c['title'] == chapter_title or c['original_title'] == chapter_title:
            return c['title'], c['text']
            
    return "", ""

def init_project(epub_file):
    if not epub_file:
        return None, "⚠️ Please upload an EPUB.", gr.update(choices=[], value=[]), [["", ""]], 1.0, 800.0, 1500.0, 1000.0, gr.update(choices=[]), None, get_projects_overview(), gr.update(), gr.update(), gr.update()
    
    epub_path = epub_file if isinstance(epub_file, str) else (getattr(epub_file, 'name', None) or getattr(epub_file, 'path', str(epub_file)))
    
    book_title = os.path.basename(epub_path).replace(".epub", "")
    pdir = get_project_dir(book_title)
    
    try:
        dest_epub = os.path.join(pdir, os.path.basename(epub_path))
        shutil.copy2(epub_path, dest_epub)
    except Exception as e:
        return None, f"❌ Error copying EPUB: {e}", [], [["", ""]], 1.0, 800.0, 1500.0, 1000.0, gr.update(choices=[]), None, get_projects_overview(), gr.update(), gr.update(), gr.update()
        
    raw_chapters = get_project_chapters(book_title)
    chapter_titles = [c['title'] for c in raw_chapters]
    
    status_table = get_chapter_status_table(book_title)
    overview_table = get_projects_overview()
    
    meta_title, meta_author = extract_metadata_from_epub(dest_epub)
    t_up = gr.update(value=meta_title) if meta_title else gr.update(value=book_title)
    a_up = gr.update(value=meta_author) if meta_author else gr.update(value="Chatterbox TTS")
    v_up = gr.update(value=load_voice_setting(book_title))
    
    completed_dropdown = get_completed_chapters(book_title)
    initial_val = completed_dropdown.get('value')
    initial_wav = None
    initial_status = "No chapters generated yet."
    if initial_val:
        for i, c in enumerate(raw_chapters):
            if c['title'] == initial_val:
                wav_path = os.path.join(pdir, f"chapter_{i:04d}.wav")
                if os.path.exists(wav_path):
                    initial_wav = wav_path
                    initial_status = f"🔊 Loaded audio for: {initial_val}"
                break
                
    return book_title, f"✅ Created new project: {book_title}", gr.update(choices=chapter_titles, value=chapter_titles), [["", ""]], 1.0, 800.0, 1500.0, 1000.0, gr.update(choices=chapter_titles), status_table, overview_table, t_up, a_up, v_up, completed_dropdown, get_progress_bar_html(0.0, "Current Job Progress"), get_book_progress_html(book_title), initial_wav, initial_status

def load_project(project_name):
    if not project_name:
        return None, "❌ No project selected.", [], [["", ""]], 1.0, 800.0, 1500.0, 1000.0, gr.update(choices=[]), None, get_projects_overview(), gr.update(), gr.update(), gr.update()
    
    pdir = get_project_dir(project_name)
    if not os.path.exists(pdir):
        return None, f"❌ Project '{project_name}' not found.", [], [["", ""]], 1.0, 800.0, 1500.0, 1000.0, gr.update(choices=[]), None, get_projects_overview(), gr.update(), gr.update(), gr.update()
    
    raw_chapters = get_project_chapters(project_name)
    if not raw_chapters:
        return None, f"❌ Could not read chapters from EPUB in {project_name}.", [], [["", ""]], 1.0, 800.0, 1500.0, 1000.0, gr.update(choices=[]), None, get_projects_overview(), gr.update(), gr.update(), gr.update()
        
    chapter_titles = [c['title'] for c in raw_chapters]
    
    sel_chaps = load_chapters(project_name)
    dict_table = load_dictionary(project_name)
    pacing_data = load_pacing(project_name)
    
    status_table = get_chapter_status_table(project_name)
    overview_table = get_projects_overview()
    
    epubs = [f for f in os.listdir(pdir) if f.endswith(".epub")]
    epub_path = os.path.join(pdir, epubs[0]) if epubs else ""
    meta_title, meta_author = extract_metadata_from_epub(epub_path) if epub_path else (None, None)
    t_up = gr.update(value=meta_title) if meta_title else gr.update(value=project_name)
    a_up = gr.update(value=meta_author) if meta_author else gr.update(value="Chatterbox TTS")
    v_up = gr.update(value=load_voice_setting(project_name))
    
    completed_dropdown = get_completed_chapters(project_name)
    initial_val = completed_dropdown.get('value')
    initial_wav = None
    initial_status = "No chapters generated yet."
    if initial_val:
        for i, c in enumerate(raw_chapters):
            if c['title'] == initial_val:
                wav_path = os.path.join(pdir, f"chapter_{i:04d}.wav")
                if os.path.exists(wav_path):
                    initial_wav = wav_path
                    initial_status = f"🔊 Loaded audio for: {initial_val}"
                break
                
    return project_name, f"✅ Loaded project: {project_name}", gr.update(choices=chapter_titles, value=sel_chaps), dict_table, pacing_data["speed"], pacing_data["chunk_pause"], pacing_data["chapter_pause"], pacing_data["title_pause"], gr.update(choices=chapter_titles), status_table, overview_table, t_up, a_up, v_up, completed_dropdown, get_progress_bar_html(0.0, "Current Job Progress"), get_book_progress_html(project_name), initial_wav, initial_status

def load_project_from_table(evt: gr.SelectData):
    row_idx = evt.index[0]
    overview = get_projects_overview()
    if row_idx < len(overview):
        project_name = overview[row_idx][0]
        return load_project(project_name)
    return None, "Error loading project.", [], [["", ""]], 1.0, 800.0, 1500.0, 1000.0, gr.update(choices=[]), None, get_projects_overview(), gr.update(), gr.update(), gr.update(), gr.update(choices=[]), get_progress_bar_html(0.0, "Current Job Progress"), get_progress_bar_html(0.0, "Entire Book Progress"), None, "Error loading project."

# Gradio Interface
with gr.Blocks(title="Chatterbox Audiobook Studio") as demo:
    gr.Markdown("# 🎙️ Chatterbox Audiobook Studio")
    gr.Markdown("Convert your EPUB files into `.m4b` audiobooks with native chapters, manage projects, and preview progress.")
    
    with gr.Tabs():
        with gr.TabItem("📁 Studio & Projects"):
            gr.Markdown("### 1. Project Management")
            
            with gr.Tabs():
                with gr.TabItem("Select Existing Project"):
                    gr.Markdown("Click a project in the table below to load it.")
                    refresh_projects_btn = gr.Button("🔄 Refresh Project List", size="sm")
                    projects_overview_table = gr.Dataframe(
                        headers=["Project Title", "Chapters Generated", "M4B Built"],
                        value=get_projects_overview(),
                        interactive=False,
                        label="Existing Projects Overview (Click to Load)"
                    )
                    
                    with gr.Group():
                        gr.Markdown("### ⚙️ Rename or Delete Loaded Project")
                        gr.Markdown("*Note: To rename or delete, please load the project first.*")
                        with gr.Row():
                            project_op_name = gr.Textbox(label="Rename Project to", placeholder="Enter new project name")
                            confirm_delete_chk = gr.Checkbox(label="Confirm deletion", value=False)
                        with gr.Row():
                            project_rename_btn = gr.Button("✏️ Rename Project", variant="secondary")
                            project_delete_btn = gr.Button("🗑️ Delete Project", variant="stop")
                        project_op_status = gr.Textbox(label="Operation Status", interactive=False)
                    
                with gr.TabItem("Start New Project"):
                    epub_file = gr.File(label="Upload EPUB File", file_types=[".epub"], type="filepath")
                    start_new_btn = gr.Button("Start New Project", variant="primary")
                    
            gr.Markdown("### 2. Generation Console")
            
            with gr.Row():
                active_project_box = gr.Textbox(label="Active Project", interactive=False, placeholder="No project active.")
            
            with gr.Tabs():
                with gr.TabItem("Chapter Selection"):
                    gr.Markdown("Check the chapters you want to generate right now.")
                    with gr.Row():
                        select_all_btn = gr.Button("Select All", size="sm")
                        select_none_btn = gr.Button("Select None", size="sm")
                    chapter_checklist = gr.CheckboxGroup(label="Chapters to Generate", choices=[], interactive=True)
                    chapter_status_table = gr.Dataframe(headers=["Chapter", "Status"], interactive=False)
                    
                with gr.TabItem("Pronunciation Dictionary"):
                    gr.Markdown("Replace words the AI mispronounces. Use exact words (e.g., Original: `Hermione`, Pronunciation: `Her-my-oh-nee`).")
                    dict_table = gr.Dataframe(headers=["Original Word", "Pronunciation"], datatype=["str", "str"], column_count=(2, "fixed"), interactive=True, value=[["", ""]], type="array")
                    save_dict_btn = gr.Button("Save Dictionary", size="sm")
                    dict_status = gr.Textbox(label="Dictionary Status", interactive=False)
                    
                with gr.TabItem("Pacing Controls"):
                    gr.Markdown("Adjust reading speed and add pauses between sentences and chapters.")
                    speed_slider = gr.Slider(0.8, 1.5, value=1.0, step=0.1, label="Speech Speed (x)")
                    chunk_pause_slider = gr.Slider(0, 2000, value=800, step=100, label="Sentence Pause (ms)")
                    chapter_pause_slider = gr.Slider(0, 5000, value=1500, step=500, label="Chapter Pause (ms)")
                    title_pause_slider = gr.Slider(0, 5000, value=1000, step=500, label="Title Pause (ms)")
                    save_pacing_btn = gr.Button("Save Pacing", size="sm")
                    pacing_status = gr.Textbox(label="Pacing Status", interactive=False)
                    
                with gr.TabItem("Chapter Audio Player"):
                    gr.Markdown("Listen to generated chapter audio `.wav` files directly in your browser.")
                    preview_chapter_dropdown = gr.Dropdown(choices=[], label="Select Finished Chapter to Listen", interactive=True)
                    chapter_audio_player = gr.Audio(label="Chapter Audio Player", type="filepath")
                    audio_status_box = gr.Textbox(label="Player Status", interactive=False)

                with gr.TabItem("Chapter Text Editor"):
                    gr.Markdown("Manually edit chapter title, remove footnotes, publisher notes, or fix typos before generation.")
                    editor_chapter_dropdown = gr.Dropdown(choices=[], label="Select Chapter to Edit", interactive=True)
                    editor_title_textbox = gr.Textbox(label="Chapter Title", lines=1)
                    editor_textbox = gr.Textbox(label="Chapter Text", lines=20, max_lines=40)
                    save_editor_btn = gr.Button("Save Chapter Edits", variant="primary", size="sm")
                    editor_status = gr.Textbox(label="Editor Status", interactive=False)
            
            with gr.Column():
                overall_progress_bar = gr.HTML(value=get_progress_bar_html(0.0, "Current Job Progress"))
                book_progress_bar = gr.HTML(value=get_progress_bar_html(0.0, "Entire Book Progress"))
            with gr.Row():
                gen_status = gr.Textbox(label="Status Console Log", interactive=False, lines=12, max_lines=25, autoscroll=True)
            with gr.Row():
                clear_log_btn = gr.Button("Clear Console Log", size="sm")
            
            with gr.Group(visible=False) as confirm_modal:
                gr.Markdown("### 🎙️ Confirm Voice & Generate")
                modal_preset_dropdown = gr.Dropdown(choices=get_presets(), label="Select Voice for Generation")
                gen_mode_radio = gr.Radio(
                    choices=["🐢 Standard", "🚀 Turbo (Resumable)", "⚡ Turbo (In-Memory)"],
                    value="🚀 Turbo (Resumable)",
                    label="Generation Mode",
                    info="Standard: FP32, resumable | Turbo (Resumable): FP16, resumable | Turbo (In-Memory): FP16, fastest, no resume"
                )
                workers_slider = gr.Slider(
                    minimum=1, maximum=6, value=1, step=1,
                    label="Parallel Workers",
                    info="Workers > 1 enables parallel disk-based generation for all modes (resumable). Workers = 1 uses in-memory for Turbo mode."
                )
                auto_compile_checkbox = gr.Checkbox(label="Automatically compile M4B when finished", value=True)
                with gr.Row():
                    confirm_gen_btn = gr.Button("Confirm & Start", variant="primary")
                    cancel_gen_btn = gr.Button("Cancel")

            with gr.Row():
                generate_btn = gr.Button("Generate Selected Chapters", variant="primary")
                pause_chapter_btn = gr.Button("Pause After Chapter", variant="secondary")
                pause_btn = gr.Button("Pause Generation", variant="stop")
            
            with gr.Row():
                compile_btn = gr.Button("Compile M4B from Finished Chapters")
                clear_btn = gr.Button("Clear Temporary Files")
                
            with gr.Row():
                m4b_title_input = gr.Textbox(label="Audiobook Title", placeholder="Leave blank to use project name", scale=2)
                m4b_author_input = gr.Textbox(label="Author", placeholder="Leave blank for 'Chatterbox TTS'", scale=2)
                
            with gr.Row():
                output_audiobook = gr.File(label="Download AudioBook (.m4b)", type="filepath", scale=4)
                open_folder_btn = gr.Button("📂 Open Project Folder", scale=1)
                
        with gr.TabItem("🎙️ Voice Setup & Library"):
            gr.Markdown("### Voice Preset Configuration")
            
            gr.Markdown("**Option A: Select an existing preset**")
            preset_dropdown = gr.Dropdown(choices=get_presets(), value="Default Voice", label="Voice Preset", interactive=True)
            
            gr.Markdown("**Option B: Upload a new reference**")
            ref_audio = gr.Audio(label="Reference Voice Audio (Optional)", type="filepath")
            
            with gr.Row():
                preset_name = gr.Textbox(label="New Preset Name", placeholder="e.g., British Narrator")
                save_preset_btn = gr.Button("Save as Preset")
                
            test_btn = gr.Button("Test Voice Clone", variant="secondary")
            test_output_audio = gr.Audio(label="Cloned Voice Test")
            test_status = gr.Textbox(label="Status", interactive=False)

    # --- Event Wiring ---
    
    # Preset Setup
    save_preset_btn.click(
        fn=save_preset,
        inputs=[ref_audio, preset_name],
        outputs=[preset_dropdown, test_status]
    )
    
    test_btn.click(
        fn=test_voice,
        inputs=[ref_audio, preset_dropdown],
        outputs=[test_output_audio, test_status]
    )
    
    # Project Setup & Console
    refresh_projects_btn.click(
        fn=refresh_projects_ui,
        inputs=[],
        outputs=[projects_overview_table]
    )
    
    project_rename_btn.click(
        fn=rename_project_ui,
        inputs=[active_project_box, project_op_name, active_project_box],
        outputs=[project_op_status, active_project_box, projects_overview_table]
    )
    
    project_delete_btn.click(
        fn=delete_project_ui,
        inputs=[active_project_box, active_project_box, confirm_delete_chk],
        outputs=[project_op_status, active_project_box, projects_overview_table, chapter_checklist, preview_chapter_dropdown, confirm_delete_chk, overall_progress_bar, book_progress_bar, chapter_audio_player, audio_status_box]
    )
    
    save_dict_btn.click(
        fn=save_dict_ui,
        inputs=[active_project_box, dict_table],
        outputs=[dict_status]
    )
    
    save_pacing_btn.click(
        fn=save_pacing_ui,
        inputs=[active_project_box, speed_slider, chunk_pause_slider, chapter_pause_slider, title_pause_slider],
        outputs=[pacing_status]
    )
    
    preview_chapter_dropdown.change(
        fn=load_chapter_audio_ui,
        inputs=[active_project_box, preview_chapter_dropdown],
        outputs=[chapter_audio_player, audio_status_box]
    )
    
    editor_chapter_dropdown.change(
        fn=load_chapter_editor,
        inputs=[active_project_box, editor_chapter_dropdown],
        outputs=[editor_title_textbox, editor_textbox]
    )
    
    save_editor_btn.click(
        fn=save_chapter_edits_ui,
        inputs=[active_project_box, editor_chapter_dropdown, editor_title_textbox, editor_textbox],
        outputs=[editor_status, chapter_checklist, editor_chapter_dropdown, preview_chapter_dropdown, chapter_status_table]
    )
    
    clear_log_btn.click(
        fn=lambda: "", 
        outputs=[gen_status]
    )
    
    open_folder_btn.click(
        fn=open_project_folder_ui,
        inputs=[active_project_box],
        outputs=[gen_status],
        show_progress="hidden"
    )
    
    # Modal Handlers
    def open_modal(current_preset):
        return gr.update(visible=True), gr.update(visible=False), gr.update(choices=get_presets(), value=current_preset)
        
    def close_modal():
        return gr.update(visible=False), gr.update(visible=True)
        
    generate_btn.click(
        fn=open_modal,
        inputs=[preset_dropdown],
        outputs=[confirm_modal, generate_btn, modal_preset_dropdown],
        show_progress="hidden"
    )
    
    cancel_gen_btn.click(
        fn=close_modal,
        inputs=[],
        outputs=[confirm_modal, generate_btn],
        show_progress="hidden"
    )
    
    confirm_gen_btn.click(
        fn=close_modal,
        inputs=[],
        outputs=[confirm_modal, generate_btn],
        show_progress="hidden"
    ).then(
        fn=generate_selected_chapters,
        inputs=[active_project_box, ref_audio, modal_preset_dropdown, auto_compile_checkbox, chapter_checklist, dict_table, speed_slider, chunk_pause_slider, chapter_pause_slider, title_pause_slider, gen_mode_radio, workers_slider, m4b_title_input, m4b_author_input],
        outputs=[overall_progress_bar, book_progress_bar, gen_status, chapter_status_table, output_audiobook, preview_chapter_dropdown],
        show_progress="hidden"
    )
    
    pause_btn.click(
        fn=pause_generation,
        inputs=[],
        outputs=[gen_status]
    )

    pause_chapter_btn.click(
        fn=pause_chapter_generation,
        inputs=[],
        outputs=[gen_status]
    )
    
    compile_btn.click(
        fn=compile_m4b_ui,
        inputs=[active_project_box, m4b_title_input, m4b_author_input],
        outputs=[overall_progress_bar, book_progress_bar, output_audiobook, gen_status],
        show_progress="hidden"
    )
    
    clear_btn.click(
        fn=clear_temp_files,
        inputs=[active_project_box],
        outputs=[gen_status, chapter_status_table]
    )
    
    start_new_btn.click(
        fn=init_project,
        inputs=[epub_file],
        outputs=[active_project_box, gen_status, chapter_checklist, dict_table, speed_slider, chunk_pause_slider, chapter_pause_slider, title_pause_slider, editor_chapter_dropdown, chapter_status_table, projects_overview_table, m4b_title_input, m4b_author_input, preset_dropdown, preview_chapter_dropdown, overall_progress_bar, book_progress_bar, chapter_audio_player, audio_status_box]
    )
    
    projects_overview_table.select(
        fn=load_project_from_table,
        inputs=[],
        outputs=[active_project_box, gen_status, chapter_checklist, dict_table, speed_slider, chunk_pause_slider, chapter_pause_slider, title_pause_slider, editor_chapter_dropdown, chapter_status_table, projects_overview_table, m4b_title_input, m4b_author_input, preset_dropdown, preview_chapter_dropdown, overall_progress_bar, book_progress_bar, chapter_audio_player, audio_status_box]
    )
    
    select_all_btn.click(
        fn=select_all_chapters,
        inputs=[active_project_box],
        outputs=[chapter_checklist]
    )
    
    select_none_btn.click(
        fn=select_no_chapters,
        inputs=[],
        outputs=[chapter_checklist]
    )

if __name__ == "__main__":
    demo.launch(inbrowser=True, server_name="0.0.0.0", server_port=7860, theme=gr.themes.Soft())
