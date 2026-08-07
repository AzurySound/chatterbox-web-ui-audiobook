import os
import re
import time
import queue
import threading
import shutil
import soundfile as sf
import gradio as gr

from app_state import app_state
from m4b_builder import build_m4b
from progress_manager import (
    get_project_dir, save_chapters, save_dictionary, save_pacing, 
    save_chapter_text, load_chapter_text, save_voice_setting,
    save_chapter_title, load_chapter_titles
)

def get_project_chapters(book_title):
    if not book_title:
        return []
    pdir = get_project_dir(book_title)
    epubs = [f for f in os.listdir(pdir) if f.endswith(".epub")]
    if not epubs:
        return []
    epub_path = os.path.join(pdir, epubs[0])
    raw_chapters = app_state.get_chapters_cached(epub_path)
    edited_titles = load_chapter_titles(book_title)
    
    processed = []
    for c in raw_chapters:
        orig_title = c['title']
        custom_title = edited_titles.get(orig_title, orig_title)
        custom_text = load_chapter_text(book_title, orig_title)
        processed.append({
            'original_title': orig_title,
            'title': custom_title,
            'text': custom_text if custom_text is not None else c['text']
        })
    return processed

PRESETS_DIR = "presets"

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
    completed = 0
    for i in range(len(chapters)):
        if os.path.exists(os.path.join(pdir, f"chapter_{i:04d}.wav")):
            completed += 1
            
    pct = (completed / len(chapters)) * 100.0 if chapters else 0.0
    return get_progress_bar_html(pct, "Entire Book Progress")

def resolve_ref_audio(ref_audio, preset_dropdown):
    if ref_audio:
        return ref_audio
    if preset_dropdown and preset_dropdown != "Default Voice":
        return os.path.join(PRESETS_DIR, preset_dropdown)
    return None

def test_voice(ref_audio, preset_dropdown):
    resolved_audio = resolve_ref_audio(ref_audio, preset_dropdown)
    if not resolved_audio and preset_dropdown != "Default Voice":
        return None, "Please upload a reference audio file or select a preset."
    
    test_text = "Hello! This is a test of your custom voice using the Chatterbox text-to-speech model. I hope it sounds great!"
    output_path = "temp_voice_test.wav"
    
    tts = app_state.get_tts()
    
    try:
        if resolved_audio:
            wav_cloned = tts.model.generate(test_text, audio_prompt_path=resolved_audio)
        else:
            wav_cloned = tts.model.generate(test_text)
            
        sf.write(output_path, wav_cloned.squeeze().cpu().numpy(), tts.sr)
        return output_path, "Success! Listen to the sample below."
    except Exception as e:
        return None, f"Error generating audio: {str(e)}"

def apply_dictionary(text, dict_data):
    if not dict_data:
        return text
        
    if hasattr(dict_data, "values"):
        dict_data = dict_data.values.tolist()
        
    for row in dict_data:
        if len(row) >= 2:
            orig = row[0]
            repl = row[1]
            if orig and repl and str(orig).strip():
                escaped = re.escape(str(orig).strip())
                pattern = r'\b' + escaped + r'\b'
                text = re.sub(pattern, str(repl).strip(), text)
    return text

def _compile_m4b_core(active_project, m4b_title="", m4b_author="", progress_callback=None):
    if not active_project:
        return None, "❌ No active project."
        
    pdir = get_project_dir(active_project)
    chapters = get_project_chapters(active_project)
    if not chapters:
        return None, "❌ No EPUB found."
    
    chapter_wavs = []
    for i, c in enumerate(chapters):
        wav = os.path.join(pdir, f"chapter_{i:04d}.wav")
        if os.path.exists(wav):
            chapter_wavs.append((c['title'], wav))
            
    if not chapter_wavs:
        return None, "❌ No generated chapters found to compile."
        
    final_title = m4b_title.strip() if m4b_title and m4b_title.strip() else active_project
    final_author = m4b_author.strip() if m4b_author and m4b_author.strip() else "Chatterbox TTS"
    
    safe_filename = "".join([c for c in final_title if c.isalnum() or c in (' ', '_', '-')]).rstrip()
    if not safe_filename:
        safe_filename = "audiobook"
        
    output_m4b = os.path.join(pdir, f"{safe_filename}.m4b")
    success = build_m4b(chapter_wavs, final_title, output_m4b, author=final_author, progress_callback=progress_callback)
    
    if success and os.path.exists(output_m4b):
        return output_m4b, "✅ M4B compiled successfully! File is ready for download."
    return None, "❌ Failed to compile M4B. Check terminal logs for FFmpeg errors."

def compile_m4b_ui(active_project, m4b_title="", m4b_author=""):
    if not active_project:
        yield get_progress_bar_html(0.0, "Current Job Progress"), get_book_progress_html(active_project), None, "❌ No active project."
        return
    
    pdir = get_project_dir(active_project)
    chapters = get_project_chapters(active_project)
    if not chapters:
        yield get_progress_bar_html(0.0, "Current Job Progress"), get_book_progress_html(active_project), None, "❌ No EPUB found."
        return
        
    chapter_wavs = [(c['title'], os.path.join(pdir, f"chapter_{i:04d}.wav"))
                    for i, c in enumerate(chapters)
                    if os.path.exists(os.path.join(pdir, f"chapter_{i:04d}.wav"))]
    
    if not chapter_wavs:
        yield get_progress_bar_html(0.0, "Current Job Progress"), get_book_progress_html(active_project), None, "❌ No generated chapters found to compile."
        return
    
    n_chapters = len(chapter_wavs)
    yield get_progress_bar_html(0.0, "Current Job Progress"), get_book_progress_html(active_project), None, f"🎬 Step 3/3: Starting M4B compilation ({n_chapters} chapters)..."
    
    status_q = queue.Queue()
    result_holder = [None, None]
    
    def _progress_cb(percent, elapsed_str, total_str):
        status_q.put(("progress", percent, elapsed_str, total_str))
    
    def _compile_thread():
        file_path, msg = _compile_m4b_core(active_project, m4b_title, m4b_author, progress_callback=_progress_cb)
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
            bar = '█' * bar_filled + '░' * bar_empty
            status_line = f"🎬 Encoding M4B... [{bar}] {percent:.1f}% | Elapsed: {elapsed_str} / {total_str}"
            yield get_progress_bar_html(percent, "Current Job Progress"), get_book_progress_html(active_project), None, status_line
            
    m4b_path = result_holder[0]
    msg = result_holder[1]
    
    if m4b_path:
        yield get_progress_bar_html(100.0, "Current Job Progress"), get_book_progress_html(active_project), m4b_path, msg
    else:
        yield get_progress_bar_html(0.0, "Current Job Progress"), get_book_progress_html(active_project), None, msg

def get_completed_chapters(book_title):
    if not book_title:
        return gr.update(choices=[], value=None)
    pdir = get_project_dir(book_title)
    chapters = get_project_chapters(book_title)
    if not chapters:
        return gr.update(choices=[], value=None)
    
    completed = []
    for i, c in enumerate(chapters):
        out_wav = os.path.join(pdir, f"chapter_{i:04d}.wav")
        if os.path.exists(out_wav):
            completed.append(c['title'])
            
    val = completed[0] if completed else None
    return gr.update(choices=completed, value=val)

def load_chapter_audio_ui(active_project, chapter_title):
    if not active_project or not chapter_title:
        return None, "No chapter selected."
    pdir = get_project_dir(active_project)
    chapters = get_project_chapters(active_project)
    if not chapters:
        return None, "No EPUB found."
    
    for i, c in enumerate(chapters):
        if c['title'] == chapter_title or c['original_title'] == chapter_title:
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
    
    status_data = []
    for i, c in enumerate(chapters):
        out_wav = os.path.join(pdir, f"chapter_{i:04d}.wav")
        if os.path.exists(out_wav):
            status_data.append([c['title'], "✅ Generated"])
        else:
            chunk_files = [f for f in os.listdir(pdir) if f.startswith(f"chapter_{i:04d}_chunk_")]
            if chunk_files:
                status_data.append([c['title'], f"⏳ In Progress ({len(chunk_files)} chunks)"])
            else:
                status_data.append([c['title'], "❌ Pending"])
                
    return status_data

def clear_temp_files(active_project):
    if not active_project:
        return "❌ No active project.", []
        
    pdir = get_project_dir(active_project)
    count = 0
    if os.path.exists(pdir):
        for f in os.listdir(pdir):
            if f.startswith("chapter_") and f.endswith(".wav"):
                try:
                    os.remove(os.path.join(pdir, f))
                    count += 1
                except:
                    pass
                
    status_data = get_chapter_status_table(active_project)
    return f"🗑️ Cleared {count} temporary audio files.", status_data

def save_dict_ui(project_name, dict_data):
    if not project_name:
        return "❌ No project loaded. Please load a project first."
    
    if hasattr(dict_data, "values"):
        dict_data = dict_data.values.tolist()
    elif hasattr(dict_data, "to_dict"):
        dict_data = dict_data.to_dict(orient="records")
        
    save_dictionary(project_name, dict_data)
    return "💾 Dictionary saved successfully!"

def save_pacing_ui(project_name, speed, chunk_pause, chapter_pause, title_pause):
    if not project_name:
        return "❌ No project loaded."
    save_pacing(project_name, speed, chunk_pause, chapter_pause, title_pause)
    return "⏱️ Pacing settings saved successfully!"

def save_chapter_edits_ui(project_name, selected_title, new_title, text):
    if not project_name or not selected_title:
        return "❌ Please select a project and chapter first.", gr.update(), gr.update(), gr.update(), []
    
    chapters = get_project_chapters(project_name)
    orig_title = selected_title
    for c in chapters:
        if c['title'] == selected_title or c['original_title'] == selected_title:
            orig_title = c['original_title']
            break
            
    save_chapter_text(project_name, orig_title, text)
    save_chapter_title(project_name, orig_title, new_title if new_title and new_title.strip() else orig_title)
    
    chapters_updated = get_project_chapters(project_name)
    all_titles = [c['title'] for c in chapters_updated]
    
    status_table = get_chapter_status_table(project_name)
    completed_dropdown = get_completed_chapters(project_name)
    
    display_title = new_title if new_title and new_title.strip() else orig_title
    return (
        f"💾 Saved edits for '{display_title}'!",
        gr.update(choices=all_titles),
        gr.update(choices=all_titles, value=display_title),
        completed_dropdown,
        status_table
    )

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

def generate_selected_chapters(active_project, ref_audio, preset_dropdown, auto_compile, selected_chapters, dict_table, speed, chunk_pause, chapter_pause, title_pause, gen_mode, num_workers, m4b_title, m4b_author):
    app_state.resume_generation()
    
    if not active_project:
        yield "❌ No active project loaded. Please select or create a project first.", [], None
        return
        
    save_voice_setting(active_project, preset_dropdown)
        
    pdir = get_project_dir(active_project)
    book_title = active_project
    
    epubs = [f for f in os.listdir(pdir) if f.endswith(".epub")]
    if not epubs:
        yield f"❌ Error: Could not find any EPUB file in the project folder for '{active_project}'.", [], None
        return
        
    epub_path = os.path.join(pdir, epubs[0])
    resolved_audio = resolve_ref_audio(ref_audio, preset_dropdown)
    
    mode_map = {
        "🐢 Standard": "standard",
        "🚀 Turbo (Resumable)": "turbo",
        "⚡ Turbo (In-Memory)": "turbo_memory"
    }
    mode = mode_map.get(gen_mode, "standard")
    
    if hasattr(dict_table, "values"):
        dict_table = dict_table.values.tolist()
        
    save_chapters(book_title, selected_chapters)
    save_dictionary(book_title, dict_table)
    save_pacing(book_title, speed, chunk_pause, chapter_pause, title_pause)
    
    pacing_params = {
        "speed": float(speed),
        "chunk_pause": float(chunk_pause),
        "chapter_pause": float(chapter_pause),
        "title_pause": float(title_pause)
    }
    
    log_history = []
    def log(msg):
        t_str = time.strftime("[%H:%M:%S]")
        line = f"{t_str} {msg}"
        log_history.insert(0, line)
        return "\n".join(log_history)

    log_text = log(f"📖 Step 1/3: Parsing EPUB file for '{book_title}'...")
    yield get_progress_bar_html(0.0, "Current Job Progress"), get_book_progress_html(book_title), log_text, get_chapter_status_table(book_title), None, get_completed_chapters(book_title)
    raw_chapters = get_project_chapters(book_title)
    
    if not raw_chapters:
        log_text = log("❌ Error: Could not read any chapters from the EPUB file.")
        yield get_progress_bar_html(0.0, "Current Job Progress"), get_book_progress_html(book_title), log_text, [], None, get_completed_chapters(book_title)
        return

    chapters_to_process = []
    for i, c in enumerate(raw_chapters):
        if c['title'] in selected_chapters or c['original_title'] in selected_chapters:
            c['text'] = apply_dictionary(c['text'], dict_table)
            chapters_to_process.append((i, c))

    if not chapters_to_process:
        log_text = log("⚠️ No chapters selected. Please check the boxes next to the chapters you want to generate.")
        yield get_progress_bar_html(0.0, "Current Job Progress"), get_book_progress_html(book_title), log_text, get_chapter_status_table(book_title), None, get_completed_chapters(book_title)
        return

    log_text = log("⏳ Initializing TTS Model and checking entire book progress...")
    yield get_progress_bar_html(0.0, "Current Job Progress"), get_book_progress_html(book_title), log_text, get_chapter_status_table(book_title), None, get_completed_chapters(book_title)
    tts = app_state.get_tts()
    
    # Calculate book chunk statistics
    book_total_chunks = 0
    book_completed_chunks = 0
    
    # We chunk all chapters to get an accurate total book progress
    for c in raw_chapters:
        # Avoid double-chunking if it's already in chapters_to_process
        text_to_chunk = c['text']
        for proc_idx, proc_chap in chapters_to_process:
            if proc_chap['original_title'] == c['original_title']:
                text_to_chunk = proc_chap['text']
                break
        
        c_chunks = tts.chunk_text(text_to_chunk)
        book_total_chunks += len(c_chunks)
        
        # Check if this chapter is already completely generated
        orig_title = c['original_title']
        global_index = next((i for i, rc in enumerate(raw_chapters) if rc['original_title'] == orig_title), None)
        if global_index is not None:
            c_wav = os.path.join(pdir, f"chapter_{global_index:04d}.wav")
            if os.path.exists(c_wav):
                book_completed_chunks += len(c_chunks)
    
    total_chunks = 0
    chapters_needed = []
    for global_idx, chapter in chapters_to_process:
        out_wav = os.path.join(pdir, f"chapter_{global_idx:04d}.wav")
        if not os.path.exists(out_wav):
            chapter_chunks = tts.chunk_text(chapter['text'])
            chapters_needed.append((global_idx, chapter, out_wav, chapter_chunks))
            total_chunks += len(chapter_chunks)
            
    if not chapters_needed:
        log_text = log("✅ All selected chapters are already fully generated!")
        book_pct = (book_completed_chunks / book_total_chunks) * 100.0 if book_total_chunks else 0.0
        yield get_progress_bar_html(100.0, "Current Job Progress"), get_progress_bar_html(book_pct, "Entire Book Progress"), log_text, get_chapter_status_table(book_title), None, get_completed_chapters(book_title)
        return

    log_text = log(f"🎙️ Step 2/3: Synthesizing Audio ({len(chapters_needed)} chapters, {total_chunks} total chunks)...")
    
    # Start generation UI state
    book_pct = (book_completed_chunks / book_total_chunks) * 100.0 if book_total_chunks else 0.0
    yield get_progress_bar_html(0.0, "Current Job Progress"), get_progress_bar_html(book_pct, "Entire Book Progress"), log_text, get_chapter_status_table(book_title), None, get_completed_chapters(book_title)

    session_start_time = time.time()
    session_generated_chunks = 0
    previous_chapters_chunks_done = 0
    current_pct = 0.0
    
    q = queue.Queue()
    
    def generator_thread_func():
        nonlocal previous_chapters_chunks_done, current_pct, session_generated_chunks
        for global_idx, chapter, out_wav, chapter_chunks in chapters_needed:
            def check_paused():
                return app_state.check_paused()
                
            if check_paused():
                q.put(("return", current_pct, book_pct, f"⏸️ Generation paused by user before starting '{chapter['title']}'.", get_chapter_status_table(book_title), None))
                return
                
            title = chapter['title']
            text = chapter['text']
            ref_path = resolved_audio if resolved_audio else None
            
            q.put(("log", current_pct, book_pct, f"▶️ Starting processing for: '{title}' ({len(chapter_chunks)} chunks)"))
            
            last_c = 0
            
            def chunk_progress_callback(c, t, increment=False, is_resume=False):
                nonlocal last_c, current_pct, session_generated_chunks, book_completed_chunks, book_pct
                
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
            
            result = tts.generate_chapter_audio(
                text, 
                out_wav, 
                ref_audio_path=ref_path, 
                progress_callback=chunk_progress_callback,
                is_paused_callback=check_paused,
                pacing_params=pacing_params,
                mode=mode,
                num_workers=int(num_workers),
                precomputed_chunks=chapter_chunks
            )
            
            if result == "PAUSED":
                q.put(("return", current_pct, book_pct, f"⏸️ Generation paused by user during '{title}'. Resume when ready.", get_chapter_status_table(book_title), None))
                return
            elif result != "SUCCESS":
                error_msg = result if isinstance(result, str) and result != "ERROR" else ""
                q.put(("return", current_pct, book_pct, f"❌ Error occurred while processing '{title}'.\n\n{error_msg}", get_chapter_status_table(book_title), None))
                return
                
            q.put(("log", current_pct, book_pct, f"✅ Finished chapter: '{title}'"))
            previous_chapters_chunks_done += len(chapter_chunks)
            
            if app_state.check_pause_after_chapter():
                app_state.pause_after_chapter = False
                q.put(("return", current_pct, book_pct, f"⏸️ Generation paused after chapter '{title}'. Resume when ready.", get_chapter_status_table(book_title), None))
                return
                
        q.put(("log", 100.0, book_pct, "✅ Step 2/3 Complete: All audio chunks generated successfully!"))
        m4b_file = None
        if auto_compile:
            q.put(("log", 0.0, book_pct, "🎬 Step 3/3: Starting M4B Compilation..."))
            
            def _auto_compile_cb(percent, elapsed_str, total_str):
                bar_filled = int(percent / 5)
                bar_empty = 20 - bar_filled
                bar = '█' * bar_filled + '░' * bar_empty
                status_line = f"🎬 Encoding M4B... [{bar}] {percent:.1f}% | Elapsed: {elapsed_str} / {total_str}"
                q.put(("yield", percent, book_pct, status_line, gr.update(), None))
                
            m4b_file, compile_msg = _compile_m4b_core(book_title, m4b_title, m4b_author, progress_callback=_auto_compile_cb)
            q.put(("log", 100.0, book_pct, f"🎬 {compile_msg}"))
        else:
            q.put(("log", 100.0, book_pct, "⏩ Skipped Step 3/3: Auto-compile is disabled."))
            
        q.put(("return", 100.0, book_pct, "🎉 Generation Session Finished!", get_chapter_status_table(book_title), m4b_file))
        
    t = threading.Thread(target=generator_thread_func)
    t.start()
    
    while True:
        try:
            item = q.get(timeout=0.1)
            msg_type = item[0]
            if msg_type == "log":
                pct, bpct, text_val = item[1], item[2], item[3]
                log_text = log(text_val)
                yield get_progress_bar_html(pct, "Current Job Progress"), get_progress_bar_html(bpct, "Entire Book Progress"), log_text, gr.update(), None, get_completed_chapters(book_title)
            elif msg_type == "yield":
                pct, bpct, val1, val2, val3 = item[1], item[2], item[3], item[4], item[5]
                log_text = log(val1)
                yield get_progress_bar_html(pct, "Current Job Progress"), get_progress_bar_html(bpct, "Entire Book Progress"), log_text, val2, val3, get_completed_chapters(book_title)
            elif msg_type == "return":
                pct, bpct, val1, val2, val3 = item[1], item[2], item[3], item[4], item[5]
                log_text = log(val1)
                yield get_progress_bar_html(pct, "Current Job Progress"), get_progress_bar_html(bpct, "Entire Book Progress"), log_text, val2, val3, get_completed_chapters(book_title)
                break
        except queue.Empty:
            if not t.is_alive():
                break
            pass

def delete_project_on_disk(project_name):
    if not project_name:
        raise ValueError("No project name specified.")
    pdir = get_project_dir(project_name)
    if not os.path.exists(pdir):
        raise FileNotFoundError(f"Project '{project_name}' does not exist.")
        
    shutil.rmtree(pdir)
    # Clear cache
    for k in list(app_state._epub_cache.keys()):
        if k[0].startswith(pdir) or project_name in k[0]:
            app_state._epub_cache.pop(k, None)

def rename_project_on_disk(old_name, new_name):
    if not old_name or not new_name:
        raise ValueError("Old and new name must be specified.")
        
    safe_new_name = "".join([c for c in new_name if c.isalnum() or c in (' ', '_', '-')]).rstrip()
    if not safe_new_name:
        raise ValueError("New name contains only invalid characters.")
        
    old_pdir = get_project_dir(old_name)
    # Get the parent directory of projects, which is "projects"
    parent_dir = os.path.dirname(old_pdir)
    new_pdir = os.path.join(parent_dir, safe_new_name)
    
    if os.path.exists(new_pdir):
        raise FileExistsError(f"A project named '{safe_new_name}' already exists.")
        
    os.rename(old_pdir, new_pdir)
    
    # Clear cache
    for k in list(app_state._epub_cache.keys()):
        if k[0].startswith(old_pdir) or old_name in k[0]:
            app_state._epub_cache.pop(k, None)
            
    return safe_new_name
