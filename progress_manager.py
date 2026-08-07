import json
import os

PROJECTS_DIR = "projects"
os.makedirs(PROJECTS_DIR, exist_ok=True)

def get_project_dir(book_title):
    safe_title = "".join([c for c in book_title if c.isalnum() or c in (' ', '_', '-')]).rstrip()
    if not safe_title:
        safe_title = "Unknown_Project"
    pdir = os.path.join(PROJECTS_DIR, safe_title)
    os.makedirs(pdir, exist_ok=True)
    return pdir

def list_projects():
    if not os.path.exists(PROJECTS_DIR):
        return []
    return sorted([d for d in os.listdir(PROJECTS_DIR) if os.path.isdir(os.path.join(PROJECTS_DIR, d))])

def save_progress(book_title, chapter_idx, chunk_idx):
    pdir = get_project_dir(book_title)
    path = os.path.join(pdir, "progress.json")
    data = {"chapter": chapter_idx, "chunk": chunk_idx}
    with open(path, "w", encoding='utf-8') as f:
        json.dump(data, f)

def load_progress(book_title):
    pdir = get_project_dir(book_title)
    path = os.path.join(pdir, "progress.json")
    if os.path.exists(path):
        try:
            with open(path, "r", encoding='utf-8') as f:
                return json.load(f)
        except:
            pass
    return {"chapter": 0, "chunk": 0}

def clear_progress(book_title):
    pdir = get_project_dir(book_title)
    path = os.path.join(pdir, "progress.json")
    if os.path.exists(path):
        os.remove(path)

def save_chapters(book_title, selected_chapters):
    pdir = get_project_dir(book_title)
    path = os.path.join(pdir, "chapters.json")
    with open(path, "w", encoding='utf-8') as f:
        json.dump(selected_chapters, f)

def load_chapters(book_title):
    pdir = get_project_dir(book_title)
    path = os.path.join(pdir, "chapters.json")
    if os.path.exists(path):
        try:
            with open(path, "r", encoding='utf-8') as f:
                return json.load(f)
        except:
            pass
    return None

def save_dictionary(book_title, dict_data):
    pdir = get_project_dir(book_title)
    path = os.path.join(pdir, "dictionary.json")
    with open(path, "w", encoding='utf-8') as f:
        json.dump(dict_data, f)

def load_dictionary(book_title):
    pdir = get_project_dir(book_title)
    path = os.path.join(pdir, "dictionary.json")
    if os.path.exists(path):
        try:
            with open(path, "r", encoding='utf-8') as f:
                return json.load(f)
        except:
            pass
    return [["", ""]]

def save_pacing(book_title, speed, chunk_pause, chapter_pause, title_pause):
    pdir = get_project_dir(book_title)
    path = os.path.join(pdir, "pacing.json")
    with open(path, "w", encoding='utf-8') as f:
        json.dump({
            "speed": float(speed),
            "chunk_pause": float(chunk_pause),
            "chapter_pause": float(chapter_pause),
            "title_pause": float(title_pause)
        }, f)

def load_pacing(book_title):
    pdir = get_project_dir(book_title)
    path = os.path.join(pdir, "pacing.json")
    if os.path.exists(path):
        try:
            with open(path, "r", encoding='utf-8') as f:
                return json.load(f)
        except:
            pass
    return {
        "speed": 1.0,
        "chunk_pause": 800.0,
        "chapter_pause": 1500.0,
        "title_pause": 1000.0
    }

def save_chapter_text(book_title, chapter_title, text):
    pdir = get_project_dir(book_title)
    edits_dir = os.path.join(pdir, "edited_chapters")
    os.makedirs(edits_dir, exist_ok=True)
    
    import hashlib
    # Use hash for safe filename since titles can contain invalid chars
    safe_title = hashlib.md5(chapter_title.encode('utf-8')).hexdigest() + ".txt"
    path = os.path.join(edits_dir, safe_title)
    
    with open(path, "w", encoding='utf-8') as f:
        f.write(text)

def load_chapter_text(book_title, chapter_title):
    pdir = get_project_dir(book_title)
    edits_dir = os.path.join(pdir, "edited_chapters")
    
    import hashlib
    safe_title = hashlib.md5(chapter_title.encode('utf-8')).hexdigest() + ".txt"
    path = os.path.join(edits_dir, safe_title)
    
    if os.path.exists(path):
        try:
            with open(path, "r", encoding='utf-8') as f:
                return f.read()
        except:
            pass
    return None

def save_chapter_title(book_title, original_title, custom_title):
    pdir = get_project_dir(book_title)
    path = os.path.join(pdir, "edited_titles.json")
    titles = load_chapter_titles(book_title)
    titles[original_title] = custom_title
    with open(path, "w", encoding='utf-8') as f:
        json.dump(titles, f)

def load_chapter_titles(book_title):
    pdir = get_project_dir(book_title)
    path = os.path.join(pdir, "edited_titles.json")
    if os.path.exists(path):
        try:
            with open(path, "r", encoding='utf-8') as f:
                return json.load(f)
        except:
            pass
    return {}

def save_voice_setting(book_title, voice_name):
    pdir = get_project_dir(book_title)
    path = os.path.join(pdir, "voice.json")
    with open(path, "w", encoding='utf-8') as f:
        json.dump({"voice_name": voice_name}, f)

def load_voice_setting(book_title):
    pdir = get_project_dir(book_title)
    path = os.path.join(pdir, "voice.json")
    if os.path.exists(path):
        try:
            with open(path, "r", encoding='utf-8') as f:
                return json.load(f).get("voice_name", "Default Voice")
        except:
            pass
    return "Default Voice"


