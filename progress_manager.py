import hashlib
import json
import os
import shutil
from text_utils import sanitize_filename, get_default_prelude_text, normalize_dict_table

PROJECTS_DIR = "projects"
PRESETS_DIR = "presets"

os.makedirs(PROJECTS_DIR, exist_ok=True)
os.makedirs(PRESETS_DIR, exist_ok=True)

DEFAULT_PACING = {
    "speed": 1.0,
    "chunk_pause": 800.0,
    "chapter_pause": 1500.0,
    "title_pause": 1000.0,
}


def get_project_dir(book_title: str) -> str:
    safe_title = sanitize_filename(book_title, default="Unknown_Project")
    pdir = os.path.join(PROJECTS_DIR, safe_title)
    os.makedirs(pdir, exist_ok=True)
    return pdir


def list_projects() -> list[str]:
    if not os.path.exists(PROJECTS_DIR):
        return []
    return sorted(
        d for d in os.listdir(PROJECTS_DIR)
        if os.path.isdir(os.path.join(PROJECTS_DIR, d))
    )


def _read_json(book_title: str, filename: str, default=None):
    pdir = get_project_dir(book_title)
    path = os.path.join(pdir, filename)
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return default


def _write_json(book_title: str, filename: str, data, indent=None):
    pdir = get_project_dir(book_title)
    path = os.path.join(pdir, filename)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)


# --- Voice Presets ---

def _hidden_presets_path() -> str:
    return os.path.join(PRESETS_DIR, "presets_hidden.json")


def load_hidden_presets() -> set[str]:
    path = _hidden_presets_path()
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                return {str(x).replace("\\", "/") for x in data}
        except Exception:
            pass
    return set()


def save_hidden_presets(hidden_list):
    clean = sorted({str(x).replace("\\", "/") for x in (hidden_list or []) if str(x).strip()})
    os.makedirs(PRESETS_DIR, exist_ok=True)
    with open(_hidden_presets_path(), "w", encoding="utf-8") as f:
        json.dump(clean, f, ensure_ascii=False, indent=2)


def safe_preset_path(preset_name: str):
    """Resolve a preset relative name strictly inside PRESETS_DIR (prevents path traversal)."""
    if not preset_name or preset_name == "Default Voice":
        return None
    rel = str(preset_name).replace("\\", "/").lstrip("/")
    root = os.path.abspath(PRESETS_DIR)
    candidate = os.path.abspath(os.path.join(root, *rel.split("/")))
    if os.path.commonpath([root, candidate]) != root:
        raise ValueError(f"Invalid preset path: {preset_name!r}")
    return candidate


def get_presets(include_hidden: bool = False) -> list[str]:
    """Return available presets recursively (POSIX '/' paths), respecting presets_hidden.json."""
    hidden = set() if include_hidden else load_hidden_presets()
    presets = [] if "Default Voice" in hidden else ["Default Voice"]
    if os.path.exists(PRESETS_DIR):
        found = []
        for dirpath, dirnames, filenames in os.walk(PRESETS_DIR):
            dirnames.sort()
            for fn in sorted(filenames):
                if fn.lower().endswith((".wav", ".mp3", ".flac")):
                    full = os.path.join(dirpath, fn)
                    rel = os.path.relpath(full, PRESETS_DIR).replace("\\", "/")
                    if rel not in hidden:
                        found.append(rel)
        presets.extend(sorted(found))
    return presets


def save_preset_file(audio_path: str, preset_name: str) -> str:
    ext = os.path.splitext(audio_path)[1]
    safe_name = sanitize_filename(preset_name, default="custom_voice")
    filename = f"{safe_name}{ext}"
    dest_path = os.path.join(PRESETS_DIR, filename)
    shutil.copy2(audio_path, dest_path)
    return filename


def resolve_ref_audio(ref_audio, preset_dropdown):
    if ref_audio:
        return ref_audio
    if preset_dropdown and preset_dropdown != "Default Voice":
        return safe_preset_path(preset_dropdown)
    return None


# --- Project Settings Persistence ---

def save_chapters(book_title: str, selected_chapters):
    _write_json(book_title, "chapters.json", selected_chapters)


def load_chapters(book_title: str):
    return _read_json(book_title, "chapters.json", default=None)


def save_dictionary(book_title: str, dict_data):
    _write_json(book_title, "dictionary.json", normalize_dict_table(dict_data))


def load_dictionary(book_title: str):
    data = _read_json(book_title, "dictionary.json", default=None)
    return data if data is not None else [["", ""]]


def save_pacing(book_title: str, speed, chunk_pause, chapter_pause, title_pause):
    _write_json(book_title, "pacing.json", {
        "speed": float(speed),
        "chunk_pause": float(chunk_pause),
        "chapter_pause": float(chapter_pause),
        "title_pause": float(title_pause),
    })


def load_pacing(book_title: str) -> dict:
    data = _read_json(book_title, "pacing.json", default=None)
    if isinstance(data, dict):
        return {**DEFAULT_PACING, **data}
    return dict(DEFAULT_PACING)


def _chapter_edit_path(book_title: str, chapter_title: str) -> str:
    pdir = get_project_dir(book_title)
    edits_dir = os.path.join(pdir, "edited_chapters")
    os.makedirs(edits_dir, exist_ok=True)
    safe_title = hashlib.md5(chapter_title.encode("utf-8")).hexdigest() + ".txt"
    return os.path.join(edits_dir, safe_title)


def save_chapter_text(book_title: str, chapter_title: str, text: str):
    path = _chapter_edit_path(book_title, chapter_title)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def load_chapter_text(book_title: str, chapter_title: str):
    path = _chapter_edit_path(book_title, chapter_title)
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return f.read()
        except Exception:
            pass
    return None


def save_chapter_title(book_title: str, original_title: str, custom_title: str):
    titles = load_chapter_titles(book_title)
    titles[original_title] = custom_title
    _write_json(book_title, "edited_titles.json", titles)


def load_chapter_titles(book_title: str) -> dict:
    data = _read_json(book_title, "edited_titles.json", default=None)
    return data if isinstance(data, dict) else {}


def save_voice_setting(book_title: str, voice_name: str, model_type: str = "original"):
    _write_json(book_title, "voice.json", {
        "voice_name": voice_name,
        "model_type": model_type if model_type in ("original", "turbo") else "original",
    })


def load_voice_setting(book_title: str) -> str:
    data = _read_json(book_title, "voice.json", default=None)
    if isinstance(data, dict):
        return data.get("voice_name", "Default Voice")
    return "Default Voice"


def load_model_type_setting(book_title: str) -> str:
    data = _read_json(book_title, "voice.json", default=None)
    if isinstance(data, dict):
        mt = data.get("model_type", "original")
        if mt in ("original", "turbo"):
            return mt
    return "original"


PERFORMANCE_PROFILES = {
    "eco": {"model_type": "original", "mode": "Fast AMP", "num_workers": 1, "label": "Eco"},
    "fast_quality": {"model_type": "original", "mode": "Fast AMP", "num_workers": 3, "label": "Fast Quality"},
    "express": {"model_type": "turbo", "mode": "Fast AMP", "num_workers": 3, "label": "Express"},
}


def resolve_performance_profile(profile=None, model_type=None, num_workers=None) -> str:
    """Resolve a canonical performance profile ('eco' | 'fast_quality' | 'express')."""
    p = str(profile or "").strip().lower()
    if p in PERFORMANCE_PROFILES:
        return p
    if str(model_type or "").strip().lower() == "turbo":
        return "express"
    try:
        nw = int(num_workers) if num_workers is not None else 3
    except Exception:
        nw = 3
    return "eco" if nw <= 1 else "fast_quality"


DEFAULT_STUDIO_SETTINGS = {
    "performance_profile": "fast_quality",
    "mode": "Fast AMP",
    "num_workers": 3,
    "auto_compile": True,
    "full_cast_enabled": True,
    "disabled_full_cast": [],
    "qa_mode": "fast",
    "mastering": True,
    "m4b_title": "",
    "m4b_author": "",
}


def save_studio_settings(
    book_title: str,
    mode: str = "Fast AMP",
    num_workers: int = 3,
    auto_compile: bool = True,
    m4b_title: str = "",
    m4b_author: str = "",
    full_cast_enabled=None,
    disabled_full_cast=None,
    qa_mode=None,
    mastering=None,
    performance_profile=None,
):
    cur = load_studio_settings(book_title)
    fc_en = cur["full_cast_enabled"] if full_cast_enabled is None else bool(full_cast_enabled)
    fc_dis = cur["disabled_full_cast"] if disabled_full_cast is None else sorted({str(x) for x in disabled_full_cast if str(x).strip()})
    qm = cur.get("qa_mode", "fast") if qa_mode is None else str(qa_mode).lower()
    if qm not in ("fast", "strict", "off"):
        qm = "fast"
    mast = cur.get("mastering", True) if mastering is None else bool(mastering)
    prof = (
        resolve_performance_profile(performance_profile)
        if performance_profile is not None
        else resolve_performance_profile(cur.get("performance_profile"), num_workers=num_workers)
    )
    _write_json(book_title, "studio_settings.json", {
        "performance_profile": prof,
        "mode": mode if mode in ("Fast AMP", "Standard", "In-Memory") else "Fast AMP",
        "num_workers": max(1, min(6, int(num_workers))),
        "auto_compile": bool(auto_compile),
        "full_cast_enabled": fc_en,
        "disabled_full_cast": fc_dis,
        "qa_mode": qm,
        "mastering": mast,
        "m4b_title": str(m4b_title or ""),
        "m4b_author": str(m4b_author or ""),
    }, indent=2)


def load_studio_settings(book_title: str) -> dict:
    data = _read_json(book_title, "studio_settings.json", default=None)
    if isinstance(data, dict):
        merged = {**DEFAULT_STUDIO_SETTINGS, **data}
        if not data.get("performance_profile"):
            mt = load_model_type_setting(book_title)
            merged["performance_profile"] = resolve_performance_profile(None, model_type=mt, num_workers=data.get("num_workers"))
        return merged
    return dict(DEFAULT_STUDIO_SETTINGS)


def save_prelude_settings(book_title: str, enabled: bool, text: str, chapter_name: str = "Opening Credits"):
    clean_name = chapter_name.strip() if chapter_name and chapter_name.strip() else "Opening Credits"
    _write_json(book_title, "prelude.json", {
        "enabled": bool(enabled),
        "text": text,
        "chapter_name": clean_name,
    }, indent=2)


def load_prelude_settings(book_title: str, default_title: str = "", default_author: str = "", default_voice: str = "") -> dict:
    default_text = get_default_prelude_text(default_title, default_author, default_voice)
    data = _read_json(book_title, "prelude.json", default=None)
    if isinstance(data, dict):
        return {
            "enabled": bool(data.get("enabled", False)),
            "text": data.get("text", default_text),
            "chapter_name": data.get("chapter_name", "Opening Credits"),
        }
    return {
        "enabled": False,
        "text": default_text,
        "chapter_name": "Opening Credits",
    }


# --- Director Script, Characters & QA Persistence ---

def save_characters(book_title: str, characters: dict):
    _write_json(book_title, "characters.json", characters or {}, indent=2)


def load_characters(book_title: str) -> dict:
    data = _read_json(book_title, "characters.json", default=None)
    return data if isinstance(data, dict) else {}


def _presets_meta_path() -> str:
    return os.path.join(PRESETS_DIR, "presets_meta.json")


def load_presets_meta() -> dict:
    """Load preset metadata (gender, lang, f0_hz, source) keyed by POSIX relative preset name."""
    path = _presets_meta_path()
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}


def save_presets_meta(meta: dict):
    os.makedirs(PRESETS_DIR, exist_ok=True)
    with open(_presets_meta_path(), "w", encoding="utf-8") as f:
        json.dump(meta or {}, f, ensure_ascii=False, indent=2)


def save_voice_map(book_title: str, voice_map: dict, excluded_voices=None):
    """Save project voice map. Preserves __excluded_voices__ inside voice_map.json (no extra file)."""
    existing = _read_json(book_title, "voice_map.json", default=None)
    if not isinstance(existing, dict):
        existing = {}
    clean = {k: v for k, v in (voice_map or {}).items() if k != "__excluded_voices__"}
    if excluded_voices is not None:
        clean["__excluded_voices__"] = sorted({str(x).replace("\\", "/") for x in excluded_voices if str(x).strip()})
    elif "__excluded_voices__" in existing:
        clean["__excluded_voices__"] = existing["__excluded_voices__"]
    _write_json(book_title, "voice_map.json", clean, indent=2)


def load_voice_map(book_title: str) -> dict:
    """Load speaker->preset assignments (excludes internal metadata keys like __excluded_voices__)."""
    data = _read_json(book_title, "voice_map.json", default=None)
    if not isinstance(data, dict):
        return {}
    return {k: v for k, v in data.items() if k != "__excluded_voices__"}


def load_excluded_voices(book_title: str) -> list[str]:
    data = _read_json(book_title, "voice_map.json", default=None)
    if isinstance(data, dict) and isinstance(data.get("__excluded_voices__"), list):
        return [str(x).replace("\\", "/") for x in data["__excluded_voices__"]]
    return []


def _chapter_json_path(book_title: str, subdir: str, chapter_title: str) -> str:
    pdir = get_project_dir(book_title)
    d = os.path.join(pdir, subdir)
    os.makedirs(d, exist_ok=True)
    name = hashlib.md5(chapter_title.encode("utf-8")).hexdigest() + ".json"
    return os.path.join(d, name)


def save_chapter_script(book_title: str, chapter_title: str, script_data: dict):
    path = _chapter_json_path(book_title, "scripts", chapter_title)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(script_data, f, ensure_ascii=False, indent=2)


def load_chapter_script(book_title: str, chapter_title: str):
    path = _chapter_json_path(book_title, "scripts", chapter_title)
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return None


def save_qa_report(book_title: str, chapter_title: str, report: dict):
    path = _chapter_json_path(book_title, "qa_reports", chapter_title)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)


def load_qa_report(book_title: str, chapter_title: str):
    path = _chapter_json_path(book_title, "qa_reports", chapter_title)
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return None
