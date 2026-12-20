import asyncio
import json
import os
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional

import soundfile as sf

from app_state import app_state, check_windows_gpu_warnings
from m4b_builder import build_m4b
from progress_manager import (
    PRESETS_DIR,
    PROJECTS_DIR,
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
    load_studio_settings,
    load_voice_setting,
    resolve_ref_audio,
    save_chapter_text,
    save_chapter_title,
    save_chapters,
    save_dictionary,
    save_pacing,
    save_prelude_settings,
    save_studio_settings,
    save_voice_setting,
)
from text_utils import (
    apply_dictionary,
    format_prelude_text,
    get_default_prelude_text,
    normalize_dict_table,
    sanitize_filename,
)
from tts_generator import is_cuda_fatal_error, prepare_chapter_chunks

MAX_CUDA_RECOVERY_ATTEMPTS = 3
MAX_CHAPTER_CUDA_RECOVERIES = 25
CUDA_RECOVERY_COOLDOWN_SEC = 8.0

_MODE_TO_BACKEND = {
    "Fast AMP": "turbo",
    "Standard": "standard",
    "In-Memory": "turbo_memory",
}


def validate_project_name(project_name: str) -> str:
    """Validate that project_name is a safe single directory segment inside PROJECTS_DIR."""
    if not project_name or not isinstance(project_name, str):
        raise ValueError("Project name is required.")
    if any(ch in project_name for ch in ("/", "\\", "\x00")) or project_name in (".", "..") or ".." in project_name:
        raise ValueError("Invalid project name.")
    base = os.path.abspath(PROJECTS_DIR)
    target = os.path.abspath(os.path.join(base, project_name))
    if os.path.dirname(target) != base:
        raise ValueError("Invalid project path.")
    return project_name


def validate_preset_name(preset_name: str) -> str:
    """Validate that preset_name is 'Default Voice' or a safe relative path strictly inside PRESETS_DIR."""
    if not preset_name or preset_name == "Default Voice":
        return "Default Voice"
    if "\x00" in preset_name or ".." in preset_name:
        raise ValueError("Invalid preset name.")
    rel = preset_name.replace("\\", "/").lstrip("/")
    base = os.path.abspath(PRESETS_DIR)
    target = os.path.abspath(os.path.join(base, *rel.split("/")))
    if os.path.commonpath([base, target]) != base or target == base:
        raise ValueError("Invalid preset path.")
    return rel


def _require_project_dir(project_name: str) -> str:
    validate_project_name(project_name)
    pdir = os.path.join(PROJECTS_DIR, project_name)
    if not os.path.isdir(pdir):
        raise FileNotFoundError(f"Project '{project_name}' not found.")
    return pdir


def _find_project_epub(pdir: str) -> Optional[str]:
    if not os.path.isdir(pdir):
        return None
    for f in sorted(os.listdir(pdir)):
        if f.lower().endswith(".epub"):
            return os.path.join(pdir, f)
    return None


def _wav_duration_sec(path: str) -> Optional[float]:
    if not os.path.exists(path):
        return None
    try:
        info = sf.info(path)
        if info.samplerate > 0:
            return round(info.frames / info.samplerate, 2)
    except Exception:
        pass
    return None


def _get_chapters_with_edits(project_name: str):
    pdir = _require_project_dir(project_name)
    epub_path = _find_project_epub(pdir)
    if not epub_path:
        return None, None, []

    meta_title, meta_author, raw_chapters = app_state.get_epub_data_cached(epub_path)
    edited_titles = load_chapter_titles(project_name)
    processed = []
    for idx, c in enumerate(raw_chapters):
        orig_title = c["title"]
        custom_title = edited_titles.get(orig_title, orig_title)
        custom_text = load_chapter_text(project_name, orig_title)
        processed.append({
            "index": idx,
            "original_title": orig_title,
            "title": custom_title,
            "text": custom_text if custom_text is not None else c["text"],
            "edited": (custom_title != orig_title) or (custom_text is not None),
        })
    return meta_title, meta_author, processed


def list_projects_summary() -> List[Dict[str, Any]]:
    results = []
    for proj in list_projects():
        pdir = os.path.join(PROJECTS_DIR, proj)
        files = os.listdir(pdir) if os.path.isdir(pdir) else []
        done_chapters = sum(
            1 for f in files if f.startswith("chapter_") and f.endswith(".wav") and "_chunk_" not in f
        )
        m4b_files = sorted(f for f in files if f.lower().endswith(".m4b"))
        studio = load_studio_settings(proj)

        meta_title = None
        meta_author = None
        total_chapters = 0
        if _find_project_epub(pdir):
            try:
                meta_title, meta_author, chaps = _get_chapters_with_edits(proj)
                total_chapters = len(chaps)
            except Exception:
                pass

        pct = round((done_chapters / total_chapters) * 100) if total_chapters > 0 else 0
        results.append({
            "id": proj,
            "title": studio.get("m4b_title") or meta_title or proj,
            "author": studio.get("m4b_author") or meta_author or "Chatterbox TTS",
            "done_chapters": done_chapters,
            "total_chapters": total_chapters,
            "progress_pct": pct,
            "has_m4b": bool(m4b_files),
            "m4b_filename": m4b_files[0] if m4b_files else None,
        })
    return results


_HASHED_SEG_RE = re.compile(r"^seg_(\d{4})_[0-9a-f]{8}\.wav$")
_SCRIPT_COUNT_CACHE: Dict[str, tuple[float, int]] = {}
_SCRIPT_META_CACHE: Dict[str, tuple[float, Dict[str, Any]]] = {}
_QA_SUMMARY_CACHE: Dict[str, tuple[float, Dict[str, Any]]] = {}


def _get_script_meta(project_name: str, chapter_title: str) -> Dict[str, Any]:
    """Return cached {count, tagged_by, coverage_pct} for a chapter's Director script."""
    import hashlib
    from progress_manager import get_project_dir

    path = os.path.join(
        get_project_dir(project_name),
        "scripts",
        hashlib.md5(chapter_title.encode("utf-8")).hexdigest() + ".json",
    )
    if not os.path.exists(path):
        return {"count": 0, "tagged_by": "", "coverage_pct": None}
    try:
        mtime = os.path.getmtime(path)
        cached = _SCRIPT_META_CACHE.get(path)
        if cached and cached[0] == mtime:
            return cached[1]
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        cnt = len([e for e in (data.get("script") or []) if str(e.get("text", "")).strip()])
        meta = {
            "count": cnt,
            "tagged_by": str(data.get("tagged_by") or ""),
            "coverage_pct": data.get("coverage_pct"),
        }
        _SCRIPT_META_CACHE[path] = (mtime, meta)
        _SCRIPT_COUNT_CACHE[path] = (mtime, cnt)
        return meta
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return {"count": 0, "tagged_by": "", "coverage_pct": None}


def _get_script_segment_count(project_name: str, chapter_title: str) -> int:
    """Return cached segment count for a chapter's Director script (0 if none)."""
    return _get_script_meta(project_name, chapter_title)["count"]


def _get_qa_summary(project_name: str, chapter_title: str) -> Dict[str, Any]:
    """Return cached lightweight QA summary for a chapter."""
    import hashlib
    from progress_manager import get_project_dir

    path = os.path.join(
        get_project_dir(project_name),
        "qa_reports",
        hashlib.md5(chapter_title.encode("utf-8")).hexdigest() + ".json",
    )
    if not os.path.exists(path):
        return {"has_report": False, "needs_review_count": 0, "total_segments": 0}
    try:
        mtime = os.path.getmtime(path)
        cached = _QA_SUMMARY_CACHE.get(path)
        if cached and cached[0] == mtime:
            return cached[1]
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        items = data.get("needs_review") or []
        summary = {
            "has_report": True,
            "needs_review_count": int(data.get("needs_review_count", len(items))),
            "total_segments": int(data.get("total_segments", 0)),
        }
        _QA_SUMMARY_CACHE[path] = (mtime, summary)
        return summary
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return {"has_report": False, "needs_review_count": 0, "total_segments": 0}


def _fmt_hms(seconds: float) -> str:
    secs = max(0, int(seconds))
    m, s = divmod(secs, 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


def get_project_detail(project_name: str) -> Dict[str, Any]:
    pdir = _require_project_dir(project_name)
    meta_title, meta_author, raw_chapters = _get_chapters_with_edits(project_name)
    files = set(os.listdir(pdir)) if os.path.isdir(pdir) else set()

    saved_chaps = load_chapters(project_name)
    dict_table = load_dictionary(project_name)
    pacing = load_pacing(project_name)
    voice_name = load_voice_setting(project_name)
    model_type = load_model_type_setting(project_name)
    studio = load_studio_settings(project_name)

    display_title = studio.get("m4b_title") or meta_title or project_name
    display_author = studio.get("m4b_author") or meta_author or "Chatterbox TTS"
    prelude_raw = load_prelude_settings(project_name, display_title, display_author, voice_name)

    prelude_wav = os.path.join(pdir, "prelude.wav")
    if os.path.exists(prelude_wav):
        prelude_status = "done"
        prelude_dur = _wav_duration_sec(prelude_wav)
    elif any(f.startswith("prelude_chunk_") for f in files):
        prelude_status = "in_progress"
        prelude_dur = None
    else:
        prelude_status = "pending"
        prelude_dur = None

    chapters_out = []
    total_chunks_all = 0
    done_chunks_all = 0
    done_chapters_count = 0
    full_cast_chapters_count = 0
    disabled_fc = set(studio.get("disabled_full_cast") or [])
    fc_global_enabled = bool(studio.get("full_cast_enabled", True))

    for c in raw_chapters:
        idx = c["index"]
        text_for_tts = apply_dictionary(c["text"], dict_table)
        chunks = prepare_chapter_chunks(c["title"], text_for_tts)
        total_chunks = len(chunks)

        wav_name = f"chapter_{idx:04d}.wav"
        wav_path = os.path.join(pdir, wav_name)
        if wav_name in files:
            status = "done"
            done_chunks = total_chunks
            duration_sec = _wav_duration_sec(wav_path)
            done_chapters_count += 1
        else:
            prefix = f"chapter_{idx:04d}_chunk_"
            chunk_count = sum(1 for f in files if f.startswith(prefix) and f.endswith(".wav"))
            if chunk_count > 0:
                status = "in_progress"
                done_chunks = min(total_chunks, chunk_count)
            else:
                status = "pending"
                done_chunks = 0
            duration_sec = None

        selected = (
            True if saved_chaps is None
            else (c["title"] in saved_chaps or c["original_title"] in saved_chaps)
        )
        script_meta = _get_script_meta(project_name, c["title"])
        script_count = script_meta["count"]
        has_script = script_count > 0
        if has_script:
            full_cast_chapters_count += 1
        fc_chapter_enabled = fc_global_enabled and (c["title"] not in disabled_fc)
        is_fc_active = has_script and fc_chapter_enabled
        if is_fc_active:
            total_chunks = script_count
            if status == "done":
                done_chunks = total_chunks
            else:
                seg_dir = os.path.join(pdir, "scripts_audio", f"ch_{idx:04d}")
                if os.path.isdir(seg_dir):
                    unique_segs = set()
                    for f in os.listdir(seg_dir):
                        m = _HASHED_SEG_RE.match(f)
                        if m:
                            unique_segs.add(m.group(1))
                    seg_done = len(unique_segs)
                    if seg_done > 0:
                        status = "in_progress"
                        done_chunks = min(total_chunks, seg_done)
        total_chunks_all += total_chunks
        done_chunks_all += done_chunks
        qa_sum = _get_qa_summary(project_name, c["title"])
        chapters_out.append({
            "index": idx,
            "title": c["title"],
            "original_title": c["original_title"],
            "edited": c["edited"],
            "selected": selected,
            "has_script": has_script,
            "tagged_by": script_meta["tagged_by"],
            "script_coverage_pct": script_meta["coverage_pct"],
            "full_cast": is_fc_active,
            "full_cast_disabled": c["title"] in disabled_fc,
            "qa_has_report": qa_sum["has_report"],
            "qa_needs_review": qa_sum["needs_review_count"],
            "qa_total_segments": qa_sum["total_segments"],
            "status": status,
            "total_chunks": total_chunks,
            "done_chunks": done_chunks,
            "duration_sec": duration_sec,
            "word_count": len(c["text"].split()),
        })

    m4b_files = sorted(f for f in files if f.lower().endswith(".m4b"))
    overall_pct = round((done_chunks_all / total_chunks_all) * 100) if total_chunks_all > 0 else 0

    return {
        "id": project_name,
        "title": display_title,
        "author": display_author,
        "meta_title": meta_title or project_name,
        "meta_author": meta_author or "Chatterbox TTS",
        "voice": voice_name,
        "performance_profile": studio.get("performance_profile", "fast_quality"),
        "model_type": model_type,
        "mode": studio["mode"],
        "num_workers": studio["num_workers"],
        "auto_compile": studio["auto_compile"],
        "full_cast_enabled": fc_global_enabled,
        "disabled_full_cast": list(studio.get("disabled_full_cast") or []),
        "full_cast_chapters": full_cast_chapters_count,
        "qa_mode": studio.get("qa_mode", "fast"),
        "mastering": bool(studio.get("mastering", True)),
        "has_m4b": bool(m4b_files),
        "m4b_filename": m4b_files[0] if m4b_files else None,
        "done_chapters": done_chapters_count,
        "total_chapters": len(chapters_out),
        "done_chunks": done_chunks_all,
        "total_chunks": total_chunks_all,
        "progress_pct": overall_pct,
        "pacing": pacing,
        "dictionary": dict_table,
        "prelude": {
            "enabled": prelude_raw["enabled"],
            "title": prelude_raw["chapter_name"],
            "text": prelude_raw["text"],
            "status": prelude_status,
            "duration_sec": prelude_dur,
        },
        "chapters": chapters_out,
    }


def get_chapter_text_detail(project_name: str, chapter_idx: int) -> Dict[str, Any]:
    _, _, chapters = _get_chapters_with_edits(project_name)
    if chapter_idx < 0 or chapter_idx >= len(chapters):
        raise IndexError("Chapter index out of range.")
    c = chapters[chapter_idx]
    return {
        "index": c["index"],
        "title": c["title"],
        "original_title": c["original_title"],
        "text": c["text"],
        "edited": c["edited"],
        "word_count": len(c["text"].split()),
    }


def save_chapter_edit(project_name: str, chapter_idx: int, new_title: str, new_text: str) -> Dict[str, Any]:
    _, _, chapters = _get_chapters_with_edits(project_name)
    if chapter_idx < 0 or chapter_idx >= len(chapters):
        raise IndexError("Chapter index out of range.")
    c = chapters[chapter_idx]
    orig_title = c["original_title"]
    clean_title = new_title.strip() if new_title and new_title.strip() else orig_title
    save_chapter_text(project_name, orig_title, new_text)
    save_chapter_title(project_name, orig_title, clean_title)
    return get_chapter_text_detail(project_name, chapter_idx)


def save_chapter_selection(project_name: str, selected_indices: List[int]) -> List[str]:
    _, _, chapters = _get_chapters_with_edits(project_name)
    idx_set = set(int(i) for i in selected_indices)
    titles = [c["title"] for c in chapters if c["index"] in idx_set]
    save_chapters(project_name, titles)
    return titles


def create_project_from_epub(filename: str, file_bytes: bytes) -> Dict[str, Any]:
    if not filename or not filename.lower().endswith(".epub"):
        raise ValueError("Please upload a valid .epub file.")
    raw_title = os.path.splitext(os.path.basename(filename))[0]
    safe_title = sanitize_filename(raw_title, default="New_Audiobook")
    pdir = get_project_dir(safe_title)
    dest_epub = os.path.join(pdir, sanitize_filename(raw_title, default="book") + ".epub")
    with open(dest_epub, "wb") as f:
        f.write(file_bytes)
    app_state.invalidate_epub_cache(pdir)
    meta_title, meta_author, chapters = _get_chapters_with_edits(safe_title)
    if not chapters:
        shutil.rmtree(pdir, ignore_errors=True)
        raise ValueError("Could not extract any readable chapters from this EPUB.")
    save_chapters(safe_title, [c["title"] for c in chapters])
    save_studio_settings(
        safe_title,
        m4b_title=meta_title or safe_title,
        m4b_author=meta_author or "Chatterbox TTS",
    )
    return get_project_detail(safe_title)


def rename_project(old_name: str, new_name: str) -> str:
    old_pdir = _require_project_dir(old_name)
    safe_new = sanitize_filename(new_name, default="")
    if not safe_new:
        raise ValueError("New project name contains no valid characters.")
    new_pdir = os.path.join(PROJECTS_DIR, safe_new)
    if os.path.exists(new_pdir):
        raise FileExistsError(f"A project named '{safe_new}' already exists.")
    os.rename(old_pdir, new_pdir)
    app_state.invalidate_epub_cache(old_pdir)
    app_state.invalidate_epub_cache(old_name)
    return safe_new


def delete_project(project_name: str):
    pdir = _require_project_dir(project_name)
    shutil.rmtree(pdir)
    app_state.invalidate_epub_cache(pdir)
    app_state.invalidate_epub_cache(project_name)


def clear_temp_audio(project_name: str) -> int:
    pdir = _require_project_dir(project_name)
    removed = 0
    for f in os.listdir(pdir):
        if (f.startswith("chapter_") and f.endswith(".wav")) or (f.startswith("prelude") and f.endswith(".wav")):
            try:
                os.remove(os.path.join(pdir, f))
                removed += 1
            except Exception:
                pass
    return removed


def reset_chapter_audio(project_name: str, chapter_idx: int, clear_segments: bool = False) -> Dict[str, Any]:
    """Delete generated chapter WAV (and optionally cached segments/chunks) so it can be regenerated."""
    pdir = _require_project_dir(project_name)
    idx = int(chapter_idx)
    if idx < 0:
        raise ValueError("Invalid chapter index.")
    removed = 0
    wav_path = os.path.join(pdir, f"chapter_{idx:04d}.wav")
    if os.path.isfile(wav_path):
        os.remove(wav_path)
        removed += 1
    if clear_segments:
        prefix = f"chapter_{idx:04d}_chunk_"
        for f in os.listdir(pdir):
            if f.startswith(prefix) and f.endswith(".wav"):
                try:
                    os.remove(os.path.join(pdir, f))
                    removed += 1
                except OSError:
                    pass
        seg_dir = os.path.join(pdir, "scripts_audio", f"ch_{idx:04d}")
        if os.path.isdir(seg_dir):
            shutil.rmtree(seg_dir, ignore_errors=True)
            removed += 1
    return {"removed": removed, "cleared_segments": bool(clear_segments)}


def open_project_folder(project_name: str) -> str:
    pdir = os.path.abspath(_require_project_dir(project_name))
    if os.name == "nt":
        os.startfile(pdir)
    return pdir


def resolve_audio_file(project_name: str, target: str) -> str:
    pdir = _require_project_dir(project_name)
    if target == "prelude":
        path = os.path.join(pdir, "prelude.wav")
    else:
        try:
            idx = int(target)
        except ValueError as e:
            raise ValueError("Invalid audio target.") from e
        path = os.path.join(pdir, f"chapter_{idx:04d}.wav")
    if not os.path.isfile(path):
        raise FileNotFoundError("Audio file not generated yet.")
    return path


def resolve_m4b_file(project_name: str) -> str:
    pdir = _require_project_dir(project_name)
    m4b_files = sorted(f for f in os.listdir(pdir) if f.lower().endswith(".m4b"))
    if not m4b_files:
        raise FileNotFoundError("No compiled M4B file found for this project.")
    return os.path.join(pdir, m4b_files[0])


# --- Voice Studio ---

def list_voices() -> List[Dict[str, Any]]:
    from progress_manager import load_presets_meta
    meta_all = load_presets_meta()
    voices = []
    for name in get_presets():
        info = meta_all.get(name) or {}
        if name == "Default Voice":
            voices.append({
                "name": name,
                "display_name": "Default Voice",
                "folder": "",
                "duration_sec": None,
                "is_default": True,
                "meta": info,
            })
        else:
            path = os.path.join(PRESETS_DIR, name)
            folder = name.rsplit("/", 1)[0] if "/" in name else ""
            base = name.rsplit("/", 1)[-1]
            voices.append({
                "name": name,
                "display_name": os.path.splitext(base)[0],
                "folder": folder,
                "duration_sec": _wav_duration_sec(path),
                "is_default": False,
                "meta": info,
            })
    return voices


def save_voice_preset(filename: str, file_bytes: bytes, preset_name: str) -> Dict[str, Any]:
    from progress_manager import load_presets_meta, save_presets_meta
    from voice_library_tools import profile_voice_file

    ext = os.path.splitext(filename or "")[1].lower()
    if ext not in (".wav", ".mp3"):
        raise ValueError("Voice preset must be a .wav or .mp3 file.")
    safe_name = sanitize_filename(preset_name, default="custom_voice")
    dest_name = f"{safe_name}{ext}"
    dest_path = os.path.join(PRESETS_DIR, dest_name)
    with open(dest_path, "wb") as f:
        f.write(file_bytes)

    meta_entry = {}
    try:
        prof = profile_voice_file(dest_path)
        meta_all = load_presets_meta()
        cur = dict(meta_all.get(dest_name) or {})
        cur.setdefault("gender", prof.get("suggested_gender", "unknown"))
        cur.setdefault("lang", "en")
        cur.setdefault("age", "unknown")
        if prof.get("f0_hz") is not None:
            cur["f0_hz"] = prof["f0_hz"]
        cur.setdefault("source", "auto_profile")
        meta_all[dest_name] = cur
        save_presets_meta(meta_all)
        meta_entry = cur
    except Exception:
        pass

    return {
        "name": dest_name,
        "display_name": safe_name,
        "folder": "",
        "duration_sec": _wav_duration_sec(dest_path),
        "is_default": False,
        "meta": meta_entry,
    }


VOICE_TEST_CACHE_DIR = os.path.join("scratch", "voice_test_cache")


def get_voice_test_cache_path(preset_name: str, model_type: str = "turbo") -> str:
    """Return per-preset/model cache path for the last generated voice test sample."""
    import hashlib
    safe_name = validate_preset_name(preset_name)
    mt = model_type if model_type in ("original", "turbo") else "turbo"
    digest = hashlib.sha1(f"{safe_name}|{mt}".encode("utf-8")).hexdigest()[:16]
    os.makedirs(VOICE_TEST_CACHE_DIR, exist_ok=True)
    return os.path.abspath(os.path.join(VOICE_TEST_CACHE_DIR, f"test_{digest}.wav"))


def run_voice_test(preset_name: str, model_type: str = "turbo", force: bool = False) -> tuple[str, bool]:
    """Return (wav_path, from_cache). Uses cached last test by default unless force=True."""
    import shutil
    validate_preset_name(preset_name)
    model_type = model_type if model_type in ("original", "turbo") else "turbo"
    cache_path = get_voice_test_cache_path(preset_name, model_type)
    if not force and os.path.isfile(cache_path) and os.path.getsize(cache_path) > 1000:
        return cache_path, True

    resolved_audio = resolve_ref_audio(None, preset_name)
    test_text = "Hello! This is a test of your custom voice using the Chatterbox text-to-speech model. I hope it sounds great!"
    output_path = os.path.abspath("temp_voice_test.wav")

    for attempt in range(2):
        try:
            tts = app_state.get_tts(model_type=model_type)
            tts.test_voice(resolved_audio, test_text, cache_path)
            shutil.copy2(cache_path, output_path)
            app_state.touch_activity()
            return cache_path, False
        except AssertionError as e:
            app_state.touch_activity()
            raise ValueError(f"Reference audio must be longer than 5.0 seconds for Turbo: {e}") from e
        except Exception as e:
            app_state.touch_activity()
            if is_cuda_fatal_error(e):
                app_state.unload_tts(force=True)
                if attempt == 0:
                    continue
            raise RuntimeError(f"Voice test failed: {e}") from e
    return cache_path, False


# --- GPU Telemetry (cached) ---

_gpu_cache_lock = threading.Lock()
_gpu_cache_ts = 0.0
_gpu_cache_data: Dict[str, Any] = {}


def get_gpu_status() -> Dict[str, Any]:
    global _gpu_cache_ts, _gpu_cache_data
    now = time.monotonic()
    with _gpu_cache_lock:
        if now - _gpu_cache_ts > 4.0 or not _gpu_cache_data:
            info = {
                "name": "NVIDIA GPU",
                "vram_used_gb": 0.0,
                "vram_total_gb": 24.0,
                "temp_c": None,
            }
            try:
                creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                res = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=name,memory.used,memory.total,temperature.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=2,
                    creationflags=creationflags,
                )
                if res.returncode == 0 and res.stdout.strip():
                    parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
                    if len(parts) >= 4:
                        info["name"] = parts[0]
                        info["vram_used_gb"] = round(float(parts[1]) / 1024.0, 1)
                        info["vram_total_gb"] = round(float(parts[2]) / 1024.0, 1)
                        info["temp_c"] = int(float(parts[3]))
            except Exception:
                pass
            _gpu_cache_data = info
            _gpu_cache_ts = now
        gpu_info = dict(_gpu_cache_data)

    tts = app_state._tts
    worker_loaded = tts is not None and (not hasattr(tts, "is_alive") or tts.is_alive())
    worker_model = getattr(tts, "model_type", None) if worker_loaded else None

    return {
        **gpu_info,
        "worker_loaded": worker_loaded,
        "worker_model": worker_model,
        "is_generating": app_state.is_generating,
        "warnings": check_windows_gpu_warnings(),
    }


# --- Background Job Manager & SSE Event Bus ---

class JobManager:
    def __init__(self):
        self._lock = threading.Lock()
        self._subscribers: List[tuple] = []  # (asyncio.AbstractEventLoop, asyncio.Queue)
        self._logs: List[str] = []
        self._state: Dict[str, Any] = {
            "status": "idle",  # idle | generating | compiling
            "project": None,
            "model_type": "turbo",
            "mode": "Fast AMP",
            "active_workers": 1,
            "current_chapter": None,
            "current_chapter_idx": None,
            "current_chunk": 0,
            "total_chunks": 0,
            "job_pct": 0.0,
            "book_pct": 0.0,
            "eta": "Estimating...",
            "pause_after_chapter": False,
            "m4b_pct": 0.0,
            "m4b_elapsed": "00:00",
            "m4b_total": "00:00",
            "last_message": "",
        }

    def subscribe(self, loop: asyncio.AbstractEventLoop) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=200)
        with self._lock:
            self._subscribers.append((loop, q))
        return q

    def unsubscribe(self, q: asyncio.Queue):
        with self._lock:
            self._subscribers = [(lp, sq) for (lp, sq) in self._subscribers if sq is not q]

    def _emit(self, event_type: str, data: Dict[str, Any]):
        with self._lock:
            subs = list(self._subscribers)
        payload = {"type": event_type, "data": data}
        for loop, q in subs:
            try:
                loop.call_soon_threadsafe(self._put_drop_oldest, q, payload)
            except Exception:
                pass

    @staticmethod
    def _put_drop_oldest(q: asyncio.Queue, item: Dict[str, Any]):
        if q.full():
            try:
                q.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            q.put_nowait(item)
        except asyncio.QueueFull:
            pass

    def broadcast(self, event_type: str, data: Dict[str, Any]):
        """Public SSE broadcast hook for sibling background managers (e.g. TaggingManager)."""
        self._emit(event_type, data)

    def _add_log(self, msg: str):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        with self._lock:
            self._logs.insert(0, line)
            if len(self._logs) > 500:
                self._logs = self._logs[:500]
            self._state["last_message"] = msg
        self._emit("log", {"line": line})

    def clear_logs(self):
        with self._lock:
            self._logs.clear()
        self._emit("logs_cleared", {})

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            return {
                **self._state,
                "logs": list(self._logs[:200]),
            }

    def start_generation(self, project_name: str, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        pdir = _require_project_dir(project_name)
        with self._lock:
            if self._state["status"] != "idle":
                raise RuntimeError(f"A job is already running ({self._state['status']}).")

        from progress_manager import PERFORMANCE_PROFILES
        detail = get_project_detail(project_name)
        overrides = overrides or {}
        voice_name = overrides.get("voice", detail["voice"])
        prof_override = overrides.get("performance_profile")
        if prof_override and prof_override in PERFORMANCE_PROFILES:
            spec = PERFORMANCE_PROFILES[prof_override]
            model_type = spec["model_type"]
            mode_label = spec["mode"]
            num_workers = spec["num_workers"]
        else:
            model_type = overrides.get("model_type", detail["model_type"])
            mode_label = overrides.get("mode", detail["mode"])
            max_w = int(os.environ.get("CHATTERBOX_MAX_WORKERS", "3"))
            num_workers = max(1, min(max_w, int(overrides.get("num_workers", detail["num_workers"]))))
        auto_compile = bool(overrides.get("auto_compile", detail["auto_compile"]))

        save_voice_setting(project_name, voice_name, model_type=model_type)
        save_studio_settings(
            project_name,
            mode=mode_label,
            num_workers=num_workers,
            auto_compile=auto_compile,
            m4b_title=detail["title"],
            m4b_author=detail["author"],
            performance_profile=prof_override if (prof_override in PERFORMANCE_PROFILES) else None,
        )

        backend_mode = _MODE_TO_BACKEND.get(mode_label, "turbo")
        resolved_audio = resolve_ref_audio(None, voice_name)
        dict_table = detail["dictionary"]
        pacing_params = detail["pacing"]

        _, _, raw_chapters = _get_chapters_with_edits(project_name)
        selected_set = {c["index"] for c in detail["chapters"] if c["selected"]}

        book_total_chunks = 0
        book_completed_chunks = 0
        chapters_needed = []
        total_chunks = 0

        fc_global = bool(detail.get("full_cast_enabled", True))
        fc_disabled_set = set(detail.get("disabled_full_cast") or [])

        for c in raw_chapters:
            idx = c["index"]
            text_tts = apply_dictionary(c["text"], dict_table)
            c_chunks = prepare_chapter_chunks(c["title"], text_tts)
            sc_count = _get_script_segment_count(project_name, c["title"]) if (fc_global and c["title"] not in fc_disabled_set) else 0
            chap_total = sc_count if sc_count > 0 else len(c_chunks)
            book_total_chunks += chap_total
            out_wav = os.path.join(pdir, f"chapter_{idx:04d}.wav")
            if os.path.exists(out_wav):
                book_completed_chunks += chap_total
            elif idx in selected_set:
                chapters_needed.append((idx, c["title"], text_tts, out_wav, c_chunks, chap_total, sc_count > 0))
                total_chunks += chap_total

        pre = detail["prelude"]
        if pre["enabled"]:
            prelude_wav = os.path.join(pdir, "prelude.wav")
            prelude_text = format_prelude_text(pre["text"], detail["title"], detail["author"], voice_name)
            prelude_chunks = prepare_chapter_chunks(pre["title"], prelude_text)
            book_total_chunks += len(prelude_chunks)
            if os.path.exists(prelude_wav):
                book_completed_chunks += len(prelude_chunks)
            else:
                chapters_needed.insert(0, (-1, pre["title"], prelude_text, prelude_wav, prelude_chunks, len(prelude_chunks), False))
                total_chunks += len(prelude_chunks)

        if not chapters_needed:
            self._add_log("✅ All selected chapters are already generated.")
            return self.get_state()

        app_state.resume_generation()
        book_pct = round((book_completed_chunks / max(1, book_total_chunks)) * 100.0, 1)

        with self._lock:
            self._state.update({
                "status": "generating",
                "project": project_name,
                "model_type": model_type,
                "mode": mode_label,
                "active_workers": num_workers,
                "current_chapter": chapters_needed[0][1],
                "current_chapter_idx": chapters_needed[0][0],
                "current_chunk": 0,
                "total_chunks": chapters_needed[0][5],
                "job_pct": 0.0,
                "book_pct": book_pct,
                "eta": "Estimating...",
                "elapsed_sec": 0.0,
                "rate_per_min": 0.0,
                "stage": "Loading model",
                "full_cast": chapters_needed[0][6],
                "pause_after_chapter": False,
            })
        self._emit("job_state", self.get_state())

        def _worker_thread():
            from collections import deque
            nonlocal book_completed_chunks, book_pct, total_chunks, book_total_chunks
            app_state.is_generating = True
            app_state.set_keep_awake(True)
            app_state.touch_activity()
            active_workers = num_workers
            session_mono = time.monotonic()
            session_generated_chunks = 0
            previous_chunks_done = 0
            rate_window = deque()  # (monotonic_ts, session_generated_chunks)

            try:
                for warn in check_windows_gpu_warnings():
                    self._add_log(warn)

                self._add_log(f"⏳ Initializing TTS Model ({model_type}) in isolated GPU worker...")
                try:
                    tts = app_state.get_tts(model_type=model_type)
                except Exception as e:
                    self._add_log(f"❌ Failed to initialize GPU worker: {e}")
                    return

                self._add_log(f"🎙️ Synthesizing {len(chapters_needed)} chapter(s), {total_chunks} total chunks...")

                for chap_idx, title, text_tts, out_wav, chap_chunks, chap_total, chap_is_fc in chapters_needed:
                    if app_state.check_paused():
                        self._add_log(f"⏸️ Generation paused before '{title}'.")
                        return

                    self._add_log(f"▶️ Starting: '{title}' ({chap_total} {'segments' if chap_is_fc else 'chunks'})")
                    last_c = 0
                    current_stage = "Synthesizing"

                    def _progress_cb(c, t, increment=False, is_resume=False, stage=None):
                        nonlocal last_c, session_generated_chunks, book_completed_chunks, book_pct, total_chunks, book_total_chunks, chap_total, current_stage
                        app_state.touch_activity()
                        if stage:
                            current_stage = stage
                        # Self-heal totals if actual worker count differs from pre-scan
                        if t and t != chap_total:
                            diff = t - chap_total
                            chap_total = t
                            total_chunks = max(1, total_chunks + diff)
                            book_total_chunks = max(1, book_total_chunks + diff)

                        new_chunks = c - last_c
                        if new_chunks > 0:
                            book_completed_chunks += new_chunks
                            book_pct = round(min((book_completed_chunks / max(1, book_total_chunks)) * 100.0, 100.0), 1)
                            if not is_resume:
                                session_generated_chunks += new_chunks
                            last_c = c

                        now_m = time.monotonic()
                        elapsed = max(0.0, now_m - session_mono)
                        rate_window.append((now_m, session_generated_chunks))
                        while len(rate_window) > 2 and (now_m - rate_window[0][0]) > 30.0:
                            rate_window.popleft()

                        current_global = previous_chunks_done + c
                        remaining = max(0, total_chunks - current_global)
                        rate_per_sec = 0.0
                        if session_generated_chunks > 0 and elapsed >= 1.0:
                            if len(rate_window) >= 2 and (rate_window[-1][0] - rate_window[0][0]) >= 8.0:
                                dt = rate_window[-1][0] - rate_window[0][0]
                                dc = rate_window[-1][1] - rate_window[0][1]
                                if dc > 0 and dt > 0:
                                    rate_per_sec = dc / dt
                            if rate_per_sec <= 0:
                                rate_per_sec = session_generated_chunks / elapsed
                            eta_str = _fmt_hms(remaining / rate_per_sec) if remaining > 0 else ("00:00" if current_stage == "Synthesizing" else current_stage)
                        else:
                            eta_str = "Estimating..."

                        job_pct = round(min((current_global / max(1, total_chunks)) * 100.0, 100.0), 1)
                        rate_per_min = round(rate_per_sec * 60.0, 1)
                        payload = {
                            "project": project_name,
                            "chapter_idx": chap_idx,
                            "chapter_title": title,
                            "current_chunk": c,
                            "total_chunks": t or chap_total,
                            "job_pct": job_pct,
                            "book_pct": book_pct,
                            "eta": eta_str,
                            "elapsed_sec": round(elapsed, 1),
                            "rate_per_min": rate_per_min,
                            "stage": current_stage,
                            "full_cast": chap_is_fc,
                            "active_workers": active_workers,
                        }
                        with self._lock:
                            self._state.update({
                                "current_chapter": title,
                                "current_chapter_idx": chap_idx,
                                "current_chunk": c,
                                "total_chunks": t or chap_total,
                                "job_pct": job_pct,
                                "book_pct": book_pct,
                                "eta": eta_str,
                                "elapsed_sec": round(elapsed, 1),
                                "rate_per_min": rate_per_min,
                                "stage": current_stage,
                                "full_cast": chap_is_fc,
                                "active_workers": active_workers,
                            })
                        self._emit("progress", payload)

                    # Auto-detect Full-Cast Director script for this chapter
                    from progress_manager import (
                        load_chapter_script,
                        load_studio_settings,
                        load_voice_map,
                        safe_preset_path,
                        save_qa_report,
                    )
                    from script_director import build_casting_passport, resolve_voice_assignments

                    cur_studio = load_studio_settings(project_name)
                    fc_global = bool(cur_studio.get("full_cast_enabled", True))
                    fc_disabled_set = set(cur_studio.get("disabled_full_cast") or [])
                    script_data = load_chapter_script(project_name, title) if (fc_global and title not in fc_disabled_set) else None
                    use_full_cast = bool(script_data and script_data.get("script"))
                    full_cast_voice_map = {}
                    seg_cache_dir = None
                    if use_full_cast:
                        raw_vm = load_voice_map(project_name)
                        user_paths = {}
                        for spk, rel in raw_vm.items():
                            if spk.startswith("__") or not rel or rel == "Default Voice":
                                continue
                            try:
                                sp = safe_preset_path(rel)
                                if sp and os.path.exists(sp):
                                    user_paths[spk] = sp
                            except ValueError:
                                pass
                        def _safe_existing(rel):
                            if not rel or rel == "Default Voice":
                                return None
                            try:
                                sp = safe_preset_path(rel)
                                return sp if (sp and os.path.exists(sp)) else None
                            except ValueError:
                                return None
                        passport = build_casting_passport(script_data)
                        narrator_p = _safe_existing(raw_vm.get("narrator")) or resolved_audio
                        full_cast_voice_map = resolve_voice_assignments(
                            passport,
                            user_voice_map=user_paths,
                            narrator_voice=narrator_p,
                            generic_male_voice=_safe_existing(raw_vm.get("__generic_male__")),
                            generic_female_voice=_safe_existing(raw_vm.get("__generic_female__")),
                        )
                        seg_cache_dir = os.path.join(pdir, "scripts_audio", f"ch_{chap_idx:04d}")
                        qa_mode_setting = str(cur_studio.get("qa_mode", "fast")).lower()
                        if qa_mode_setting not in ("fast", "strict", "off"):
                            qa_mode_setting = "fast"
                        self._add_log(
                            f"🎭 Full-Cast script detected for '{title}' "
                            f"({len(script_data['script'])} segments, {active_workers} worker(s), Whisper QA={qa_mode_setting})."
                        )

                    consecutive_failures = 0
                    total_chapter_recoveries = 0
                    result = None
                    while True:
                        if app_state.check_paused():
                            result = "PAUSED"
                            break

                        session_before = session_generated_chunks
                        try:
                            if tts is None or (hasattr(tts, "is_alive") and not tts.is_alive()):
                                tts = app_state.get_tts(model_type=model_type)
                            if use_full_cast and hasattr(tts, "generate_script_audio"):
                                result, qa_report = tts.generate_script_audio(
                                    script_data["script"],
                                    full_cast_voice_map,
                                    out_wav,
                                    default_ref_audio_path=full_cast_voice_map.get("narrator") or resolved_audio,
                                    progress_callback=_progress_cb,
                                    is_paused_callback=app_state.check_paused,
                                    mode=backend_mode,
                                    num_workers=active_workers,
                                    qa_max_retries=2,
                                    qa_mode=qa_mode_setting,
                                    context_padding=True,
                                    segment_cache_dir=seg_cache_dir,
                                )
                                if result == "SUCCESS" and isinstance(qa_report, dict):
                                    qa_report["chapter_title"] = title
                                    save_qa_report(project_name, title, qa_report)
                                    nr = qa_report.get("needs_review_count", 0)
                                    self._add_log(
                                        f"✅ QA finished for '{title}': {nr} segment(s) flagged NEEDS_REVIEW."
                                    )
                            else:
                                result = tts.generate_chapter_audio(
                                    text_tts,
                                    out_wav,
                                    ref_audio_path=resolved_audio,
                                    progress_callback=_progress_cb,
                                    is_paused_callback=app_state.check_paused,
                                    pacing_params=pacing_params,
                                    mode=backend_mode,
                                    num_workers=active_workers,
                                    precomputed_chunks=chap_chunks,
                                )
                        except Exception as e:
                            result = f"ERROR:\n{e}"

                        if result in ("PAUSED", "SUCCESS"):
                            break

                        if is_cuda_fatal_error(result):
                            app_state.unload_tts(force=True)
                            tts = None
                            if session_generated_chunks > session_before:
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
                                self._add_log(
                                    f"⚠️ GPU/CUDA error on '{title}' "
                                    f"(stalled {consecutive_failures}/{MAX_CUDA_RECOVERY_ATTEMPTS}, recovery #{total_chapter_recoveries}). "
                                    f"Restarting worker ({active_workers}w) in {int(CUDA_RECOVERY_COOLDOWN_SEC)}s..."
                                )
                                end_wait = time.monotonic() + CUDA_RECOVERY_COOLDOWN_SEC
                                while time.monotonic() < end_wait:
                                    if app_state.check_paused():
                                        break
                                    time.sleep(0.5)
                                continue
                            self._add_log(f"❌ GPU recovery limit reached on '{title}'.")
                            break
                        break

                    if result == "PAUSED":
                        self._add_log(f"⏸️ Generation paused during '{title}'. Resume anytime.")
                        return
                    if result != "SUCCESS":
                        self._add_log(f"❌ Error processing '{title}': {result}")
                        return

                    previous_chunks_done += chap_total
                    self._add_log(f"✅ Finished chapter: '{title}'")
                    self._emit("chapter_done", {"project": project_name, "chapter_idx": chap_idx})

                    if app_state.check_pause_after_chapter():
                        app_state.pause_after_chapter = False
                        self._add_log(f"⏸️ Paused after chapter '{title}'.")
                        return

                self._add_log("🎉 Audio synthesis complete!")
                if auto_compile:
                    self._run_m4b_compile_sync(project_name, detail["title"], detail["author"])
            finally:
                app_state.set_keep_awake(False)
                app_state.is_generating = False
                app_state.touch_activity()
                with self._lock:
                    self._state["status"] = "idle"
                    self._state["pause_after_chapter"] = False
                self._emit("job_state", self.get_state())

        threading.Thread(target=_worker_thread, daemon=True).start()
        return self.get_state()

    def pause_now(self) -> str:
        msg = app_state.pause_generation()
        self._add_log(msg)
        return msg

    def toggle_pause_after_chapter(self) -> bool:
        app_state.pause_after_chapter = not app_state.pause_after_chapter
        val = app_state.pause_after_chapter
        with self._lock:
            self._state["pause_after_chapter"] = val
        self._emit("job_state", self.get_state())
        return val

    def _run_m4b_compile_sync(self, project_name: str, m4b_title: str, m4b_author: str) -> Optional[str]:
        pdir = _require_project_dir(project_name)
        detail = get_project_detail(project_name)
        chapter_wavs = []
        pre = detail["prelude"]
        prelude_wav = os.path.join(pdir, "prelude.wav")
        if pre["enabled"] and os.path.exists(prelude_wav):
            chapter_wavs.append((pre["title"], prelude_wav))

        for c in detail["chapters"]:
            if c["selected"] and c["status"] == "done":
                chapter_wavs.append((c["title"], os.path.join(pdir, f"chapter_{c['index']:04d}.wav")))

        if not chapter_wavs:
            self._add_log("❌ No completed chapters selected to compile into M4B.")
            return None

        final_title = (m4b_title or "").strip() or detail["title"]
        final_author = (m4b_author or "").strip() or detail["author"]
        safe_name = sanitize_filename(final_title, default="audiobook")
        output_m4b = os.path.join(pdir, f"{safe_name}.m4b")

        with self._lock:
            self._state.update({
                "status": "compiling",
                "project": project_name,
                "m4b_pct": 0.0,
            })
        self._emit("job_state", self.get_state())
        self._add_log(f"🎬 Compiling M4B ({len(chapter_wavs)} chapters)...")

        def _cb(pct, elapsed_str, total_str):
            with self._lock:
                self._state.update({
                    "m4b_pct": round(float(pct), 1),
                    "m4b_elapsed": elapsed_str,
                    "m4b_total": total_str,
                })
            self._emit("m4b_progress", {
                "project": project_name,
                "pct": round(float(pct), 1),
                "elapsed": elapsed_str,
                "total": total_str,
            })

        use_mastering = bool(detail.get("mastering", True))
        ok = build_m4b(
            chapter_wavs,
            final_title,
            output_m4b,
            author=final_author,
            progress_callback=_cb,
            mastering=use_mastering,
        )
        if ok and os.path.exists(output_m4b):
            self._add_log(f"✅ M4B ready: {os.path.basename(output_m4b)}")
            self._emit("m4b_done", {"project": project_name, "filename": os.path.basename(output_m4b)})
            return output_m4b
        self._add_log("❌ M4B compilation failed. Check console for FFmpeg errors.")
        return None

    def start_m4b_compile(self, project_name: str, m4b_title: str = "", m4b_author: str = "") -> Dict[str, Any]:
        _require_project_dir(project_name)
        with self._lock:
            if self._state["status"] != "idle":
                raise RuntimeError(f"A job is already running ({self._state['status']}).")
            self._state["status"] = "compiling"
            self._state["project"] = project_name
            self._state["m4b_pct"] = 0.0

        def _compile_thread():
            try:
                self._run_m4b_compile_sync(project_name, m4b_title, m4b_author)
            finally:
                with self._lock:
                    self._state["status"] = "idle"
                self._emit("job_state", self.get_state())

        threading.Thread(target=_compile_thread, daemon=True).start()
        return self.get_state()


job_manager = JobManager()
