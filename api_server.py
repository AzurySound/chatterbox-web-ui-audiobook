import asyncio
import json
import os
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import studio_service
from app_state import app_state
from progress_manager import (
    load_studio_settings,
    save_dictionary,
    save_pacing,
    save_prelude_settings,
    save_studio_settings,
    save_voice_setting,
)
from text_utils import get_default_prelude_text

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_STATIC_DIR = os.path.join(_BASE_DIR, "static")
os.makedirs(_STATIC_DIR, exist_ok=True)

app = FastAPI(title="Chatterbox Audiobook Studio")
app.mount("/static", StaticFiles(directory=_STATIC_DIR), name="static")


def _handle_err(e: Exception):
    if isinstance(e, (ValueError, IndexError)):
        raise HTTPException(status_code=400, detail=str(e))
    if isinstance(e, FileNotFoundError):
        raise HTTPException(status_code=404, detail=str(e))
    if isinstance(e, FileExistsError):
        raise HTTPException(status_code=409, detail=str(e))
    if isinstance(e, RuntimeError):
        raise HTTPException(status_code=409, detail=str(e))
    raise HTTPException(status_code=500, detail=str(e))


class RenameRequest(BaseModel):
    new_name: str


class ChapterSelectionRequest(BaseModel):
    selected_indices: List[int]


class ChapterEditRequest(BaseModel):
    title: str
    text: str


class ProjectSettingsRequest(BaseModel):
    voice: Optional[str] = None
    performance_profile: Optional[str] = None
    model_type: Optional[str] = None
    mode: Optional[str] = None
    num_workers: Optional[int] = None
    auto_compile: Optional[bool] = None
    full_cast_enabled: Optional[bool] = None
    disabled_full_cast: Optional[List[str]] = None
    qa_mode: Optional[str] = None
    mastering: Optional[bool] = None
    m4b_title: Optional[str] = None
    m4b_author: Optional[str] = None


class DictionaryRequest(BaseModel):
    rows: List[List[str]]


class PacingRequest(BaseModel):
    speed: float = 1.0
    chunk_pause: float = 800.0
    chapter_pause: float = 1500.0
    title_pause: float = 1000.0


class PreludeRequest(BaseModel):
    enabled: bool = False
    title: str = "Opening Credits"
    text: str = ""


class StartGenerationRequest(BaseModel):
    project: str
    voice: Optional[str] = None
    performance_profile: Optional[str] = None
    model_type: Optional[str] = None
    mode: Optional[str] = None
    num_workers: Optional[int] = None
    auto_compile: Optional[bool] = None


class CompileM4bRequest(BaseModel):
    m4b_title: str = ""
    m4b_author: str = ""


class VoiceTestRequest(BaseModel):
    preset_name: str = "Default Voice"
    model_type: str = "turbo"
    force: bool = False


@app.get("/")
def serve_index():
    index_path = os.path.join(_STATIC_DIR, "index.html")
    if not os.path.isfile(index_path):
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(index_path)


# --- Projects ---

@app.get("/api/projects")
def api_list_projects():
    return {"projects": studio_service.list_projects_summary()}


@app.post("/api/projects")
async def api_create_project(file: UploadFile = File(...)):
    try:
        content = await file.read()
        detail = await asyncio.to_thread(studio_service.create_project_from_epub, file.filename or "", content)
        return detail
    except Exception as e:
        _handle_err(e)


@app.get("/api/projects/{project}")
def api_get_project(project: str):
    try:
        return studio_service.get_project_detail(project)
    except Exception as e:
        _handle_err(e)


@app.patch("/api/projects/{project}")
def api_rename_project(project: str, body: RenameRequest):
    try:
        new_id = studio_service.rename_project(project, body.new_name)
        return {"id": new_id}
    except Exception as e:
        _handle_err(e)


@app.delete("/api/projects/{project}")
def api_delete_project(project: str):
    try:
        studio_service.delete_project(project)
        return {"ok": True}
    except Exception as e:
        _handle_err(e)


@app.post("/api/projects/{project}/open-folder")
def api_open_folder(project: str):
    try:
        path = studio_service.open_project_folder(project)
        return {"path": path}
    except Exception as e:
        _handle_err(e)


@app.post("/api/projects/{project}/clear-temp")
def api_clear_temp(project: str):
    try:
        removed = studio_service.clear_temp_audio(project)
        return {"removed": removed}
    except Exception as e:
        _handle_err(e)


# --- Chapters & Settings ---

@app.put("/api/projects/{project}/chapters/selection")
def api_save_selection(project: str, body: ChapterSelectionRequest):
    try:
        studio_service.validate_project_name(project)
        titles = studio_service.save_chapter_selection(project, body.selected_indices)
        return {"selected_titles": titles}
    except Exception as e:
        _handle_err(e)


@app.get("/api/projects/{project}/chapters/{idx}")
def api_get_chapter(project: str, idx: int):
    try:
        return studio_service.get_chapter_text_detail(project, idx)
    except Exception as e:
        _handle_err(e)


@app.put("/api/projects/{project}/chapters/{idx}")
def api_save_chapter(project: str, idx: int, body: ChapterEditRequest):
    try:
        return studio_service.save_chapter_edit(project, idx, body.title, body.text)
    except Exception as e:
        _handle_err(e)


@app.delete("/api/projects/{project}/chapters/{idx}/audio")
def api_reset_chapter_audio(project: str, idx: int, clear_segments: bool = False):
    try:
        return studio_service.reset_chapter_audio(project, idx, clear_segments=clear_segments)
    except Exception as e:
        _handle_err(e)


@app.put("/api/projects/{project}/settings")
def api_save_settings(project: str, body: ProjectSettingsRequest):
    try:
        from progress_manager import PERFORMANCE_PROFILES
        detail = studio_service.get_project_detail(project)
        voice = body.voice if body.voice is not None else detail["voice"]
        studio_service.validate_preset_name(voice)
        cur_studio = load_studio_settings(project)

        prof_key = None
        if body.performance_profile and body.performance_profile in PERFORMANCE_PROFILES:
            prof_key = body.performance_profile
            spec = PERFORMANCE_PROFILES[prof_key]
            model_type = spec["model_type"]
            mode_val = spec["mode"]
            workers_val = spec["num_workers"]
        else:
            model_type = body.model_type if body.model_type is not None else detail["model_type"]
            mode_val = body.mode if body.mode is not None else cur_studio["mode"]
            workers_val = body.num_workers if body.num_workers is not None else cur_studio["num_workers"]

        save_voice_setting(project, voice, model_type=model_type)
        save_studio_settings(
            project,
            mode=mode_val,
            num_workers=workers_val,
            auto_compile=body.auto_compile if body.auto_compile is not None else cur_studio["auto_compile"],
            full_cast_enabled=body.full_cast_enabled if body.full_cast_enabled is not None else cur_studio.get("full_cast_enabled", True),
            disabled_full_cast=body.disabled_full_cast if body.disabled_full_cast is not None else cur_studio.get("disabled_full_cast", []),
            qa_mode=body.qa_mode if body.qa_mode is not None else cur_studio.get("qa_mode", "fast"),
            mastering=body.mastering if body.mastering is not None else cur_studio.get("mastering", True),
            m4b_title=body.m4b_title if body.m4b_title is not None else cur_studio["m4b_title"],
            m4b_author=body.m4b_author if body.m4b_author is not None else cur_studio["m4b_author"],
            performance_profile=prof_key,
        )
        return studio_service.get_project_detail(project)
    except Exception as e:
        _handle_err(e)


@app.put("/api/projects/{project}/dictionary")
def api_save_dictionary(project: str, body: DictionaryRequest):
    try:
        studio_service.validate_project_name(project)
        save_dictionary(project, body.rows)
        return {"ok": True}
    except Exception as e:
        _handle_err(e)


@app.put("/api/projects/{project}/pacing")
def api_save_pacing(project: str, body: PacingRequest):
    try:
        studio_service.validate_project_name(project)
        save_pacing(project, body.speed, body.chunk_pause, body.chapter_pause, body.title_pause)
        return {"ok": True}
    except Exception as e:
        _handle_err(e)


@app.put("/api/projects/{project}/prelude")
def api_save_prelude(project: str, body: PreludeRequest):
    try:
        studio_service.validate_project_name(project)
        save_prelude_settings(project, body.enabled, body.text, body.title)
        return {"ok": True}
    except Exception as e:
        _handle_err(e)


@app.post("/api/projects/{project}/prelude/reset")
def api_reset_prelude(project: str):
    try:
        detail = studio_service.get_project_detail(project)
        default_text = get_default_prelude_text(detail["title"], detail["author"], detail["voice"])
        save_prelude_settings(project, True, default_text, "Opening Credits")
        return {"enabled": True, "title": "Opening Credits", "text": default_text}
    except Exception as e:
        _handle_err(e)


# --- Audio & M4B ---

@app.get("/api/projects/{project}/audio/{target}")
def api_stream_audio(project: str, target: str):
    try:
        path = studio_service.resolve_audio_file(project, target)
        return FileResponse(path, media_type="audio/wav", filename=os.path.basename(path))
    except Exception as e:
        _handle_err(e)


@app.post("/api/projects/{project}/compile-m4b")
def api_compile_m4b(project: str, body: CompileM4bRequest):
    try:
        return studio_service.job_manager.start_m4b_compile(project, body.m4b_title, body.m4b_author)
    except Exception as e:
        _handle_err(e)


@app.get("/api/projects/{project}/m4b")
def api_download_m4b(project: str):
    try:
        path = studio_service.resolve_m4b_file(project)
        return FileResponse(path, media_type="audio/mp4", filename=os.path.basename(path))
    except Exception as e:
        _handle_err(e)


# --- Generation & SSE ---

@app.post("/api/generation/start")
def api_start_generation(body: StartGenerationRequest):
    try:
        overrides: Dict[str, Any] = {}
        for k in ("voice", "performance_profile", "model_type", "mode", "num_workers", "auto_compile"):
            v = getattr(body, k)
            if v is not None:
                overrides[k] = v
        return studio_service.job_manager.start_generation(body.project, overrides)
    except Exception as e:
        _handle_err(e)


@app.post("/api/generation/pause")
def api_pause_generation():
    return {"message": studio_service.job_manager.pause_now()}


@app.post("/api/generation/pause-after-chapter")
def api_pause_after_chapter():
    return {"pause_after_chapter": studio_service.job_manager.toggle_pause_after_chapter()}


@app.get("/api/generation/state")
def api_generation_state():
    return studio_service.job_manager.get_state()


@app.post("/api/generation/logs/clear")
def api_clear_logs():
    studio_service.job_manager.clear_logs()
    return {"ok": True}


@app.get("/api/events")
async def api_events():
    loop = asyncio.get_running_loop()
    q = studio_service.job_manager.subscribe(loop)

    async def event_stream():
        try:
            init_payload = json.dumps({"type": "job_state", "data": studio_service.job_manager.get_state()})
            yield f"data: {init_payload}\n\n"
            from llm_director import tagging_manager
            tag_payload = json.dumps({"type": "tag_state", "data": tagging_manager.get_state()})
            yield f"data: {tag_payload}\n\n"
            while True:
                try:
                    event = await asyncio.wait_for(q.get(), timeout=15.0)
                    yield f"data: {json.dumps(event)}\n\n"
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            studio_service.job_manager.unsubscribe(q)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# --- Voices & GPU ---

@app.get("/api/voices")
def api_list_voices():
    return {"voices": studio_service.list_voices()}


@app.post("/api/voices/presets")
async def api_upload_preset(preset_name: str = Form(...), file: UploadFile = File(...)):
    try:
        content = await file.read()
        preset = await asyncio.to_thread(studio_service.save_voice_preset, file.filename or "", content, preset_name)
        return preset
    except Exception as e:
        _handle_err(e)


@app.post("/api/voices/test")
async def api_test_voice(body: VoiceTestRequest):
    try:
        from urllib.parse import quote
        path, cached = await asyncio.to_thread(
            studio_service.run_voice_test, body.preset_name, body.model_type, body.force
        )
        ts = int(os.path.getmtime(path)) if os.path.isfile(path) else 0
        url = f"/api/voices/test-audio?preset={quote(body.preset_name)}&model_type={quote(body.model_type)}&t={ts}"
        return {"audio_url": url, "cached": cached}
    except Exception as e:
        _handle_err(e)


@app.get("/api/voices/test-audio")
def api_voice_test_audio(preset: str = "", model_type: str = "turbo"):
    if preset:
        try:
            cached = studio_service.get_voice_test_cache_path(preset, model_type)
            if os.path.isfile(cached):
                return FileResponse(cached, media_type="audio/wav", filename=os.path.basename(cached))
        except Exception:
            pass
    path = os.path.abspath("temp_voice_test.wav")
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="No test voice audio generated yet.")
    return FileResponse(path, media_type="audio/wav", filename="temp_voice_test.wav")


@app.get("/api/gpu/status")
async def api_gpu_status():
    return await asyncio.to_thread(studio_service.get_gpu_status)


@app.post("/api/gpu/unload")
async def api_gpu_unload():
    msg = await asyncio.to_thread(app_state.unload_tts)
    return {"message": msg, "gpu": await asyncio.to_thread(studio_service.get_gpu_status)}


# --- External LLM Director & Tiered Casting ---

class DirectorPromptRequest(BaseModel):
    book_title: str
    chapter_title: str = ""
    chapter_text: str
    mode: str = "tag_only"


class DirectorAutoTagRequest(BaseModel):
    book_title: str
    chapter_idx: int
    model: str = "qwen2.5:14b"
    pov_speaker: str = "zorian"


@app.get("/api/director/models")
def api_director_models():
    from llm_director import DEFAULT_OLLAMA_MODEL, list_local_ollama_models
    models = list_local_ollama_models()
    return {"models": models, "default": models[0] if models else DEFAULT_OLLAMA_MODEL}


def _run_auto_cast_for_book(
    book_title: str,
    passport: list,
    excluded_voices: list[str] | None = None,
    book_lang: str = "en",
):
    from progress_manager import (
        get_presets,
        load_characters,
        load_excluded_voices,
        load_presets_meta,
        load_voice_map,
        save_voice_map,
    )
    from script_director import auto_assign_voices

    available = get_presets()
    excluded = excluded_voices if excluded_voices is not None else load_excluded_voices(book_title)
    presets_meta = load_presets_meta()
    chars_meta = load_characters(book_title)
    voice_map = auto_assign_voices(
        passport,
        available_voices=available,
        presets_meta=presets_meta,
        existing_voice_map=load_voice_map(book_title),
        excluded_voices=excluded,
        book_lang=book_lang,
        characters_meta=chars_meta,
    )
    save_voice_map(book_title, voice_map, excluded_voices=excluded)
    return {
        "voice_map": voice_map,
        "excluded_voices": excluded,
        "available_voices": available,
        "presets_meta": presets_meta,
        "characters": chars_meta,
    }


class DirectorEstimateRequest(BaseModel):
    book_title: str
    chapter_indices: List[int] = []
    model: str = "qwen2.5:14b"


class DirectorAutoTagStartRequest(BaseModel):
    book_title: str
    chapter_indices: List[int]
    model: str = "qwen2.5:14b"
    pov_speaker: str = "zorian"


class ExternalBatchesRequest(BaseModel):
    book_title: str
    target_dialogues: int = 800
    only_untagged: bool = True
    chapter_indices: Optional[List[int]] = None


class ExternalExportRequest(BaseModel):
    book_title: str
    chapter_indices: List[int]
    follow_up: bool = False


class ExternalImportBatchRequest(BaseModel):
    book_title: str
    raw_llm_output: str
    fallback_chapter_idx: Optional[int] = None


def _is_chapter_already_tagged(project_name: str, chapter_title: str) -> bool:
    tb = str(studio_service._get_script_meta(project_name, chapter_title).get("tagged_by") or "")
    return tb.startswith("llm:") or tb in ("external_llm", "manual", "no_dialogue")


@app.post("/api/director/external/batches")
def api_external_batches(body: ExternalBatchesRequest):
    try:
        from llm_director import split_chapters_into_batches

        _, _, raw_chapters = studio_service._get_chapters_with_edits(body.book_title)
        tagged_count = sum(1 for c in raw_chapters if _is_chapter_already_tagged(body.book_title, c["title"]))

        skip = set()
        allowed = set(body.chapter_indices) if body.chapter_indices is not None else None
        for c in raw_chapters:
            idx = c["index"]
            if allowed is not None and idx not in allowed:
                skip.add(idx)
            elif body.only_untagged and _is_chapter_already_tagged(body.book_title, c["title"]):
                skip.add(idx)

        batches = split_chapters_into_batches(
            raw_chapters,
            target_dialogues=max(0, int(body.target_dialogues)),
            skip_indices=skip,
        )
        return {
            "total_chapters": len(raw_chapters),
            "tagged_chapters": tagged_count,
            "remaining_batches": len(batches),
            "batches": batches,
        }
    except Exception as e:
        _handle_err(e)


@app.post("/api/director/external/export")
def api_external_export(body: ExternalExportRequest):
    try:
        from llm_director import build_external_batch_prompt
        from progress_manager import load_characters

        _, _, raw_chapters = studio_service._get_chapters_with_edits(body.book_title)
        targets = [raw_chapters[i] for i in body.chapter_indices if 0 <= i < len(raw_chapters)]
        if not targets:
            raise ValueError("No valid chapters selected for export.")
        chars = load_characters(body.book_title)
        prompt = build_external_batch_prompt(targets, chars, follow_up=body.follow_up)
        return {
            "prompt": prompt,
            "chapters": len(targets),
            "est_tokens": int(len(prompt) / 3.8),
        }
    except Exception as e:
        _handle_err(e)


@app.post("/api/director/external/import")
def api_external_import(body: ExternalImportBatchRequest):
    try:
        from llm_director import (
            assemble_script_from_attributions,
            parse_external_batch_response,
            segment_chapter_lossless,
            validate_and_repair_attributions,
        )
        from progress_manager import load_characters, save_chapter_script, save_characters
        from script_director import build_casting_passport, merge_adjacent_same_speaker, parse_and_validate_script
        from tag_book_llm import rebuild_book_passport

        parsed_resp = parse_external_batch_response(body.raw_llm_output)
        _, _, raw_chapters = studio_service._get_chapters_with_edits(body.book_title)
        bible = load_characters(body.book_title)

        added_chars = []
        for k, v in (parsed_resp["new_characters"] or {}).items():
            if k not in bible:
                bible[k] = v
                added_chars.append(k)

        imported = []
        total_dialogues = 0
        last_passport = []

        for ch_entry in parsed_resp["chapters"]:
            c_idx = ch_entry["chapter_idx"]
            if c_idx is None:
                c_idx = body.fallback_chapter_idx
            if c_idx is None or c_idx < 0 or c_idx >= len(raw_chapters):
                continue
            ch = raw_chapters[c_idx]
            items, refs = segment_chapter_lossless(ch["title"], ch["text"])
            repaired, warnings = validate_and_repair_attributions(refs, ch_entry["attributions"], bible)
            validated = assemble_script_from_attributions(items, repaired, bible)
            matched = sum(1 for r in refs if r["id"] in ch_entry["attributions"])
            cov = round((matched / max(1, len(refs))) * 100.0, 1)
            validated["coverage_pct"] = cov
            validated["tagged_by"] = "external_llm"
            save_chapter_script(body.book_title, ch["title"], validated)
            total_dialogues += len(refs)
            last_passport = build_casting_passport(validated)
            imported.append({
                "chapter_idx": c_idx,
                "title": ch["title"],
                "dialogues": len(refs),
                "matched": matched,
                "coverage_pct": cov,
                "warnings": len(warnings),
            })

        # Fallback: handle legacy full {"script": [...]} JSON blocks
        for full_obj in parsed_resp["full_scripts"]:
            if body.fallback_chapter_idx is None or body.fallback_chapter_idx >= len(raw_chapters):
                continue
            ch = raw_chapters[body.fallback_chapter_idx]
            parsed = parse_and_validate_script(json.dumps(full_obj))
            parsed["script"] = merge_adjacent_same_speaker(parsed["script"])
            parsed["tagged_by"] = "external_llm"
            for name, info in parsed["characters"].items():
                if name not in bible:
                    bible[name] = info
                    added_chars.append(name)
            save_chapter_script(body.book_title, ch["title"], parsed)
            dlg_cnt = sum(1 for e in parsed["script"] if e.get("role") not in ("narration", "title"))
            total_dialogues += dlg_cnt
            last_passport = build_casting_passport(parsed)
            imported.append({
                "chapter_idx": body.fallback_chapter_idx,
                "title": ch["title"],
                "dialogues": dlg_cnt,
                "matched": dlg_cnt,
                "coverage_pct": 100.0,
                "warnings": 0,
            })

        save_characters(body.book_title, bible)
        if imported:
            rebuild_book_passport(body.book_title, raw_chapters)
            cast_res = _run_auto_cast_for_book(body.book_title, last_passport)
        else:
            cast_res = _run_auto_cast_for_book(body.book_title, [])

        return {
            "imported": imported,
            "total_dialogues": total_dialogues,
            "new_characters": added_chars,
            "truncated": bool(parsed_resp["truncated"]),
            **cast_res,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        _handle_err(e)


@app.post("/api/director/estimate")
def api_director_estimate(body: DirectorEstimateRequest):
    try:
        from llm_director import estimate_tagging_work
        _, _, raw_chapters = studio_service._get_chapters_with_edits(body.book_title)
        targets = [raw_chapters[i] for i in body.chapter_indices if 0 <= i < len(raw_chapters)]
        return estimate_tagging_work(targets, model=body.model)
    except Exception as e:
        _handle_err(e)


@app.post("/api/director/auto-tag/start")
def api_director_auto_tag_start(body: DirectorAutoTagStartRequest):
    try:
        if app_state.is_generating:
            raise HTTPException(
                status_code=409,
                detail="Audio generation is currently running. Pause it before starting Local LLM Auto-Tagging (VRAM protection).",
            )
        from llm_director import tagging_manager
        _, _, raw_chapters = studio_service._get_chapters_with_edits(body.book_title)

        def _unload_idle_tts():
            try:
                app_state.unload_tts()
            except Exception:
                pass

        return tagging_manager.start(
            project_name=body.book_title,
            all_chapters=raw_chapters,
            chapter_indices=body.chapter_indices,
            model=body.model,
            broadcast_fn=studio_service.job_manager.broadcast,
            pov_speaker=body.pov_speaker,
            before_start_hook=_unload_idle_tts,
        )
    except HTTPException:
        raise
    except Exception as e:
        _handle_err(e)


@app.post("/api/director/auto-tag/stop")
def api_director_auto_tag_stop():
    from llm_director import tagging_manager
    return tagging_manager.stop()


@app.get("/api/director/auto-tag/state")
def api_director_auto_tag_state():
    from llm_director import tagging_manager
    return tagging_manager.get_state()


@app.post("/api/director/auto-tag")
async def api_director_auto_tag(body: DirectorAutoTagRequest):
    try:
        from llm_director import attribute_chapter_with_llm
        from progress_manager import load_characters, save_chapter_script, save_characters
        from script_director import build_casting_passport

        ch = studio_service.get_chapter_text_detail(body.book_title, body.chapter_idx)
        bible = load_characters(body.book_title)
        validated, updated_bible, warnings = await asyncio.to_thread(
            attribute_chapter_with_llm,
            ch["title"],
            ch["text"],
            known_characters=bible,
            model=body.model,
            pov_speaker=body.pov_speaker,
        )
        save_characters(body.book_title, updated_bible)
        save_chapter_script(body.book_title, ch["title"], validated)

        passport = build_casting_passport(validated)
        cast_res = _run_auto_cast_for_book(body.book_title, passport)
        dlg_count = sum(1 for e in validated["script"] if e.get("role") not in ("narration", "title"))
        return {
            "chapter_title": ch["title"],
            "segments": len(validated["script"]),
            "dialogues": dlg_count,
            "llm_called": dlg_count > 0,
            "warnings": warnings,
            "model": body.model,
            "passport": passport,
            **cast_res,
        }
    except Exception as e:
        _handle_err(e)


class DirectorImportRequest(BaseModel):
    book_title: str
    chapter_title: str
    raw_llm_output: str
    merge_same_speaker: bool = True
    chapter_idx: Optional[int] = None


class CastingUpdateRequest(BaseModel):
    voice_map: dict
    excluded_voices: list[str] | None = None


class AutoCastRequest(BaseModel):
    book_lang: str = "en"
    excluded_voices: list[str] | None = None


class VoiceMetaUpdateRequest(BaseModel):
    meta: dict


class VoiceDeriveRequest(BaseModel):
    src_preset: str
    out_name: str
    preset_style: str = "child_girl"
    semitones: Optional[float] = None


@app.post("/api/voices/derive")
async def api_derive_voice(body: VoiceDeriveRequest):
    try:
        from voice_library_tools import create_age_variant_preset
        return await asyncio.to_thread(
            create_age_variant_preset,
            body.src_preset,
            body.out_name,
            preset_style=body.preset_style,
            semitones=body.semitones,
        )
    except Exception as e:
        _handle_err(e)


@app.post("/api/voices/profile-all")
async def api_profile_all_voices(overwrite: bool = False):
    try:
        from voice_library_tools import profile_all_presets
        return await asyncio.to_thread(profile_all_presets, overwrite_f0=overwrite)
    except Exception as e:
        _handle_err(e)


@app.get("/api/voices/meta")
def api_get_voices_meta():
    from progress_manager import get_presets, load_presets_meta
    return {"presets": get_presets(), "meta": load_presets_meta()}


@app.put("/api/voices/meta")
def api_put_voices_meta(body: VoiceMetaUpdateRequest):
    from progress_manager import load_presets_meta, save_presets_meta
    cur = load_presets_meta()
    for name, info in (body.meta or {}).items():
        if isinstance(info, dict):
            cur[str(name).replace("\\", "/")] = {
                **(cur.get(name) or {}),
                **info,
                "source": "manual",
            }
    save_presets_meta(cur)
    return {"ok": True, "meta": cur}


@app.post("/api/director/prompt")
def api_director_prompt(body: DirectorPromptRequest):
    try:
        from progress_manager import load_characters

        known = load_characters(body.book_title)
        if (body.mode or "tag_only").lower() == "tag_only":
            from llm_director import build_external_tag_only_prompt
            prompt = build_external_tag_only_prompt(body.chapter_title, body.chapter_text, known)
        else:
            from script_director import build_director_prompt
            prompt = build_director_prompt(
                body.chapter_text,
                known_characters=known,
                chapter_title=body.chapter_title,
            )
        return {"prompt": prompt, "mode": body.mode, "known_characters": known}
    except Exception as e:
        _handle_err(e)


@app.post("/api/director/import")
def api_director_import(body: DirectorImportRequest):
    try:
        from progress_manager import load_characters, save_chapter_script, save_characters
        from script_director import (
            _extract_json_block,
            build_casting_passport,
            merge_adjacent_same_speaker,
            parse_and_validate_script,
        )

        raw_json = _extract_json_block(body.raw_llm_output)
        probe = json.loads(raw_json)
        bible = load_characters(body.book_title)

        # Auto-detect compact Tag-Only JSON (`attributions` without full `script`)
        if isinstance(probe, dict) and "script" not in probe and ("attributions" in probe or any(str(k).startswith("D") for k in probe)):
            from llm_director import (
                _parse_llm_attributions,
                assemble_script_from_attributions,
                segment_chapter_lossless,
                validate_and_repair_attributions,
            )
            ch_text = ""
            if body.chapter_idx is not None:
                ch_det = studio_service.get_chapter_text_detail(body.book_title, body.chapter_idx)
                ch_text = ch_det["text"]
            else:
                _, _, all_ch = studio_service._get_chapters_with_edits(body.book_title)
                hit = next((c for c in all_ch if c["title"] == body.chapter_title), None)
                if not hit:
                    raise ValueError(f"Could not find chapter '{body.chapter_title}' for compact Tag-Only import.")
                ch_text = hit["text"]

            attrs, new_chars = _parse_llm_attributions(probe)
            for k, v in new_chars.items():
                if k not in bible:
                    bible[k] = v
            items, dialogue_refs = segment_chapter_lossless(body.chapter_title, ch_text)
            repaired, _ = validate_and_repair_attributions(dialogue_refs, attrs, bible)
            parsed = assemble_script_from_attributions(items, repaired, bible)
            matched = sum(1 for r in dialogue_refs if r["id"] in attrs)
            parsed["coverage_pct"] = round((matched / max(1, len(dialogue_refs))) * 100.0, 1)
            parsed["tagged_by"] = "external_llm"
        else:
            parsed = parse_and_validate_script(body.raw_llm_output)
            if body.merge_same_speaker:
                parsed["script"] = merge_adjacent_same_speaker(parsed["script"])
            parsed["tagged_by"] = "external_llm"
            for name, info in parsed["characters"].items():
                if name not in bible:
                    bible[name] = info

        save_characters(body.book_title, bible)
        save_chapter_script(body.book_title, body.chapter_title, parsed)

        passport = build_casting_passport(parsed)
        cast_res = _run_auto_cast_for_book(body.book_title, passport)
        return {
            "segments": len(parsed["script"]),
            "coverage_pct": parsed.get("coverage_pct"),
            "tagged_by": parsed.get("tagged_by"),
            "passport": passport,
            **cast_res,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        _handle_err(e)


@app.get("/api/casting/{book_title}")
def api_get_casting(book_title: str):
    from progress_manager import get_presets, load_characters, load_voice_map

    return {
        "book_title": book_title,
        "characters": load_characters(book_title),
        "voice_map": load_voice_map(book_title),
        "available_voices": get_presets(),
    }


@app.put("/api/casting/{book_title}")
def api_save_casting(book_title: str, body: CastingUpdateRequest):
    from progress_manager import save_voice_map

    save_voice_map(book_title, body.voice_map, excluded_voices=body.excluded_voices)
    return {"ok": True, "voice_map": body.voice_map, "excluded_voices": body.excluded_voices}


@app.post("/api/casting/{book_title}/auto")
def api_auto_cast(book_title: str, body: AutoCastRequest):
    from progress_manager import get_project_dir, load_characters

    pdir = get_project_dir(book_title)
    pp_path = os.path.join(pdir, "book_casting_passport.json")
    passport = []
    if os.path.exists(pp_path):
        try:
            with open(pp_path, "r", encoding="utf-8") as f:
                passport = json.load(f).get("passport", [])
        except Exception:
            passport = []
    if not passport:
        chars = load_characters(book_title)
        passport = [{"speaker": k, "gender": v.get("gender", "unknown"), "share_pct": 0.0} for k, v in chars.items()]

    cast_res = _run_auto_cast_for_book(
        book_title,
        passport,
        excluded_voices=body.excluded_voices,
        book_lang=body.book_lang,
    )
    return {"ok": True, "voice_map": cast_res["voice_map"], "excluded_voices": cast_res["excluded_voices"]}


@app.get("/api/casting/{book_title}/passport")
def api_get_book_passport(book_title: str):
    from progress_manager import (
        get_presets,
        get_project_dir,
        load_characters,
        load_excluded_voices,
        load_presets_meta,
        load_voice_map,
    )

    pdir = get_project_dir(book_title)
    passport_path = os.path.join(pdir, "book_casting_passport.json")
    passport_data = None
    if os.path.exists(passport_path):
        try:
            with open(passport_path, "r", encoding="utf-8") as f:
                passport_data = json.load(f)
        except Exception:
            passport_data = None
    return {
        "book_title": book_title,
        "has_book_passport": passport_data is not None,
        "summary": {
            "total_chapters": passport_data.get("total_chapters", 0) if passport_data else 0,
            "total_segments": passport_data.get("total_segments", 0) if passport_data else 0,
        },
        "passport": passport_data.get("passport", []) if passport_data else [],
        "characters": load_characters(book_title),
        "voice_map": load_voice_map(book_title),
        "excluded_voices": load_excluded_voices(book_title),
        "available_voices": get_presets(),
        "presets_meta": load_presets_meta(),
    }


@app.get("/api/projects/{book_title}/chapters/{idx}/qa")
def api_get_chapter_qa(book_title: str, idx: int):
    try:
        from progress_manager import load_qa_report
        ch = studio_service.get_chapter_text_detail(book_title, idx)
        title = ch["title"]
        report = load_qa_report(book_title, title)
        return {"chapter_title": title, "chapter_idx": idx, "has_report": report is not None, "report": report}
    except Exception as e:
        _handle_err(e)
