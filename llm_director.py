"""Tag-Only Local LLM Attribution Director (100% lossless text preservation).

Architecture:
1. segment_chapter_lossless() splits raw chapter text into narration & dialogue
   segments without altering or dropping a single character of spoken text,
   assigning each dialogue/telepathy span a unique integer ID (D001..DN).
2. attribute_chapter_with_llm() sends scene windows of annotated text to a local
   Ollama model (or any OpenAI-compatible endpoint) and asks ONLY for compact JSON:
       {"new_characters": {...}, "attributions": [{"id": 1, "speaker": "...", "emotion": "..."}]}
3. validate_and_repair_attributions() enforces deterministic guardrails
   (e.g. vocative check: "Kiri, I have to pack" cannot be spoken by kirielle,
   missing-ID fallback, canonical speaker normalization).
"""

import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple

from script_director import (
    EMOTION_PRESETS,
    merge_adjacent_same_speaker,
    parse_and_validate_script,
)

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "qwen2.5:14b"
DEFAULT_FALLBACK_MODELS = [
    "qwen2.5:14b",
    "gemma4:26b",
    "gemma4:e4b",
]

TOKEN_PAT = re.compile(r"(\[[^\]]+\]|“[^”]+”|\"[^\"]+\")")
SELF_INTRO_PAT = re.compile(r"\b(?:i am|i'm|i’m|my name is|this is)\b", re.IGNORECASE)


def _split_long(text: str, max_len: int = 300) -> List[str]:
    text = re.sub(r"\s+", " ", (text or "")).strip()
    if not text:
        return []
    if len(text) <= max_len:
        return [text]
    sents = re.split(r"(?<=[.!?])\s+", text)
    out: List[str] = []
    cur = ""
    for s in sents:
        s = s.strip()
        if not s:
            continue
        if not cur:
            cur = s
        elif len(cur) + 1 + len(s) <= max_len:
            cur += " " + s
        else:
            out.append(cur)
            cur = s
    if cur:
        out.append(cur)
    return out


def list_local_ollama_models(base_url: str = DEFAULT_OLLAMA_URL) -> List[str]:
    """Return installed Ollama model tags from running server or local manifests dir."""
    models: List[str] = []
    # 1. Try live Ollama HTTP API first
    try:
        req = urllib.request.Request(f"{base_url.rstrip('/')}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            for m in data.get("models") or []:
                name = str(m.get("name") or "").strip()
                if name and name not in models:
                    models.append(name)
    except Exception:
        pass

    # 2. Fallback: scan local ~/.ollama/models/manifests directory (fast, works even when Ollama is stopped)
    if not models:
        manifests_root = os.path.join(os.path.expanduser("~"), ".ollama", "models", "manifests")
        if os.path.isdir(manifests_root):
            for dirpath, _, filenames in os.walk(manifests_root):
                for fn in filenames:
                    rel = os.path.relpath(os.path.join(dirpath, fn), manifests_root)
                    parts = rel.replace("\\", "/").split("/")
                    # registry.ollama.ai/<namespace>/<model>/<tag>
                    if len(parts) >= 4:
                        ns, model_name, tag = parts[-3], parts[-2], parts[-1]
                        if model_name == "llamacpp":
                            continue
                        full = f"{model_name}:{tag}" if ns == "library" else f"{ns}/{model_name}:{tag}"
                        if full not in models:
                            models.append(full)

    # Prefer recommended models at the top
    preferred = [m for m in DEFAULT_FALLBACK_MODELS if m in models]
    rest = sorted(m for m in models if m not in preferred)
    result = preferred + rest
    return result if result else list(DEFAULT_FALLBACK_MODELS)


def _normalize_epub_quotes(text: str) -> str:
    """Fix common EPUB typo where a closing curly quote is encoded as an opening `“`."""
    if not text or "“" not in text:
        return text
    # e.g. `“Astro-“ began Zorian` or `“...perfectly,“ Ilsa said.`
    return re.sub(r"(?<=[A-Za-z0-9.,!?\-\u2013\u2014…])“(?=\s|$)", "”", text)


def segment_chapter_lossless(title: str, raw_text: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split a chapter deterministically without losing any text.

    Returns (items, dialogue_refs):
      - items: ordered list of segment dicts. Dialogue/telepathy entries have `dialogue_id`.
      - dialogue_refs: compact list of dialogue spans with paragraph index & surrounding context.
    """
    paras = [p.strip() for p in re.split(r"\n\s*\n", raw_text or "") if p.strip()]
    items: List[Dict[str, Any]] = [{
        "speaker": "narrator",
        "role": "title",
        "emotion": "calm",
        "pause_ms": 1100,
        "text": title,
        "para_idx": -1,
    }]
    dialogue_refs: List[Dict[str, Any]] = []
    title_low = (title or "").lower().strip()
    title_stripped = re.sub(r"^\d+\.\s*", "", title_low).strip()
    next_id = 1

    for p_idx, p in enumerate(paras):
        low_p = p.lower().strip()
        if p_idx < 4 and (low_p == title_low or low_p == title_stripped or re.fullmatch(r"chapter\s+\d+", low_p)):
            continue
        if re.fullmatch(r"[-*_~\s]{3,}", p):
            items[-1]["pause_ms"] = 2000
            items[-1]["scene_break_after"] = True
            continue

        parts = TOKEN_PAT.split(_normalize_epub_quotes(p))
        for k, part in enumerate(parts):
            pt = part.strip()
            if not pt:
                continue
            is_tele = pt.startswith("[") and pt.endswith("]")
            is_quote = (pt.startswith("“") and pt.endswith("”")) or (pt.startswith('"') and pt.endswith('"'))
            if is_tele or is_quote:
                inner = pt[1:-1].strip()
                if not inner or not any(ch.isalnum() for ch in inner):
                    continue
                did = next_id
                next_id += 1
                role = "internal_thought" if is_tele else "dialogue"
                chunks = _split_long(inner, max_len=300)
                dialogue_refs.append({
                    "id": did,
                    "para_idx": p_idx,
                    "role": role,
                    "text": inner,
                    "para_text": p,
                })
                for j, seg_t in enumerate(chunks):
                    items.append({
                        "dialogue_id": did,
                        "speaker": "zorian",  # placeholder until attributed
                        "role": role,
                        "emotion": "neutral",
                        "pause_ms": 280 if (k < len(parts) - 1 or j < len(chunks) - 1) else 720,
                        "text": seg_t,
                        "para_idx": p_idx,
                    })
            else:
                chunks = _split_long(pt, max_len=320)
                preset = EMOTION_PRESETS["calm"]
                for j, seg_t in enumerate(chunks):
                    if not any(ch.isalnum() for ch in seg_t):
                        continue
                    is_end = (k == len(parts) - 1) and (j == len(chunks) - 1)
                    items.append({
                        "speaker": "narrator",
                        "role": "narration",
                        "emotion": "calm",
                        "pause_ms": 760 if is_end else 340,
                        "text": seg_t,
                        "exag": preset["exag"],
                        "cfg": preset["cfg"],
                        "temp": preset["temp"],
                        "gain_db": preset["gain_db"],
                        "para_idx": p_idx,
                    })
    return items, dialogue_refs


def _extract_leading_vocative(text: str, known_aliases: Dict[str, str]) -> Optional[str]:
    """Return canonical speaker name if the line opens by addressing that person directly.

    Example: "Kiri, I have to pack." -> "kirielle"
             "Damn it, Kiri! ..." -> None (handled gently)
             "Mother, I'm 15" -> "mother"
    """
    t = (text or "").strip()
    if not t or SELF_INTRO_PAT.search(t[:40]):
        return None
    # Match opening name followed by comma/exclamation/question
    m = re.match(r"^(?:oh|well|hey|hi|hello|look|ugh|please|sorry|no|yes|fine|alright|damn\s+it|forgive\s+my\s+manners)[,!]?\s+([A-Za-z][A-Za-z\s.'-]{1,22})[,!?]", t, re.IGNORECASE)
    candidate = m.group(1).strip().lower() if m else None
    if not candidate:
        m2 = re.match(r"^([A-Za-z][A-Za-z\s.'-]{1,22})[,!]", t)
        if m2:
            candidate = m2.group(1).strip().lower()
    if not candidate:
        return None
    candidate = re.sub(r"^(?:miss|ms\.?|mr\.?|professor|dr\.?)\s+", "", candidate).strip()
    if candidate in known_aliases:
        return known_aliases[candidate]
    for alias, canon in known_aliases.items():
        if re.fullmatch(re.escape(alias), candidate):
            return canon
    return None


def build_alias_map(characters: Dict[str, Any], extra_aliases: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for spk, info in (characters or {}).items():
        if spk == "narrator":
            continue
        low = spk.lower().strip()
        out[low] = spk
        out[low.replace("_", " ")] = spk
        if isinstance(info, dict):
            for al in info.get("aliases") or []:
                al_low = str(al).lower().strip()
                if al_low:
                    out[al_low] = spk
    if extra_aliases:
        for k, v in extra_aliases.items():
            out[k.lower().strip()] = v.lower().strip()
    return out


def _find_other_speaker_nearby(
    idx: int,
    exclude_spk: str,
    dialogue_refs: List[Dict[str, Any]],
    raw_attributions: Dict[int, Dict[str, str]],
    aliases: Dict[str, str],
    last_speaker: str,
    pov_speaker: str,
) -> Optional[str]:
    """Find the most likely OTHER speaker near dialogue index `idx` (never returns exclude_spk)."""
    # 1. Check mentions in same paragraph (excluding the vocative target)
    para_low = str(dialogue_refs[idx].get("para_text") or "").lower()
    for alias, canon in sorted(aliases.items(), key=lambda kv: -len(kv[0])):
        if canon == exclude_spk:
            continue
        if re.search(rf"\b{re.escape(alias)}\b", para_low):
            return canon
    # 2. Check immediate neighboring attributed lines
    for offset in (1, -1, 2, -2, 3, -3):
        j = idx + offset
        if 0 <= j < len(dialogue_refs):
            cand = str((raw_attributions.get(dialogue_refs[j]["id"]) or {}).get("speaker") or "").strip().lower()
            cand = aliases.get(cand, cand)
            if cand and cand != "narrator" and cand != exclude_spk:
                return cand
    # 3. Fallback to last_speaker or pov_speaker only if different
    if last_speaker and last_speaker != exclude_spk:
        return last_speaker
    if pov_speaker and pov_speaker != exclude_spk:
        return pov_speaker
    return None


def validate_and_repair_attributions(
    dialogue_refs: List[Dict[str, Any]],
    raw_attributions: Dict[int, Dict[str, str]],
    characters: Dict[str, Any],
    pov_speaker: str = "zorian",
    extra_aliases: Optional[Dict[str, str]] = None,
) -> Tuple[Dict[int, Dict[str, str]], List[str]]:
    """Repair obvious attribution errors deterministically (vocatives, missing IDs, invalid speakers)."""
    aliases = build_alias_map(characters, extra_aliases=extra_aliases)
    repaired: Dict[int, Dict[str, str]] = {}
    warnings: List[str] = []
    last_speaker = pov_speaker

    for idx, ref in enumerate(dialogue_refs):
        did = ref["id"]
        info = dict(raw_attributions.get(did) or {})
        spk = str(info.get("speaker") or "").strip().lower().replace(" ", "_")
        emo = str(info.get("emotion") or "neutral").strip().lower()
        if emo not in EMOTION_PRESETS:
            emo = "neutral"

        if not spk or spk == "narrator":
            spk = last_speaker or pov_speaker
            warnings.append(f"D{did:03d}: missing/narrator speaker defaulted to '{spk}'")

        # Canonicalize alias if LLM returned e.g. "kiri" or "ben" instead of canonical key
        if spk in aliases:
            spk = aliases[spk]

        # Vocative guardrail: "Kiri, I have to pack" cannot be spoken by kirielle,
        # and "Zorian! Over here!" cannot be spoken by zorian.
        voc = _extract_leading_vocative(ref["text"], aliases)
        if voc and spk == voc:
            replacement = _find_other_speaker_nearby(
                idx, voc, dialogue_refs, raw_attributions, aliases, last_speaker, pov_speaker
            )
            if replacement and replacement != spk:
                warnings.append(f"D{did:03d}: vocative guardrail repaired '{spk}' -> '{replacement}' on '{ref['text'][:45]}'")
                spk = replacement

        repaired[did] = {"speaker": spk, "emotion": emo}
        last_speaker = spk

    return repaired, warnings


def _build_window_blocks(items: List[Dict[str, Any]], max_dialogues: int = 28) -> List[List[Dict[str, Any]]]:
    """Group paragraph items into scene-aware windows containing <= max_dialogues spans."""
    # Reconstruct paragraphs in order
    paras: List[Dict[str, Any]] = []
    cur_pidx = None
    for it in items:
        if it.get("role") == "title":
            continue
        pidx = it.get("para_idx", 0)
        if cur_pidx != pidx:
            cur_pidx = pidx
            paras.append({"para_idx": pidx, "items": [], "dids": set(), "scene_break_after": False})
        paras[-1]["items"].append(it)
        if "dialogue_id" in it:
            paras[-1]["dids"].add(it["dialogue_id"])
        if it.get("scene_break_after"):
            paras[-1]["scene_break_after"] = True

    windows: List[List[Dict[str, Any]]] = []
    cur_win: List[Dict[str, Any]] = []
    cur_dids = 0
    for p in paras:
        if cur_win and (cur_dids + len(p["dids"]) > max_dialogues and cur_dids > 0):
            windows.append(cur_win)
            cur_win = []
            cur_dids = 0
        cur_win.append(p)
        cur_dids += len(p["dids"])
        if p["scene_break_after"] and cur_dids > 0:
            windows.append(cur_win)
            cur_win = []
            cur_dids = 0
    if cur_win:
        windows.append(cur_win)
    return windows


def _format_window_text(window_paras: List[Dict[str, Any]]) -> Tuple[str, List[int]]:
    """Render paragraphs with explicit [D001] tags around each dialogue span."""
    lines: List[str] = []
    target_dids: List[int] = []
    seen_did = set()
    for p in window_paras:
        parts = []
        for it in p["items"]:
            if "dialogue_id" in it:
                did = it["dialogue_id"]
                if did not in seen_did:
                    seen_did.add(did)
                    target_dids.append(did)
                    parts.append(f'[D{did:03d}] "{it["text"]}"')
                else:
                    parts.append(it["text"])
            else:
                parts.append(it["text"])
        lines.append(" ".join(parts))
        if p["scene_break_after"]:
            lines.append("---")
    return "\n\n".join(lines), target_dids


OLLAMA_ATTRIBUTION_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "new_characters": {
            "type": "object",
            "additionalProperties": {
                "type": "object",
                "properties": {
                    "gender": {"type": "string", "enum": ["male", "female", "unknown"]},
                    "note": {"type": "string"},
                },
                "required": ["gender"],
            },
        },
        "attributions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "speaker": {"type": "string"},
                    "emotion": {"type": "string"},
                },
                "required": ["id", "speaker", "emotion"],
            },
        },
    },
    "required": ["attributions"],
}


def _extract_int_id(val: Any) -> Optional[int]:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val
    m = re.search(r"\d+", str(val))
    return int(m.group(0)) if m else None


def _parse_llm_attributions(resp: Any) -> Tuple[Dict[int, Dict[str, str]], Dict[str, Dict[str, str]]]:
    """Flexibly extract attributions & new_characters from strict or drifted LLM JSON."""
    attrs: Dict[int, Dict[str, str]] = {}
    new_chars: Dict[str, Dict[str, str]] = {}
    if not isinstance(resp, dict):
        return attrs, new_chars

    raw_nc = resp.get("new_characters")
    if isinstance(raw_nc, dict):
        for nc_name, nc_info in raw_nc.items():
            key = str(nc_name).strip().lower().replace(" ", "_")
            if not key or key == "narrator":
                continue
            if isinstance(nc_info, dict):
                new_chars[key] = {
                    "gender": str(nc_info.get("gender") or "unknown").lower(),
                    "note": str(nc_info.get("note") or "minor character"),
                }
            elif isinstance(nc_info, str) and nc_info.strip():
                note_low = nc_info.lower()
                g = "female" if any(w in note_low for w in ("woman", "girl", "mother", "sister", "noblewoman", "lady", "her ", "she ")) else (
                    "male" if any(w in note_low for w in ("man", "boy", "brother", "father", "lord", "his ", "he ")) else "unknown"
                )
                new_chars[key] = {"gender": g, "note": nc_info.strip()}

    def _add(did_raw: Any, info_raw: Any):
        did = _extract_int_id(did_raw)
        if did is None:
            return
        if isinstance(info_raw, dict):
            spk = str(info_raw.get("speaker") or info_raw.get("s") or "").strip().lower()
            emo = str(info_raw.get("emotion") or info_raw.get("e") or "neutral").strip().lower()
        elif isinstance(info_raw, (list, tuple)) and info_raw:
            spk = str(info_raw[0] or "").strip().lower()
            emo = str(info_raw[1] if len(info_raw) > 1 and info_raw[1] else "neutral").strip().lower()
        elif isinstance(info_raw, str):
            parts = [x.strip().lower() for x in info_raw.split(":", 1)]
            spk = parts[0] if parts else ""
            emo = parts[1] if len(parts) > 1 and parts[1] else "neutral"
        else:
            return
        if spk:
            attrs[did] = {"speaker": spk, "emotion": emo or "neutral"}

    raw_attrs = resp.get("attributions")
    if raw_attrs is None and isinstance(resp.get("a"), (dict, list)):
        raw_attrs = resp.get("a")
    if isinstance(raw_attrs, list):
        for row in raw_attrs:
            if isinstance(row, dict):
                _add(row.get("id"), row)
    elif isinstance(raw_attrs, dict):
        for k, v in raw_attrs.items():
            _add(k, v)

    # Also catch drifted top-level keys like {"D001": {"speaker": ..., "emotion": ...}}
    if not attrs:
        for k, v in resp.items():
            if re.fullmatch(r"D?\d{1,5}", str(k).strip(), re.IGNORECASE):
                _add(k, v)

    return attrs, new_chars


def _call_ollama_json(
    prompt: str,
    model: str = DEFAULT_OLLAMA_MODEL,
    base_url: str = DEFAULT_OLLAMA_URL,
    timeout: int = 180,
) -> Dict[str, Any]:
    url = f"{base_url.rstrip('/')}/api/chat"
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are an expert audiobook script director. "
                    "You ONLY output valid JSON matching the requested schema, mapping each dialogue ID [Dxxx] "
                    "to its true speaker and emotion.\n"
                    "CRITICAL VOCATIVE RULE:\n"
                    "- 'Zorian! Over here!' is spoken TO Zorian by the OTHER person (NOT by zorian).\n"
                    "- 'Hello Ben,' is spoken TO Ben (NOT by benisek).\n"
                    "- 'Kiri, I have to pack.' is spoken TO Kirielle (NOT by kirielle).\n"
                    "Track rapid back-and-forth alternation, scene breaks (---), and minor background speakers carefully."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "format": OLLAMA_ATTRIBUTION_SCHEMA,
        "stream": False,
        "think": False,
        "options": {"temperature": 0.0, "num_ctx": 4096},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            outer = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        # Older Ollama builds/models may reject `think` or schema object — retry with plain `json`
        if e.code in (400, 422):
            payload.pop("think", None)
            payload["format"] = "json"
            req2 = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req2, timeout=timeout) as resp2:
                outer = json.loads(resp2.read().decode("utf-8"))
        else:
            raise RuntimeError(f"Ollama HTTP {e.code} error for model '{model}': {e}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(
            f"Could not connect to local Ollama server at {base_url}. "
            f"Make sure Ollama is running (`ollama serve`) and model '{model}' is installed. ({e})"
        ) from e

    content = (outer.get("message") or {}).get("content") or "{}"
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip(), flags=re.IGNORECASE)
    return json.loads(cleaned)


def assemble_script_from_attributions(
    items: List[Dict[str, Any]],
    attributions: Dict[int, Dict[str, str]],
    characters: Dict[str, Any],
) -> Dict[str, Any]:
    """Combine lossless items + dialogue attributions into a validated Script JSON."""
    script_out: List[Dict[str, Any]] = []
    for it in items:
        clean = {k: v for k, v in it.items() if k not in ("dialogue_id", "para_idx", "scene_break_after")}
        if "dialogue_id" in it:
            did = it["dialogue_id"]
            info = attributions.get(did) or {"speaker": "zorian", "emotion": "neutral"}
            spk = info["speaker"]
            emo = info.get("emotion", "neutral")
            if emo not in EMOTION_PRESETS:
                emo = "neutral"
            preset = EMOTION_PRESETS[emo]
            clean["speaker"] = spk
            clean["emotion"] = emo
            clean["exag"] = preset["exag"]
            clean["cfg"] = preset["cfg"]
            clean["temp"] = preset["temp"]
            clean["gain_db"] = preset["gain_db"]
            if spk not in characters and spk != "narrator":
                characters[spk] = {"gender": "unknown", "note": "minor character"}
        script_out.append(clean)

    validated = parse_and_validate_script(
        json.dumps({"characters": characters, "script": script_out}, ensure_ascii=False)
    )
    validated["script"] = merge_adjacent_same_speaker(validated["script"], max_chars=320)
    return validated


class _TaggingCancelled(Exception):
    pass


SPEED_STATS_PATH = os.path.join("scratch", "llm_speed_stats.json")


def _default_sec_per_window(model: str) -> float:
    m = (model or "").lower()
    if any(k in m for k in ("e4b", "3b", "4b", "7b", "8b")):
        return 2.0
    if "14b" in m:
        return 4.0
    if any(k in m for k in ("26b", "27b")):
        return 7.5
    if any(k in m for k in ("32b", "35b", "70b")):
        return 10.0
    return 5.0


def load_model_speeds(stats_path: str = SPEED_STATS_PATH) -> Dict[str, float]:
    if not os.path.isfile(stats_path):
        return {}
    try:
        with open(stats_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {str(k): float(v) for k, v in data.items() if float(v) > 0}
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return {}


def record_model_speed(model: str, windows: int, elapsed_sec: float, stats_path: str = SPEED_STATS_PATH) -> float:
    """Update EMA sec/window for a local LLM model and persist to disk."""
    if windows <= 0 or elapsed_sec <= 0.1 or not model:
        return _default_sec_per_window(model)
    sample = max(0.2, min(120.0, float(elapsed_sec) / float(windows)))
    speeds = load_model_speeds(stats_path)
    prev = speeds.get(model)
    new_val = round(sample if prev is None else (0.7 * prev + 0.3 * sample), 2)
    speeds[model] = new_val
    try:
        os.makedirs(os.path.dirname(stats_path) or ".", exist_ok=True)
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(speeds, f, indent=2)
    except OSError:
        pass
    return new_val


def _fmt_duration_short(seconds: float) -> str:
    secs = max(0, int(round(seconds)))
    if secs < 60:
        return f"~{secs}s"
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"~{h}h {m:02d}m"
    return f"~{m}m {s:02d}s" if m < 10 else f"~{m}m"


def _fmt_hms(seconds: float) -> str:
    secs = max(0, int(seconds))
    m, s = divmod(secs, 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


def estimate_tagging_work(
    chapters: List[Dict[str, Any]],
    model: str = DEFAULT_OLLAMA_MODEL,
    stats_path: str = SPEED_STATS_PATH,
) -> Dict[str, Any]:
    """Count exact dialogues & LLM windows for chapters and estimate wall-clock duration."""
    total_dialogues = 0
    total_windows = 0
    per_chapter = []
    for ch in chapters or []:
        items, refs = segment_chapter_lossless(ch.get("title", ""), ch.get("text", ""))
        wins = len(_build_window_blocks(items, max_dialogues=28)) if refs else 0
        total_dialogues += len(refs)
        total_windows += wins
        per_chapter.append({"dialogues": len(refs), "windows": wins})

    speeds = load_model_speeds(stats_path)
    calibrated = model in speeds
    sec_per_win = speeds.get(model, _default_sec_per_window(model))
    est_seconds = round(total_windows * sec_per_win, 1)
    return {
        "chapters": len(chapters or []),
        "dialogues": total_dialogues,
        "windows": total_windows,
        "sec_per_window": round(sec_per_win, 2),
        "calibrated": calibrated,
        "est_seconds": est_seconds,
        "est_label": "0s (no dialogue)" if total_windows == 0 else _fmt_duration_short(est_seconds),
        "per_chapter": per_chapter,
    }


def _format_character_bible(characters: Dict[str, Any]) -> str:
    lines = []
    for k, v in (characters or {}).items():
        if k == "narrator":
            continue
        aliases = v.get("aliases") or []
        al_str = f" [aliases: {', '.join(aliases)}]" if aliases else ""
        lines.append(f"- {k} ({v.get('gender', 'unknown')}){al_str}: {v.get('note', '')}")
    return "\n".join(lines)


def split_chapters_into_batches(
    chapters: List[Dict[str, Any]],
    target_dialogues: int = 800,
    skip_indices: Optional[set] = None,
) -> List[Dict[str, Any]]:
    """Group non-empty chapters into batches up to target_dialogues without splitting a chapter."""
    skip = skip_indices or set()
    batches: List[Dict[str, Any]] = []
    cur_items: List[Dict[str, Any]] = []
    cur_dlgs = 0
    cur_chars = 0

    for ch in chapters or []:
        c_idx = int(ch.get("index", 0))
        if c_idx in skip:
            continue
        items, refs = segment_chapter_lossless(ch.get("title", ""), ch.get("text", ""))
        dlg_cnt = len(refs)
        if dlg_cnt == 0:
            continue
        ch_chars = sum(len(it.get("text", "")) for it in items)
        entry = {"chapter_idx": c_idx, "title": ch.get("title", ""), "dialogues": dlg_cnt, "chars": ch_chars}

        if target_dialogues > 0 and cur_items and (cur_dlgs + dlg_cnt > target_dialogues):
            batches.append({
                "chapters": cur_items,
                "chapter_indices": [x["chapter_idx"] for x in cur_items],
                "dialogues": cur_dlgs,
                "est_in_tokens": int(cur_chars / 3.8) + 350,
                "est_out_tokens": int(cur_dlgs * 8.5) + 80,
            })
            cur_items, cur_dlgs, cur_chars = [], 0, 0
        cur_items.append(entry)
        cur_dlgs += dlg_cnt
        cur_chars += ch_chars

    if cur_items:
        batches.append({
            "chapters": cur_items,
            "chapter_indices": [x["chapter_idx"] for x in cur_items],
            "dialogues": cur_dlgs,
            "est_in_tokens": int(cur_chars / 3.8) + 350,
            "est_out_tokens": int(cur_dlgs * 8.5) + 80,
        })
    return batches


def build_external_batch_prompt(
    chapters: List[Dict[str, Any]],
    known_characters: Dict[str, Any],
    follow_up: bool = False,
) -> str:
    """Build an ultra-compact multi-chapter Tag-Only prompt for external LLMs (Gemini/Claude/ChatGPT)."""
    blocks = []
    total_dlgs = 0
    for ch in chapters or []:
        c_idx = int(ch.get("index", 0))
        title = ch.get("title", f"Chapter {c_idx + 1}")
        items, refs = segment_chapter_lossless(title, ch.get("text", ""))
        if not refs:
            continue
        total_dlgs += len(refs)
        wins = _build_window_blocks(items, max_dialogues=9999)
        annotated = "\n\n".join(_format_window_text(w)[0] for w in wins)
        blocks.append(f"=== CHAPTER {c_idx}: {title} ({len(refs)} dialogue IDs) ===\n{annotated}")

    body = "\n\n".join(blocks)
    if follow_up:
        return (
            "Same instructions and ultra-compact JSON format as before "
            '(`{"new_characters":{...},"chapters":[{"c":<chapter_idx>,"a":{"1":["speaker","emotion"],...}}]}`).\n'
            f"Tag ALL {total_dlgs} dialogue IDs across these chapter(s):\n\n{body}"
        )

    valid_emos = ", ".join(EMOTION_PRESETS.keys())
    char_block = _format_character_bible(known_characters)
    return (
        "You are an expert audiobook script director.\n"
        "Do NOT rewrite the prose! Return ONLY compact JSON mapping every dialogue ID [Dxxx] in each chapter to `[speaker, emotion]`.\n\n"
        "CRITICAL VOCATIVE RULES:\n"
        "- 'Zorian! Over here!' is spoken TO Zorian by the OTHER person (NOT by zorian).\n"
        "- 'Hello Ben,' is spoken TO Ben (NOT by benisek).\n"
        "- 'Kiri, I have to pack.' is spoken TO Kirielle (NOT by kirielle).\n\n"
        f"Known characters (reuse exact snake_case IDs):\n{char_block}\n\n"
        "If a new minor speaking character appears, add them to `new_characters` with gender & short note.\n"
        f"Valid emotions: {valid_emos}\n\n"
        f"Return STRICT JSON matching this ultra-compact schema ({total_dlgs} total dialogues):\n"
        '{\n'
        '  "new_characters": {"id": {"gender": "male|female|unknown", "note": "..."}},\n'
        '  "chapters": [\n'
        '    {"c": 2, "a": {"1": ["benisek", "playful"], "2": ["zorian", "neutral"]}}\n'
        '  ]\n'
        '}\n\n'
        f"{body}"
    )


def _salvage_truncated_chapters(raw_json: str) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, str]], bool]:
    """Extract complete {"c": N, "a": {...}} chapter objects even if the outer JSON is truncated."""
    salvaged_chapters: List[Dict[str, Any]] = []
    new_chars: Dict[str, Dict[str, str]] = {}

    # Try to parse new_characters block if present and closed
    nc_m = re.search(r'"new_characters"\s*:\s*(\{[\s\S]*?\})\s*,\s*"chapters"', raw_json)
    if nc_m:
        try:
            nc_obj = json.loads(nc_m.group(1))
            if isinstance(nc_obj, dict):
                for k, v in nc_obj.items():
                    key = str(k).strip().lower().replace(" ", "_")
                    if key and key != "narrator" and isinstance(v, dict):
                        new_chars[key] = {
                            "gender": str(v.get("gender") or "unknown").lower(),
                            "note": str(v.get("note") or "minor character"),
                        }
        except json.JSONDecodeError:
            pass

    # Scan for each complete `{"c": ..., "a": {...}}` object using brace matching
    pos = 0
    while True:
        m = re.search(r'\{\s*"c"\s*:\s*\d+', raw_json[pos:])
        if not m:
            break
        start = pos + m.start()
        depth = 0
        in_str = False
        esc = False
        end = -1
        for i in range(start, len(raw_json)):
            ch = raw_json[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        end = i + 1
                        break
        if end == -1:
            return salvaged_chapters, new_chars, True
        try:
            obj = json.loads(raw_json[start:end])
            if isinstance(obj, dict) and "c" in obj:
                salvaged_chapters.append(obj)
        except json.JSONDecodeError:
            return salvaged_chapters, new_chars, True
        pos = end

    return salvaged_chapters, new_chars, False


def parse_external_batch_response(raw_text: str) -> Dict[str, Any]:
    """Parse one or more JSON blocks from an external LLM reply with partial salvage on truncation.

    Returns {
      "new_characters": {...},
      "chapters": [{"chapter_idx": int|None, "attributions": {int: {speaker, emotion}}}],
      "full_scripts": [dict],  # if legacy full {"script": [...]} blocks were pasted
      "truncated": bool,
    }
    """
    text = (raw_text or "").strip()
    fences = re.findall(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    chunks = [f.strip() for f in fences if f.strip()] if fences else [text]

    new_chars: Dict[str, Dict[str, str]] = {}
    chapters_out: List[Dict[str, Any]] = []
    full_scripts: List[Dict[str, Any]] = []
    truncated = False

    def _merge_nc(nc_map: Dict[str, Dict[str, str]]):
        for k, v in (nc_map or {}).items():
            if k not in new_chars:
                new_chars[k] = v

    for chunk in chunks:
        # Remove leading/trailing commentary if not fenced
        if not chunk.startswith("{") and "{" in chunk:
            chunk = chunk[chunk.find("{") :]
        try:
            obj = json.loads(chunk)
        except json.JSONDecodeError:
            salv_ch, salv_nc, is_trunc = _salvage_truncated_chapters(chunk)
            _merge_nc(salv_nc)
            if salv_ch:
                truncated = True
                for ch_obj in salv_ch:
                    attrs, nc2 = _parse_llm_attributions(ch_obj)
                    _merge_nc(nc2)
                    c_idx = _extract_int_id(ch_obj.get("c"))
                    chapters_out.append({"chapter_idx": c_idx, "attributions": attrs})
                continue
            if is_trunc:
                truncated = True
                continue
            raise ValueError("Could not parse valid JSON from pasted LLM response.")

        if not isinstance(obj, dict):
            continue
        if "script" in obj and isinstance(obj["script"], list):
            full_scripts.append(obj)
            continue

        # Multi-chapter batch format: {"new_characters": {...}, "chapters": [{"c": 2, "a": {...}}]}
        if isinstance(obj.get("chapters"), list):
            _, root_nc = _parse_llm_attributions(obj)
            _merge_nc(root_nc)
            for ch_obj in obj["chapters"]:
                if not isinstance(ch_obj, dict):
                    continue
                attrs, nc2 = _parse_llm_attributions(ch_obj)
                _merge_nc(nc2)
                c_idx = _extract_int_id(ch_obj.get("c", ch_obj.get("chapter_idx")))
                chapters_out.append({"chapter_idx": c_idx, "attributions": attrs})
            continue

        # Single-chapter compact format
        attrs, nc = _parse_llm_attributions(obj)
        _merge_nc(nc)
        c_idx = _extract_int_id(obj.get("c", obj.get("chapter_idx")))
        if attrs:
            chapters_out.append({"chapter_idx": c_idx, "attributions": attrs})

    return {
        "new_characters": new_chars,
        "chapters": chapters_out,
        "full_scripts": full_scripts,
        "truncated": truncated,
    }


def build_external_tag_only_prompt(title: str, raw_text: str, known_characters: Dict[str, Any]) -> str:
    """Build a compact lossless Tag-Only prompt for external LLMs (5x shorter output, never truncates)."""
    items, dialogue_refs = segment_chapter_lossless(title, raw_text)
    windows = _build_window_blocks(items, max_dialogues=9999)
    annotated = "\n\n".join(_format_window_text(w)[0] for w in windows)
    valid_emos = ", ".join(EMOTION_PRESETS.keys())
    char_block = _format_character_bible(known_characters)
    return (
        "You are an expert audiobook script director.\n"
        "Do NOT rewrite the chapter text! ONLY return compact JSON mapping every dialogue ID [Dxxx] to its true speaker and emotion.\n\n"
        "CRITICAL VOCATIVE RULES:\n"
        "- 'Zorian! Over here!' is spoken TO Zorian by the OTHER person (NOT by zorian).\n"
        "- 'Hello Ben,' is spoken TO Ben (NOT by benisek).\n"
        "- 'Kiri, I have to pack.' is spoken TO Kirielle (NOT by kirielle).\n\n"
        f"Known characters (reuse exact snake_case IDs):\n{char_block}\n\n"
        f"If a new minor speaking character appears, add them to `new_characters`.\n"
        f"Valid emotions: {valid_emos}\n\n"
        f"Chapter: {title} ({len(dialogue_refs)} dialogue IDs)\n"
        f"--- ANNOTATED CHAPTER START ---\n{annotated}\n--- ANNOTATED CHAPTER END ---\n\n"
        "Return STRICT JSON:\n"
        '{"new_characters": {"id": {"gender": "male|female|unknown", "note": "..."}}, '
        '"attributions": [{"id": 1, "speaker": "character_id", "emotion": "neutral"}]}'
    )


def attribute_chapter_with_llm(
    title: str,
    raw_text: str,
    known_characters: Dict[str, Any],
    model: str = DEFAULT_OLLAMA_MODEL,
    base_url: str = DEFAULT_OLLAMA_URL,
    pov_speaker: str = "zorian",
    llm_caller: Optional[Callable[[str], Dict[str, Any]]] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    stop_check: Optional[Callable[[], bool]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], List[str]]:
    """Run Tag-Only LLM attribution on a full chapter.

    Returns (validated_script_data, updated_characters_bible, repair_warnings).
    """
    characters = {k: dict(v) for k, v in (known_characters or {}).items()}
    if "narrator" not in characters:
        characters["narrator"] = {"gender": "male", "note": "main POV narrator"}

    items, dialogue_refs = segment_chapter_lossless(title, raw_text)
    if not dialogue_refs:
        validated = assemble_script_from_attributions(items, {}, characters)
        validated["tagged_by"] = "no_dialogue"
        return validated, characters, []

    windows = _build_window_blocks(items, max_dialogues=28)
    raw_attr: Dict[int, Dict[str, str]] = {}
    prev_context = ""

    caller = llm_caller or (lambda p: _call_ollama_json(p, model=model, base_url=base_url))

    for w_idx, win in enumerate(windows):
        if stop_check and stop_check():
            raise _TaggingCancelled("Stopped by user")
        win_text, target_dids = _format_window_text(win)
        if not target_dids:
            prev_context = win_text[-600:]
            continue

        char_lines = _format_character_bible(characters)
        valid_emos = ", ".join(EMOTION_PRESETS.keys())
        id_list = ", ".join(str(d) for d in target_dids)
        prompt = (
            f"Chapter: {title}\n"
            f"Known characters (use lowercase snake_case keys):\n{char_lines}\n\n"
            f"If a NEW minor speaking character appears (e.g. train_announcer, train_girl, boy_with_bike), "
            f"add them to `new_characters` with gender (`male`/`female`/`unknown`) and a short note.\n"
            f"Valid emotions: {valid_emos}\n\n"
            + (f"Recent preceding context:\n{prev_context}\n\n" if prev_context else "")
            + f"Annotate EVERY dialogue ID in [{id_list}]:\n\n{win_text}\n\n"
            + "Return STRICT JSON with this shape:\n"
            + '{"new_characters": {"id": {"gender": "male|female|unknown", "note": "..."}}, '
            + '"attributions": [{"id": 1, "speaker": "character_id", "emotion": "neutral"}]}'
        )

        resp = caller(prompt)
        parsed_attrs, parsed_nc = _parse_llm_attributions(resp)
        for key, nc_info in parsed_nc.items():
            if key not in characters:
                characters[key] = nc_info
        raw_attr.update(parsed_attrs)

        # Coverage gate: if window returned <75% of target IDs, retry once for the missing IDs
        missing = [d for d in target_dids if d not in raw_attr]
        if missing and (len(missing) > 0.25 * len(target_dids)):
            if stop_check and stop_check():
                raise _TaggingCancelled("Stopped by user")
            retry_ids = ", ".join(str(d) for d in missing)
            retry_prompt = (
                prompt
                + f"\n\nIMPORTANT: Your previous response missed dialogue IDs: [{retry_ids}]. "
                + "Return an `attributions` array with one entry `{id: <int>, speaker: <str>, emotion: <str>}` for EVERY missing ID."
            )
            resp2 = caller(retry_prompt)
            parsed_attrs2, parsed_nc2 = _parse_llm_attributions(resp2)
            for key, nc_info in parsed_nc2.items():
                if key not in characters:
                    characters[key] = nc_info
            raw_attr.update(parsed_attrs2)

        prev_context = win_text[-700:]
        if progress_callback:
            progress_callback(w_idx + 1, len(windows))

    total_expected = len(dialogue_refs)
    matched_count = sum(1 for r in dialogue_refs if r["id"] in raw_attr)
    coverage_pct = round((matched_count / max(1, total_expected)) * 100.0, 1)

    repaired, warnings = validate_and_repair_attributions(
        dialogue_refs, raw_attr, characters, pov_speaker=pov_speaker
    )
    validated = assemble_script_from_attributions(items, repaired, characters)
    validated["tagged_by"] = f"llm:{model}"
    validated["coverage_pct"] = coverage_pct
    if matched_count < total_expected:
        warnings.insert(0, f"LLM coverage: {matched_count}/{total_expected} ({coverage_pct}%)")
    return validated, characters, warnings


class TaggingManager:
    """Thread-safe background manager for Local LLM Auto-Tagging with window-level ETA & SSE."""

    def __init__(self):
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._state: Dict[str, Any] = {
            "status": "idle",
            "project": None,
            "model": DEFAULT_OLLAMA_MODEL,
            "current_chapter": "",
            "chapter_idx": -1,
            "done_chapters": 0,
            "total_chapters": 0,
            "done_windows": 0,
            "total_windows": 0,
            "pct": 0.0,
            "elapsed_sec": 0.0,
            "eta": "Estimating...",
            "sec_per_win": 0.0,
            "tagged_dialogues": 0,
            "warnings_count": 0,
            "last_message": "",
            "error": None,
        }

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def stop(self) -> Dict[str, Any]:
        self._stop_event.set()
        with self._lock:
            if self._state["status"] == "running":
                self._state["last_message"] = "Stopping after current window…"
        return self.get_state()

    def start(
        self,
        project_name: str,
        all_chapters: List[Dict[str, Any]],
        chapter_indices: List[int],
        model: str,
        broadcast_fn: Callable[[str, Dict[str, Any]], None],
        pov_speaker: str = "zorian",
        before_start_hook: Optional[Callable[[], None]] = None,
    ) -> Dict[str, Any]:
        from progress_manager import (
            get_presets,
            load_characters,
            load_excluded_voices,
            load_presets_meta,
            load_voice_map,
            save_chapter_script,
            save_characters,
            save_voice_map,
        )
        from script_director import auto_assign_voices, build_casting_passport
        from tag_book_llm import rebuild_book_passport

        with self._lock:
            if self._state["status"] == "running":
                raise RuntimeError("Auto-Tagging is already running.")

        targets = [all_chapters[i] for i in chapter_indices if 0 <= i < len(all_chapters)]
        if not targets:
            raise ValueError("No valid chapters selected for tagging.")

        est = estimate_tagging_work(targets, model=model)
        if before_start_hook:
            before_start_hook()

        self._stop_event.clear()
        total_windows = est["windows"]
        initial_eta = est["est_label"] if total_windows > 0 else "00:00"

        with self._lock:
            self._state.update({
                "status": "running",
                "project": project_name,
                "model": model,
                "current_chapter": targets[0]["title"],
                "chapter_idx": chapter_indices[0],
                "done_chapters": 0,
                "total_chapters": len(targets),
                "done_windows": 0,
                "total_windows": total_windows,
                "pct": 0.0,
                "elapsed_sec": 0.0,
                "eta": initial_eta,
                "sec_per_win": est["sec_per_window"],
                "tagged_dialogues": 0,
                "warnings_count": 0,
                "last_message": f"Starting {len(targets)} chapter(s) with {model}…",
                "error": None,
            })
        broadcast_fn("tag_state", self.get_state())

        def _worker():
            start_mono = time.monotonic()
            done_windows = 0
            done_chapters = 0
            tagged_dialogues = 0
            total_warnings = 0
            cancelled = False
            error_msg = None
            bible = load_characters(project_name)

            try:
                for pos, ch in enumerate(targets):
                    if self._stop_event.is_set():
                        cancelled = True
                        break
                    c_idx = ch.get("index", chapter_indices[pos])
                    title = ch["title"]
                    ch_est = est["per_chapter"][pos]
                    with self._lock:
                        self._state.update({
                            "current_chapter": title,
                            "chapter_idx": c_idx,
                            "last_message": f"[{pos + 1}/{len(targets)}] Tagging \"{title}\"…",
                        })
                    broadcast_fn("tag_progress", self.get_state())

                    if ch_est["windows"] == 0:
                        done_chapters += 1
                        with self._lock:
                            self._state["done_chapters"] = done_chapters
                        continue

                    win_before = done_windows
                    ch_start = time.monotonic()

                    def _on_win(w_done: int, _w_tot: int):
                        nonlocal done_windows
                        done_windows = win_before + w_done
                        elapsed = max(0.01, time.monotonic() - start_mono)
                        spw = elapsed / max(1, done_windows)
                        remaining = max(0, total_windows - done_windows)
                        eta_str = _fmt_hms(remaining * spw) if remaining > 0 else "00:00"
                        pct = round(min(100.0, (done_windows / max(1, total_windows)) * 100.0), 1)
                        with self._lock:
                            self._state.update({
                                "done_windows": done_windows,
                                "pct": pct,
                                "elapsed_sec": round(elapsed, 1),
                                "eta": eta_str,
                                "sec_per_win": round(spw, 2),
                                "last_message": f"[{pos + 1}/{len(targets)}] \"{title}\" · window {w_done}/{_w_tot}",
                            })
                        broadcast_fn("tag_progress", self.get_state())

                    validated, bible, warnings = attribute_chapter_with_llm(
                        title,
                        ch["text"],
                        known_characters=bible,
                        model=model,
                        pov_speaker=pov_speaker,
                        progress_callback=_on_win,
                        stop_check=self._stop_event.is_set,
                    )
                    save_characters(project_name, bible)
                    save_chapter_script(project_name, title, validated)
                    record_model_speed(model, ch_est["windows"], time.monotonic() - ch_start)

                    dlg_cnt = sum(1 for e in validated["script"] if e.get("role") not in ("narration", "title"))
                    tagged_dialogues += dlg_cnt
                    total_warnings += len(warnings)
                    done_chapters += 1

                    # Keep voice_map updated for newly discovered characters without touching manual picks
                    passport = build_casting_passport(validated)
                    excluded = load_excluded_voices(project_name)
                    vm = auto_assign_voices(
                        passport,
                        available_voices=get_presets(),
                        presets_meta=load_presets_meta(),
                        existing_voice_map=load_voice_map(project_name),
                        excluded_voices=excluded,
                        book_lang="en",
                        characters_meta=bible,
                    )
                    save_voice_map(project_name, vm, excluded_voices=excluded)

                    with self._lock:
                        self._state.update({
                            "done_chapters": done_chapters,
                            "tagged_dialogues": tagged_dialogues,
                            "warnings_count": total_warnings,
                        })
                    broadcast_fn("tag_progress", self.get_state())

                if done_chapters > 0:
                    try:
                        rebuild_book_passport(project_name, all_chapters)
                    except Exception:
                        pass
            except _TaggingCancelled:
                cancelled = True
            except Exception as e:
                error_msg = str(e)
            finally:
                elapsed = max(0.0, time.monotonic() - start_mono)
                if error_msg:
                    msg = f"Error: {error_msg}"
                elif cancelled:
                    msg = f"Stopped. Tagged {done_chapters}/{len(targets)} chapter(s) ({tagged_dialogues} dialogues)."
                elif total_windows == 0:
                    msg = f"No dialogue lines found — LLM skipped."
                else:
                    msg = f"Done! Tagged {done_chapters} chapter(s) ({tagged_dialogues} dialogues) in {_fmt_hms(elapsed)}."
                with self._lock:
                    self._state.update({
                        "status": "idle",
                        "elapsed_sec": round(elapsed, 1),
                        "pct": 100.0 if (not cancelled and not error_msg) else self._state["pct"],
                        "eta": "00:00" if (not cancelled and not error_msg) else self._state["eta"],
                        "last_message": msg,
                        "error": error_msg,
                    })
                broadcast_fn("tag_state", self.get_state())

        threading.Thread(target=_worker, daemon=True).start()
        return self.get_state()


tagging_manager = TaggingManager()
