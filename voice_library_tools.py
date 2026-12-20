"""Acoustic voice profiler and FFmpeg rubberband age-variant preset generator.

Keeps voice_library_tools focused strictly on:
  1. profile_voice_file(path) -> f0_hz, duration_sec, rms_db, suggested_gender
  2. profile_all_presets() -> fills missing f0_hz without overwriting manual tags/age
  3. create_age_variant_preset(...) -> creates clean derived presets under presets/derived/
"""

import os
import subprocess
import tempfile
from typing import Any, Dict, Optional

import numpy as np
import soundfile as sf

from audio_postprocess import (
    DEFAULT_REF_PEAK_LIMIT_DB,
    DEFAULT_REF_TARGET_RMS_DB,
    normalize_rms,
    smart_trim_edges,
)
from progress_manager import (
    PRESETS_DIR,
    get_presets,
    load_presets_meta,
    safe_preset_path,
    save_presets_meta,
)
from text_utils import sanitize_filename

AGE_VARIANT_STYLES: Dict[str, Dict[str, Any]] = {
    "child_girl": {
        "semitones": 2.8,
        "formant_scale": 1.07,
        "age": "child",
        "gender": "female",
        "tags": ["bright", "young", "soft", "child"],
        "eq": "highpass=f=120,equalizer=f=3200:t=q:w=1.1:g=1.2",
        "note": "Derived child female voice (+2.8 st, light formant shift)",
    },
    "teen_girl": {
        "semitones": 1.5,
        "formant_scale": 1.03,
        "age": "teen",
        "gender": "female",
        "tags": ["bright", "young", "clear"],
        "eq": "highpass=f=100",
        "note": "Derived teen female voice (+1.5 st)",
    },
    "elder_female": {
        "semitones": -2.0,
        "formant_scale": 0.98,
        "age": "elder",
        "gender": "female",
        "tags": ["mature", "warm", "deep", "elder"],
        "eq": "lowshelf=f=220:g=1.5,highshelf=f=6000:g=-1.5",
        "note": "Derived elder female voice (-2.0 st, warm rolloff)",
    },
    "child_boy": {
        "semitones": 3.5,
        "formant_scale": 1.08,
        "age": "child",
        "gender": "male",
        "tags": ["bright", "young", "child"],
        "eq": "highpass=f=120",
        "note": "Derived child male voice (+3.5 st)",
    },
    "elder_male": {
        "semitones": -2.2,
        "formant_scale": 0.97,
        "age": "elder",
        "gender": "male",
        "tags": ["mature", "warm", "deep", "elder"],
        "eq": "lowshelf=f=180:g=1.5,highshelf=f=5500:g=-1.5",
        "note": "Derived elder male voice (-2.2 st, warm rolloff)",
    },
}


def _load_mono_audio(path: str, target_sr: int = 24000) -> tuple[np.ndarray, int]:
    """Read an audio file as mono float32, falling back to ffmpeg for mp3/m4a."""
    try:
        y, sr = sf.read(path, dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr == target_sr or sr >= 16000:
            return y.astype(np.float32), int(sr)
    except Exception:
        pass

    with tempfile.TemporaryDirectory() as td:
        tmp = os.path.join(td, "dec.wav")
        subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", path, "-ac", "1", "-ar", str(target_sr), tmp],
            check=True,
        )
        y, sr = sf.read(tmp, dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        return y.astype(np.float32), int(sr)


def estimate_f0_hz(wav: np.ndarray, sr: int, fmin: float = 70.0, fmax: float = 420.0) -> Optional[float]:
    """Estimate median fundamental frequency (Hz) on voiced frames via autocorrelation."""
    arr = np.asarray(wav, dtype=np.float32)
    if arr.size < sr // 4:
        return None

    frame_len = int(sr * 0.04)  # 40ms
    hop = int(sr * 0.02)        # 20ms
    min_lag = max(1, int(sr / fmax))
    max_lag = min(frame_len - 2, int(sr / fmin))
    if max_lag <= min_lag:
        return None

    # Energy threshold to skip silence
    frame_rms = []
    for i in range(0, len(arr) - frame_len, hop):
        seg = arr[i : i + frame_len]
        frame_rms.append(float(np.sqrt(np.mean(seg * seg) + 1e-12)))
    if not frame_rms:
        return None
    rms_thresh = max(0.015, float(np.percentile(frame_rms, 65)) * 0.35)

    win = np.hanning(frame_len).astype(np.float32)
    f0s = []
    for idx, i in enumerate(range(0, len(arr) - frame_len, hop)):
        if frame_rms[idx] < rms_thresh:
            continue
        seg = arr[i : i + frame_len] - np.mean(arr[i : i + frame_len])
        seg = seg * win
        ac = np.correlate(seg, seg, mode="full")[frame_len - 1 :]
        if ac[0] <= 1e-8:
            continue
        ac_norm = ac / ac[0]
        slice_ac = ac_norm[min_lag : max_lag + 1]
        best_rel = int(np.argmax(slice_ac))
        if slice_ac[best_rel] >= 0.35:
            lag = min_lag + best_rel
            f0s.append(float(sr) / float(lag))

    if len(f0s) < 3:
        return None
    return round(float(np.median(f0s)), 1)


def profile_voice_file(path: str) -> Dict[str, Any]:
    """Compute acoustic metrics (f0_hz, duration_sec, rms_db, suggested_gender) for a preset."""
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"Audio file not found: {path}")
    y, sr = _load_mono_audio(path)
    dur = round(len(y) / float(sr), 2) if sr > 0 else 0.0
    rms = float(np.sqrt(np.mean(y * y) + 1e-12)) if y.size else 0.0
    rms_db = round(20.0 * np.log10(max(rms, 1e-9)), 1)
    f0 = estimate_f0_hz(y, sr)
    suggested_gender = "unknown"
    if f0 is not None:
        suggested_gender = "female" if f0 >= 162.0 else "male"
    return {
        "f0_hz": f0,
        "duration_sec": dur,
        "rms_db": rms_db,
        "suggested_gender": suggested_gender,
    }


def profile_all_presets(overwrite_f0: bool = False) -> Dict[str, Any]:
    """Compute missing f0_hz for presets in presets_meta.json without erasing manual tags/age."""
    meta = load_presets_meta()
    updated = 0
    for name in get_presets():
        if name == "Default Voice":
            continue
        cur = dict(meta.get(name) or {})
        if cur.get("f0_hz") is not None and not overwrite_f0:
            continue
        try:
            full = safe_preset_path(name)
            prof = profile_voice_file(full)
        except Exception:
            continue
        if prof["f0_hz"] is not None:
            cur["f0_hz"] = prof["f0_hz"]
            if not cur.get("gender") or cur.get("gender") == "unknown":
                cur["gender"] = prof["suggested_gender"]
            cur.setdefault("lang", "en")
            cur.setdefault("source", "auto_profile")
            meta[name] = cur
            updated += 1
    if updated:
        save_presets_meta(meta)
    return {"updated": updated, "meta": meta}


def create_age_variant_preset(
    src_preset: str,
    out_name: str,
    preset_style: str = "child_girl",
    semitones: Optional[float] = None,
) -> Dict[str, Any]:
    """Create a clean formant-aware pitch-shifted preset under presets/derived/.

    Uses FFmpeg's rubberband filter (falling back to asetrate+atempo if needed),
    normalizes RMS to -23.0 dBFS, trims edge artifacts, profiles f0_hz, and updates presets_meta.json.
    """
    src_path = safe_preset_path(src_preset)
    if not os.path.isfile(src_path):
        raise FileNotFoundError(f"Source preset not found: {src_preset}")

    style_key = (preset_style or "child_girl").lower().strip()
    cfg = AGE_VARIANT_STYLES.get(style_key, AGE_VARIANT_STYLES["child_girl"])
    st = float(cfg["semitones"] if semitones is None else semitones)
    st = max(-6.0, min(6.0, st))
    pitch_ratio = 2.0 ** (st / 12.0)

    safe_out = sanitize_filename(out_name, default=f"{style_key}_variant")
    derived_dir = os.path.join(PRESETS_DIR, "derived")
    os.makedirs(derived_dir, exist_ok=True)
    rel_name = f"derived/{safe_out}.wav"
    out_path = safe_preset_path(rel_name)

    eq_part = f",{cfg['eq']}" if cfg.get("eq") else ""
    formant_arg = ""
    if abs(float(cfg.get("formant_scale", 1.0)) - 1.0) > 1e-3:
        # rubberband formant=preserved keeps natural vocal tract; slight pitch shift handles age
        formant_arg = ":formant=preserved"

    af_rb = f"rubberband=pitch={pitch_ratio:.5f}{formant_arg}{eq_part}"

    with tempfile.TemporaryDirectory() as td:
        tmp_wav = os.path.join(td, "shifted.wav")
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", src_path, "-ac", "1", "-ar", "24000", "-af", af_rb, tmp_wav],
                check=True,
            )
        except subprocess.CalledProcessError:
            # Portable fallback without librubberband
            tempo_fix = 1.0 / pitch_ratio
            af_fb = f"asetrate={int(24000 * pitch_ratio)},aresample=24000,atempo={tempo_fix:.4f}{eq_part}"
            subprocess.run(
                ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", src_path, "-ac", "1", "-ar", "24000", "-af", af_fb, tmp_wav],
                check=True,
            )

        y, sr = sf.read(tmp_wav, dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        y, _, _ = smart_trim_edges(y, sr)
        y = normalize_rms(y, target_rms_db=DEFAULT_REF_TARGET_RMS_DB, peak_limit_db=DEFAULT_REF_PEAK_LIMIT_DB)
        sf.write(out_path, y, sr)

    prof = profile_voice_file(out_path)
    meta = load_presets_meta()
    src_meta = meta.get(src_preset.replace("\\", "/")) or {}
    meta[rel_name] = {
        "gender": src_meta.get("gender") or cfg["gender"],
        "lang": src_meta.get("lang") or "en",
        "age": cfg["age"],
        "tags": list(cfg["tags"]),
        "f0_hz": prof["f0_hz"],
        "derived_from": src_preset.replace("\\", "/"),
        "note": cfg["note"],
        "source": "derived",
    }
    save_presets_meta(meta)
    return {
        "name": rel_name,
        "display_name": safe_out,
        "folder": "derived",
        "duration_sec": prof["duration_sec"],
        "is_default": False,
        "meta": meta[rel_name],
    }
