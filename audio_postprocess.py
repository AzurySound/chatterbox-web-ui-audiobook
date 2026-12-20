"""Studio-grade audio preprocessing and postprocessing helpers for Chatterbox.

All functions are pure, deterministic (when seeded), and safe to call even if
FFmpeg is missing (with clean fallbacks where practical).
"""

import hashlib
import os
import random
import subprocess
import tempfile
import numpy as np
import soundfile as sf

DEFAULT_REF_TARGET_RMS_DB = -23.0
DEFAULT_REF_PEAK_LIMIT_DB = -3.0
DEFAULT_ROOM_TONE_DB = None

# Empirically tuned against live audiobook Chapter 139 reference:
#   - removes sub rumble (<85 Hz)
#   - gently tames boxy low-mid boom (-1.5 dB @ 190 Hz)
#   - adds presence/clarity (+1.8 dB @ 3.4 kHz) & subtle air (+1.0 dB @ 7.5 kHz)
#   - gentle compression to control peaks without killing inter-utterance dynamics
#   - EBU R128 loudnorm to -16.4 LUFS, -1.5 dB TP, LRA=8.0
STUDIO_MASTERING_AF = (
    "highpass=f=85,"
    "equalizer=f=190:t=q:w=1.0:g=-1.5,"
    "equalizer=f=3400:t=q:w=1.1:g=1.8,"
    "highshelf=f=7500:g=1.0,"
    "acompressor=threshold=-16dB:ratio=1.5:attack=15:release=160:makeup=1.0,"
    "loudnorm=I=-16.4:TP=-1.5:LRA=8.0"
)


def normalize_rms(wav, target_rms_db=DEFAULT_REF_TARGET_RMS_DB, peak_limit_db=DEFAULT_REF_PEAK_LIMIT_DB):
    """Normalize a float32 waveform to target RMS (dBFS) with a hard peak ceiling."""
    arr = np.asarray(wav, dtype=np.float32)
    if arr.size == 0:
        return arr
    rms = float(np.sqrt(np.mean(arr ** 2) + 1e-12))
    if rms < 1e-7:
        return arr
    gain = (10.0 ** (target_rms_db / 20.0)) / rms
    out = arr * gain
    peak = float(np.max(np.abs(out)) + 1e-12)
    peak_lim = 10.0 ** (peak_limit_db / 20.0)
    if peak > peak_lim:
        out = out * (peak_lim / peak)
    return out.astype(np.float32)


def normalize_reference_audio(
    ref_audio_path,
    target_rms_db=DEFAULT_REF_TARGET_RMS_DB,
    peak_limit_db=DEFAULT_REF_PEAK_LIMIT_DB,
    target_sr=24000,
    cache_dir=None,
):
    """Return path to a cached mono WAV copy of ref_audio_path normalized to target RMS.

    Never modifies the original reference file. If conversion fails for any reason,
    falls back to returning the original path so generation is never blocked.
    """
    if not ref_audio_path or not os.path.exists(ref_audio_path):
        return ref_audio_path

    if cache_dir is None:
        cache_dir = os.path.join(tempfile.gettempdir(), "chatterbox_norm_refs")
    os.makedirs(cache_dir, exist_ok=True)

    st = os.stat(ref_audio_path)
    key = f"{os.path.abspath(ref_audio_path)}|{st.st_mtime_ns}|{st.st_size}|{target_rms_db}|{peak_limit_db}|{target_sr}"
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]
    base = os.path.splitext(os.path.basename(ref_audio_path))[0]
    safe_base = "".join(c for c in base if c.isalnum() or c in ("_", "-"))[:32] or "ref"
    out_path = os.path.join(cache_dir, f"{safe_base}_{digest}.wav")

    if os.path.exists(out_path) and os.path.getsize(out_path) > 1000:
        return out_path

    try:
        y, sr = None, None
        try:
            y, sr = sf.read(ref_audio_path, dtype="float32")
            if y.ndim > 1:
                y = y.mean(axis=1)
        except Exception:
            y = None

        if y is None or sr != target_sr:
            tmp_wav = out_path + ".decode.wav"
            subprocess.run(
                ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", ref_audio_path, "-ac", "1", "-ar", str(target_sr), tmp_wav],
                check=True,
            )
            y, sr = sf.read(tmp_wav, dtype="float32")
            if y.ndim > 1:
                y = y.mean(axis=1)
            try:
                os.remove(tmp_wav)
            except OSError:
                pass

        y_norm = normalize_rms(y, target_rms_db=target_rms_db, peak_limit_db=peak_limit_db)
        sf.write(out_path, y_norm, sr)
        return out_path
    except Exception as e:
        print(f"Warning: could not normalize reference '{ref_audio_path}': {e}")
        return ref_audio_path


def smart_trim_edges(
    wav,
    sr,
    speech_db=-40.0,
    min_island_ms=100,
    min_gap_ms=90,
    pad_ms=32,
):
    """Trim leading/trailing silence AND remove isolated edge clicks/pops/breaths.

    Returns (trimmed_wav, removed_leading_count, removed_trailing_count).
    """
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    hop = max(1, int(sr * 0.01))  # 10ms
    win = max(hop, int(sr * 0.02))  # 20ms
    if len(arr) < win * 4:
        return arr, 0, 0

    n = (len(arr) - win) // hop
    if n <= 2:
        return arr, 0, 0

    db = np.empty(n, dtype=np.float32)
    for i in range(n):
        seg = arr[i * hop : i * hop + win]
        db[i] = 20.0 * np.log10(float(np.sqrt(np.mean(seg * seg) + 1e-12)) + 1e-12)
    active = db > speech_db

    islands = []
    in_i, s0 = False, 0
    for i, a in enumerate(active):
        if a and not in_i:
            in_i, s0 = True, i
        elif not a and in_i:
            islands.append([s0, i])
            in_i = False
    if in_i:
        islands.append([s0, n])
    if not islands:
        return arr, 0, 0

    gap_frames = max(1, int(min_gap_ms / 10))
    merged = [islands[0]]
    for cur in islands[1:]:
        if cur[0] - merged[-1][1] < gap_frames:
            merged[-1][1] = cur[1]
        else:
            merged.append(cur)

    min_frames = max(1, int(min_island_ms / 10))
    removed_start, removed_end = 0, 0
    while len(merged) > 1 and (merged[0][1] - merged[0][0]) < min_frames:
        removed_start += 1
        merged.pop(0)
    while len(merged) > 1 and (merged[-1][1] - merged[-1][0]) < min_frames:
        removed_end += 1
        merged.pop()

    # Drop quiet/short edge breaths separated by >=160ms from main speech
    max_db = float(np.max(db))
    while len(merged) > 1 and (merged[1][0] - merged[0][1]) >= 16:
        isl_max = float(np.max(db[merged[0][0] : merged[0][1]]))
        if isl_max < max_db - 12.0 or (merged[0][1] - merged[0][0]) < 22:
            removed_start += 1
            merged.pop(0)
        else:
            break
    while len(merged) > 1 and (merged[-1][0] - merged[-2][1]) >= 16:
        isl_max = float(np.max(db[merged[-1][0] : merged[-1][1]]))
        if isl_max < max_db - 12.0 or (merged[-1][1] - merged[-1][0]) < 22:
            removed_end += 1
            merged.pop()
        else:
            break

    pad = int(sr * pad_ms / 1000.0)
    s_samp = max(0, merged[0][0] * hop - pad)
    e_samp = min(len(arr), merged[-1][1] * hop + win + pad)
    return arr[s_samp:e_samp], removed_start, removed_end


def apply_fade(wav, sr, fade_ms=14):
    """Apply smooth linear fade-in and fade-out to prevent click discontinuities."""
    arr = np.asarray(wav, dtype=np.float32).copy()
    n = min(int(sr * fade_ms / 1000.0), len(arr) // 4)
    if n > 0:
        arr[:n] *= np.linspace(0.0, 1.0, n, dtype=np.float32)
        arr[-n:] *= np.linspace(1.0, 0.0, n, dtype=np.float32)
    return arr


def make_room_tone(n_samples, level_db=DEFAULT_ROOM_TONE_DB, seed=None):
    """Generate soft low-pass filtered room tone instead of harsh digital zeros."""
    if n_samples <= 0:
        return np.zeros(0, dtype=np.float32)
    if level_db is None or level_db <= -100.0:
        return np.zeros(n_samples, dtype=np.float32)
    amp = 10.0 ** (level_db / 20.0)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(n_samples).astype(np.float32)
    k = np.ones(8, dtype=np.float32) / 8.0
    noise = np.convolve(noise, k, mode="same")
    std = float(np.std(noise) + 1e-9)
    return (noise / std * amp).astype(np.float32)


def _atempo_filter_chain(speed):
    """Build valid FFmpeg atempo chain (each stage supports 0.5..2.0)."""
    speed = float(speed)
    parts = []
    while speed > 2.0:
        parts.append("atempo=2.0")
        speed /= 2.0
    while speed < 0.5:
        parts.append("atempo=0.5")
        speed *= 2.0
    parts.append(f"atempo={speed:.4f}")
    return ",".join(parts)


def apply_speed_atempo(wav, sr, speed):
    """Pitch-preserving speed change using FFmpeg atempo (fallback: linear resample)."""
    speed = float(speed)
    arr = np.asarray(wav, dtype=np.float32)
    if abs(speed - 1.0) < 1e-3 or arr.size == 0:
        return arr

    try:
        with tempfile.TemporaryDirectory() as td:
            in_p = os.path.join(td, "in.wav")
            out_p = os.path.join(td, "out.wav")
            sf.write(in_p, arr, sr)
            subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", in_p, "-af", _atempo_filter_chain(speed), out_p,
                ],
                check=True,
            )
            out, _ = sf.read(out_p, dtype="float32")
            return out.astype(np.float32)
    except Exception:
        orig_len = len(arr)
        new_len = int(orig_len / speed)
        if new_len <= 0:
            return arr
        old_idx = np.arange(orig_len)
        new_idx = np.linspace(0, orig_len - 1, new_len)
        return np.interp(new_idx, old_idx, arr).astype(np.float32)


def compute_contextual_pause_ms(
    prev_text="",
    next_text="",
    same_speaker=True,
    is_paragraph_break=False,
    is_scene_break=False,
    base_chunk_ms=520.0,
    jitter_ms=45,
    rng=None,
):
    """Compute a natural pause duration (ms) between two adjacent chunks."""
    if is_scene_break:
        base = 2000.0
    elif is_paragraph_break:
        base = max(base_chunk_ms + 240.0, 760.0)
    elif not same_speaker:
        base = 300.0
    else:
        t = (prev_text or "").strip()
        if t.endswith("...") or t.endswith("…"):
            base = base_chunk_ms + 180.0
        elif t.endswith("?") or t.endswith("!"):
            base = base_chunk_ms + 90.0
        else:
            base = base_chunk_ms

    if jitter_ms > 0:
        r = rng if rng is not None else random
        j = r.randint(-int(jitter_ms), int(jitter_ms)) if base >= 350 else r.randint(-20, 20)
        base += j
    return max(140.0, float(base))


def apply_role_fx(wav, sr, role):
    """Apply subtle, fast in-RAM DSP treatment for special roles (system / internal_thought).

    Uses pure SciPy/NumPy bandpass filtering + short delay echo (no ffmpeg subprocess overhead).
    """
    arr = np.asarray(wav, dtype=np.float32)
    if role not in ("system", "internal_thought") or arr.size < 64:
        return arr

    try:
        from scipy.signal import butter, sosfilt

        if role == "system":
            low_hz, high_hz, delay_ms, decay = 220.0, 5200.0, 32.0, 0.18
        else:
            low_hz, high_hz, delay_ms, decay = 140.0, 4800.0, 45.0, 0.14

        nyq = 0.5 * float(sr)
        lo = max(0.001, min(low_hz / nyq, 0.95))
        hi = max(lo + 0.01, min(high_hz / nyq, 0.99))
        sos = butter(2, [lo, hi], btype="bandpass", output="sos")
        y = sosfilt(sos, arr).astype(np.float32)

        # Short subtle echo (2 taps)
        delay_samp = int(sr * delay_ms / 1000.0)
        if 0 < delay_samp < len(y):
            out = y.copy()
            out[delay_samp:] += y[:-delay_samp] * decay
            d2 = delay_samp * 2
            if d2 < len(y):
                out[d2:] += y[:-d2] * (decay * decay * 0.6)
            return np.clip(out, -0.98, 0.98).astype(np.float32)
        return y
    except Exception:
        return arr
