"""Batch Voice Harvester: extract clean, silence-snapped, RMS-normalized character
voice presets from a live audiobook (M4B) aligned against its EPUB text.

Produces WAV presets in presets/wtc_harvested/ normalized to -23.0 dBFS RMS
(peak <= -3.0 dB) with strict silence-boundary snapping so no syllable is clipped.
"""

import json
import os
import re
import shutil
import subprocess
import time
import zipfile
import numpy as np
import soundfile as sf
import torch
from transformers import pipeline

from audio_postprocess import normalize_rms

ROOT = os.path.dirname(os.path.abspath(__file__))
LIVE_M4B = r"D:\Books\Sound and Silence - Alexander Wales.m4b"
WTC_EPUB = os.path.join(
    ROOT,
    "projects",
    "Worth the Candle 138 - 246 Books 5-9",
    "Worth the Candle 138 - 246 Books 5-9.epub",
)
OUT_DIR = os.path.join(ROOT, "presets", "wtc_harvested")
WORK_DIR = os.path.join(ROOT, "scratch", "wtc_harvest_work")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(WORK_DIR, exist_ok=True)

TARGETS = [
    {"preset": "wtc_amaryllis", "speaker": "Amaryllis", "chapter_num": 146, "offset_s": 120.0, "window_s": 420.0},
    {"preset": "wtc_grak", "speaker": "Grak", "chapter_num": 162, "offset_s": 60.0, "window_s": 420.0},
]


def _tokenize(s):
    return set(re.findall(r"[a-z0-9']+", (s or "").lower()))


def _get_m4b_chapter_start(m4b_path, chapter_num):
    out = subprocess.check_output(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_chapters", m4b_path],
        text=True,
        encoding="utf-8",
    )
    data = json.loads(out)
    pat = re.compile(rf"\bChapter\s+{chapter_num}\b", re.IGNORECASE)
    for c in data.get("chapters", []):
        title = c.get("tags", {}).get("title", "")
        if pat.search(title):
            return float(c["start_time"]), float(c["end_time"]), title
    raise ValueError(f"Chapter {chapter_num} not found in {m4b_path}")


def _extract_speaker_lines_from_epub(epub_path, chapter_num, speaker_name):
    with zipfile.ZipFile(epub_path) as z:
        target = None
        for n in z.namelist():
            if n.endswith((".xhtml", ".html")) and f"0{chapter_num}_" in os.path.basename(n):
                target = n
                break
        if not target:
            raise ValueError(f"Chapter {chapter_num} HTML not found in EPUB")
        raw = z.read(target).decode("utf-8", errors="ignore")

    txt = re.sub(r"</p>", "\n\n", raw)
    txt = re.sub(r"<[^>]+>", "", txt)
    txt = re.sub(r"&ldquo;|&rdquo;|&quot;", '"', txt)
    txt = re.sub(r"&rsquo;|&lsquo;|&#39;", "'", txt)
    txt = re.sub(r"&nbsp;", " ", txt)
    paras = [p.strip() for p in txt.split("\n\n") if p.strip()]

    attr_pat = re.compile(
        rf"\b(?:said|asked|replied|responded|snapped|muttered|sighed|added|continued|nodded|whispered|shouted|laughed)\s+{re.escape(speaker_name)}\b"
        rf"|\b{re.escape(speaker_name)}\s+(?:said|asked|replied|responded|snapped|muttered|sighed|added|continued|nodded|whispered|shouted|laughed)\b",
        re.IGNORECASE,
    )
    refs = []
    for p in paras:
        if not attr_pat.search(p):
            continue
        quotes = re.findall(r"(?:“([^”]+)”|\"([^\"]+)\")", p)
        for q1, q2 in quotes:
            q = (q1 or q2).strip()
            if len(q.split()) >= 5:
                refs.append({"text": q, "tokens": _tokenize(q)})
    return refs


def _find_silence_regions(x, sr, thresh_db=-42.0, min_dur_s=0.10):
    hop = max(1, int(sr * 0.01))
    win = max(hop, int(sr * 0.02))
    n = (len(x) - win) // hop
    db = np.array([
        20.0 * np.log10(float(np.sqrt(np.mean(x[i * hop : i * hop + win] ** 2) + 1e-12)) + 1e-12)
        for i in range(n)
    ])
    is_sil = db < thresh_db
    regions, in_s, s0, min_f = [], False, 0, max(1, int(min_dur_s / 0.01))
    for i, val in enumerate(is_sil):
        if val and not in_s:
            in_s, s0 = True, i
        elif not val and in_s:
            if i - s0 >= min_f:
                regions.append((s0 * hop, i * hop))
            in_s = False
    if in_s and n - s0 >= min_f:
        regions.append((s0 * hop, n * hop))
    return regions


def _snap_to_silence(t_start, t_end, sils, sr, search_s=2.5):
    s_samp, e_samp, max_d = int(t_start * sr), int(t_end * sr), int(search_s * sr)
    best_s = min(
        ((abs((a + b) // 2 - s_samp), (a + b) // 2) for a, b in sils if abs((a + b) // 2 - s_samp) <= max_d),
        default=(0, s_samp),
    )[1]
    best_e = min(
        ((abs((a + b) // 2 - e_samp), (a + b) // 2) for a, b in sils if abs((a + b) // 2 - e_samp) <= max_d),
        default=(0, e_samp),
    )[1]
    return best_s, best_e


def _edge_db(seg, sr, ms=30):
    n = max(1, int(sr * ms / 1000.0))
    return (
        float(20.0 * np.log10(np.sqrt(np.mean(seg[:n] ** 2) + 1e-12))),
        float(20.0 * np.log10(np.sqrt(np.mean(seg[-n:] ** 2) + 1e-12))),
    )


def _apply_fade(wav, sr, fade_ms=28):
    w = wav.copy()
    fn = min(int(sr * fade_ms / 1000.0), len(w) // 4)
    if fn > 0:
        w[:fn] *= np.linspace(0.0, 1.0, fn, dtype=np.float32)
        w[-fn:] *= np.linspace(1.0, 0.0, fn, dtype=np.float32)
    return w


def main():
    t0 = time.time()
    manifest = {}

    # 1. Reuse already verified clean harvested presets from pilot Ch.139
    pilot_harv = os.path.join(ROOT, "scratch", "pilot_ch139", "harvested")
    for src_name, dst_name in [
        ("narrator_from_live.wav", "wtc_narrator.wav"),
        ("valencia_from_live.wav", "wtc_valencia.wav"),
    ]:
        src = os.path.join(pilot_harv, src_name)
        dst = os.path.join(OUT_DIR, dst_name)
        if os.path.exists(src):
            shutil.copy2(src, dst)
            y, sr = sf.read(dst, dtype="float32")
            manifest[dst_name] = {
                "source": src_name,
                "duration_s": round(len(y) / sr, 2),
                "rms_db": round(float(20.0 * np.log10(np.sqrt(np.mean(y ** 2) + 1e-12))), 1),
                "peak": round(float(np.max(np.abs(y))), 3),
            }
            print(f"Copied verified preset: {dst_name} ({manifest[dst_name]['duration_s']}s)")

    # 2. Load Whisper once on GPU for remaining targets
    device = 0 if torch.cuda.is_available() else -1
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    asr = pipeline("automatic-speech-recognition", model="openai/whisper-base.en", device=device, dtype=dtype)

    for tgt in TARGETS:
        preset_name = tgt["preset"]
        spk = tgt["speaker"]
        ch_num = tgt["chapter_num"]
        ch_start, ch_end, ch_title = _get_m4b_chapter_start(LIVE_M4B, ch_num)
        extract_start = ch_start + tgt["offset_s"]
        extract_dur = min(tgt["window_s"], ch_end - extract_start - 5.0)
        print(f"\n=== Harvesting {preset_name} ({spk}) from {ch_title} @ {extract_start:.1f}s ({extract_dur:.0f}s) ===")

        w24 = os.path.join(WORK_DIR, f"{preset_name}_24k.wav")
        w16 = os.path.join(WORK_DIR, f"{preset_name}_16k.wav")
        subprocess.run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-ss", str(extract_start), "-t", str(extract_dur), "-i", LIVE_M4B,
            "-vn", "-ac", "1", "-ar", "24000", w24,
        ], check=True)
        subprocess.run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", w24, "-ac", "1", "-ar", "16000", w16,
        ], check=True)

        a16, sr16 = sf.read(w16, dtype="float32")
        res = asr({"array": a16, "sampling_rate": sr16}, chunk_length_s=20, stride_length_s=3, return_timestamps=True)
        chunks = res.get("chunks", [])
        refs = _extract_speaker_lines_from_epub(WTC_EPUB, ch_num, spk)
        audio24, sr = sf.read(w24, dtype="float32")
        sils = _find_silence_regions(audio24, sr, thresh_db=-42.0, min_dur_s=0.10)

        tag_ban = re.compile(rf"\b(?:said|asked|replied|snapped|muttered|sighed|added)\s+{re.escape(spk)}\b", re.IGNORECASE)
        cands = []
        for ch in chunks:
            ts = ch.get("timestamp", (None, None))
            if not ts or ts[0] is None or ts[1] is None:
                continue
            s_t, e_t = float(ts[0]), float(ts[1])
            dur = e_t - s_t
            if dur < 2.4 or dur > 14.0:
                continue
            txt = (ch.get("text") or "").strip()
            if tag_ban.search(txt):
                continue  # skip chunks mixed with narrator attribution tags!
            toks = _tokenize(txt)
            if len(toks) < 5:
                continue
            best_score = max(
                (len(toks & r["tokens"]) / min(len(toks), len(r["tokens"])) for r in refs if r["tokens"]),
                default=0.0,
            )
            if best_score < 0.72:
                continue

            si, ei = _snap_to_silence(s_t, e_t, sils, sr, search_s=2.5)
            if ei <= si + int(sr * 2.0):
                continue
            seg = audio24[si:ei]
            peak = float(np.max(np.abs(seg)))
            if peak >= 0.92:
                continue
            sd, ed = _edge_db(seg, sr)
            if sd > -42.0 or ed > -42.0:
                continue
            cands.append({
                "start": round(si / sr, 2),
                "end": round(ei / sr, 2),
                "dur": round((ei - si) / sr, 2),
                "score": round(best_score, 2),
                "edge_db": [round(sd, 1), round(ed, 1)],
                "text": txt,
            })

        cands.sort(key=lambda c: (c["score"], -abs(c["dur"] - 5.5)), reverse=True)
        selected = []
        tot_d = 0.0
        for c in cands:
            if tot_d >= 16.0:
                break
            if any(not (c["end"] <= s["start"] or c["start"] >= s["end"]) for s in selected):
                continue
            selected.append(c)
            tot_d += c["dur"]

        if not selected:
            print(f"  WARNING: no pure silence-snapped candidates found for {preset_name}")
            continue

        pieces, gap = [], np.zeros(int(sr * 0.35), dtype=np.float32)
        for k, s in enumerate(sorted(selected, key=lambda x: x["start"])):
            seg = audio24[int(s["start"] * sr) : int(s["end"] * sr)]
            pieces.append(_apply_fade(normalize_rms(seg, -23.0, -3.0), sr, fade_ms=28))
            if k < len(selected) - 1:
                pieces.append(gap)
            print(f"  + [{s['start']:6.2f}-{s['end']:6.2f}s] dur={s['dur']:.2f}s edges={s['edge_db']} | {s['text'][:60]}")

        out_wav = os.path.join(OUT_DIR, f"{preset_name}.wav")
        combined = normalize_rms(np.concatenate(pieces), -23.0, -3.0)
        sf.write(out_wav, combined, sr)
        manifest[f"{preset_name}.wav"] = {
            "source": ch_title,
            "duration_s": round(len(combined) / sr, 2),
            "rms_db": round(float(20.0 * np.log10(np.sqrt(np.mean(combined ** 2) + 1e-12))), 1),
            "peak": round(float(np.max(np.abs(combined))), 3),
            "segments": sorted(selected, key=lambda x: x["start"]),
        }
        print(f"  -> SAVED {out_wav} ({manifest[f'{preset_name}.wav']['duration_s']}s)")

    with open(os.path.join(OUT_DIR, "harvest_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"\nBatch harvest finished in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
