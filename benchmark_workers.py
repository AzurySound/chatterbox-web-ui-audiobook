r"""Standalone parallel-worker benchmark harness for Chatterbox Audiobook Studio.

Implements the plan in worker_benchmark_plan.md:
- Subprocess-per-run isolation (mirrors tts_worker.py; PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128)
- Pre-flight GPU busy check & thermal cooldown between runs
- Background nvidia-smi telemetry (VRAM, GPU util %, power W, temp C, clocks, throttle reasons)
- Exact metrics: model_load_s, synth/whisper/assemble times, RTF, chars/sec, segments/min,
  qa_pass_rate_%, wer_avg, clipped_count, break-even chapter length
- Zero changes to production code or real project folders (writes only to scratch/benchmarks/)

Usage:
    .\venv_cuda\Scripts\python.exe benchmark_workers.py --suite 1
    .\venv_cuda\Scripts\python.exe benchmark_workers.py --suite 2 --opt-workers 3
    .\venv_cuda\Scripts\python.exe benchmark_workers.py --suite 3 --opt-workers 3
    .\venv_cuda\Scripts\python.exe benchmark_workers.py --suite 4 --pair "original:turbo:3,original:turbo:4"
"""

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PROJECT = os.path.join(PROJECT_DIR, "projects", "Mother of Learning Full-Cast v2")
DEFAULT_SCRIPT_REL = os.path.join("scripts", "6207f09f74183f1b3470176b007738d1.json")
BENCH_ROOT = os.path.join(PROJECT_DIR, "scratch", "benchmarks")


def _query_gpu():
    """Return dict of live GPU metrics from nvidia-smi, or None on error."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,power.draw,clocks.gr,clocks_event_reasons.active",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if not out:
            return None
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "mem_total_mb": float(parts[0]),
            "mem_used_mb": float(parts[1]),
            "mem_free_mb": float(parts[2]),
            "gpu_util": float(parts[3]),
            "temp_c": float(parts[4]),
            "power_w": float(parts[5]) if parts[5] not in ("[N/A]", "") else 0.0,
            "clock_mhz": float(parts[6]) if parts[6] not in ("[N/A]", "") else 0.0,
            "throttle_hex": parts[7] if len(parts) > 7 else "0x0",
        }
    except Exception:
        return None


class GpuTelemetryMonitor:
    """Polls nvidia-smi in a background thread every interval_s seconds."""

    def __init__(self, interval_s=0.5):
        self.interval_s = interval_s
        self.samples = []
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        self.samples = []
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while not self._stop.is_set():
            s = _query_gpu()
            if s:
                s["t"] = time.monotonic()
                self.samples.append(s)
            self._stop.wait(self.interval_s)

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3.0)

    def summary(self):
        if not self.samples:
            return {}
        mem_used = [s["mem_used_mb"] for s in self.samples]
        utils = [s["gpu_util"] for s in self.samples]
        temps = [s["temp_c"] for s in self.samples]
        powers = [s["power_w"] for s in self.samples]
        clocks = [s["clock_mhz"] for s in self.samples]
        throttles = sorted({s["throttle_hex"] for s in self.samples if s["throttle_hex"] not in ("0x0000000000000000", "0x0")})
        return {
            "vram_start_gb": round(mem_used[0] / 1024.0, 2),
            "vram_peak_gb": round(max(mem_used) / 1024.0, 2),
            "vram_avg_gb": round(sum(mem_used) / len(mem_used) / 1024.0, 2),
            "gpu_util_avg_pct": round(sum(utils) / len(utils), 1),
            "temp_start_c": round(temps[0], 1),
            "temp_peak_c": round(max(temps), 1),
            "power_avg_w": round(sum(powers) / len(powers), 1),
            "power_peak_w": round(max(powers), 1),
            "clock_avg_mhz": round(sum(clocks) / len(clocks), 0),
            "throttle_flags": ",".join(throttles) if throttles else "none",
            "wddm_spillover_risk": max(mem_used) / 1024.0 > 21.0,
            "samples": len(self.samples),
        }


def _cooldown(target_temp_c=60.0, max_wait_s=30.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < max_wait_s:
        s = _query_gpu()
        if not s or s["temp_c"] <= target_temp_c:
            return
        time.sleep(2.0)


def _check_gpu_preflight(allow_busy=False):
    s = _query_gpu()
    if not s:
        print("WARN: Could not query nvidia-smi.")
        return
    print(
        f"Pre-flight GPU: {s['mem_used_mb']/1024:.2f} GB used / {s['mem_total_mb']/1024:.2f} GB total "
        f"({s['mem_free_mb']/1024:.2f} GB free), temp={s['temp_c']:.1f}C, clock={s['clock_mhz']:.0f} MHz"
    )
    if not allow_busy and s["mem_used_mb"] > 3500:
        print(
            f"WARN: GPU already uses {s['mem_used_mb']/1024:.2f} GB VRAM before benchmark! "
            "Stop Ollama/Web UI (e.g., `ollama stop`) or pass --allow-busy-gpu to proceed anyway."
        )
        # Check ollama ps if available
        try:
            op = subprocess.check_output(["ollama", "ps"], text=True, stderr=subprocess.DEVNULL, timeout=5).strip()
            if op:
                print(op)
        except Exception:
            pass
        sys.exit(2)


def _load_fixtures(project_dir):
    script_path = os.path.join(project_dir, DEFAULT_SCRIPT_REL)
    voice_map_path = os.path.join(project_dir, "voice_map.json")
    voice_json_path = os.path.join(project_dir, "voice.json")
    parsed_path = os.path.join(project_dir, "parsed_structure.json")

    with open(script_path, encoding="utf-8") as f:
        script_data = json.load(f)
    entries = [e for e in script_data.get("script", []) if str(e.get("text", "")).strip()]

    with open(voice_map_path, encoding="utf-8") as f:
        voice_map = json.load(f)

    default_ref = None
    if os.path.exists(voice_json_path):
        with open(voice_json_path, encoding="utf-8") as f:
            vj = json.load(f)
        default_ref = vj.get("ref_audio_path") or vj.get("preset_path")
    if not default_ref:
        default_ref = voice_map.get("narrator")

    # Resolve relative voice_map paths against presets/ or project_dir
    resolved_vm = {}
    for spk, rp in voice_map.items():
        if not rp or not isinstance(rp, str) or str(spk).startswith("__"):
            continue
        if os.path.isabs(rp) and os.path.exists(rp):
            resolved_vm[spk.lower()] = rp
        elif os.path.exists(os.path.join(PROJECT_DIR, rp)):
            resolved_vm[spk.lower()] = os.path.join(PROJECT_DIR, rp)
        elif os.path.exists(os.path.join(PROJECT_DIR, "presets", rp)):
            resolved_vm[spk.lower()] = os.path.join(PROJECT_DIR, "presets", rp)
        elif os.path.exists(os.path.join(project_dir, rp)):
            resolved_vm[spk.lower()] = os.path.join(project_dir, rp)
        else:
            resolved_vm[spk.lower()] = rp

    if default_ref and not os.path.isabs(default_ref):
        for base in (PROJECT_DIR, os.path.join(PROJECT_DIR, "presets"), project_dir):
            cand = os.path.join(base, default_ref)
            if os.path.exists(cand):
                default_ref = cand
                break

    ch1_text = ""
    if os.path.exists(parsed_path):
        with open(parsed_path, encoding="utf-8") as f:
            ps = json.load(f)
        ch1_text = ps["chapters"][1]["text"]

    return entries, resolved_vm, default_ref, ch1_text


def _select_workload_a_slice(entries, count=40):
    """Deterministic representative slice: preserves narration, short dialogue, and multi-speaker switches."""
    # Take entries[0:40] if they already contain >= 4 speakers; otherwise stratify across chapter.
    head = entries[:count]
    spks = {str(e.get("speaker", "narrator")).lower() for e in head}
    if len(spks) >= 4:
        return head
    step = max(1, len(entries) // count)
    return [entries[i] for i in range(0, len(entries), step)][:count]


def _order_entries(entries, order_mode):
    if order_mode == "interleaved":
        return list(entries)
    if order_mode == "lpt":
        return sorted(entries, key=lambda e: len(str(e.get("text", ""))), reverse=True)
    if order_mode == "speaker":
        return sorted(entries, key=lambda e: (str(e.get("speaker", "narrator")).lower(), -len(str(e.get("text", "")))))
    raise ValueError(f"Unknown order mode: {order_mode}")


# ---------------------------------------------------------------------------
# Child subprocess runner (executes ONE isolated benchmark config)
# ---------------------------------------------------------------------------
def _run_child(cfg):
    import numpy as np
    import soundfile as sf
    import torch

    os.makedirs(cfg["run_dir"], exist_ok=True)
    out_wav = os.path.join(cfg["run_dir"], "output.wav")
    seg_cache = os.path.join(cfg["run_dir"], "seg_cache")

    entries, voice_map, default_ref, ch1_text = _load_fixtures(cfg["project_dir"])
    if cfg["workload"] == "A":
        selected = _select_workload_a_slice(entries, count=cfg["slice_count"])
    elif cfg["workload"] == "C":
        selected = entries
    else:
        selected = []

    if cfg["workload"] in ("A", "C"):
        selected = _order_entries(selected, cfg.get("order_mode", "interleaved"))
        total_chars = sum(len(str(e.get("text", "")).strip()) for e in selected)
        unique_speakers = len({str(e.get("speaker", "narrator")).lower() for e in selected})
    else:
        selected = []
        total_chars = 0
        unique_speakers = 1

    # Import TTSGenerator inside child so GPU state starts completely fresh
    sys.path.insert(0, PROJECT_DIR)
    from tts_generator import TTSGenerator, chunk_text
    from qa_gate import WhisperVerifier

    # Stage timing hooks
    stage_times = {}
    current_stage = [None]
    current_t0 = [None]

    def _on_prog(done, tot, stage=None, **_kwargs):
        now = time.monotonic()
        if stage and stage != current_stage[0]:
            if current_stage[0] is not None and current_t0[0] is not None:
                stage_times[current_stage[0]] = stage_times.get(current_stage[0], 0.0) + (now - current_t0[0])
            current_stage[0] = stage
            current_t0[0] = now

    t_load_0 = time.monotonic()
    gen = TTSGenerator(device="cuda", model_type=cfg["model_type"])
    t_load_1 = time.monotonic()
    model_load_s = t_load_1 - t_load_0

    # Pre-load requested worker replicas (measured separately from steady-state!)
    t_wload_0 = time.monotonic()
    req_w = int(cfg["num_workers"])
    if req_w > 1:
        gen._ensure_workers(req_w)
    t_wload_1 = time.monotonic()
    extra_workers_load_s = t_wload_1 - t_wload_0
    loaded_workers = len(gen.workers)

    # Warm-up (1 tiny utterance on worker 0 so CUDA kernels & allocators warm up)
    if cfg.get("warmup", True):
        gen._prepare_conditionals_cached(0, default_ref)
        with torch.inference_mode():
            gen._generate_chunk(gen.workers[0], "Warm up test.", use_amp=(cfg["mode"] in ("turbo", "turbo_memory")))
        torch.cuda.synchronize()

    verifier = None
    if cfg.get("qa_mode", "off") != "off":
        verifier = WhisperVerifier(device=0)

    # Start steady-state timer & CPU process timer
    t_cpu_0 = time.process_time()
    t_run_0 = time.monotonic()

    qa_report = {}
    status = "ERROR"
    if cfg["workload"] in ("A", "C"):
        status, qa_report = gen.generate_script_audio(
            script_entries=selected,
            voice_map=voice_map,
            output_path=out_wav,
            default_ref_audio_path=default_ref,
            progress_callback=_on_prog,
            mode=cfg["mode"],
            num_workers=req_w,
            qa_max_retries=int(cfg["qa_max_retries"]),
            verifier=verifier,
            qa_mode=cfg["qa_mode"],
            context_padding=True,
            segment_cache_dir=seg_cache,
        )
    else:
        # Workload B: Solo Uniform (40 chunks of ~250-300 chars)
        solo_chunks = [c for c in chunk_text(ch1_text, max_len=280) if len(c) >= 120][: cfg["slice_count"]]
        total_chars = sum(len(c) for c in solo_chunks)
        selected = solo_chunks
        status = gen.generate_chapter_audio(
            text="",
            output_path=out_wav,
            ref_audio_path=default_ref,
            mode=cfg["mode"],
            num_workers=req_w,
            precomputed_chunks=solo_chunks,
        )

    torch.cuda.synchronize()
    t_run_1 = time.monotonic()
    t_cpu_1 = time.process_time()

    if current_stage[0] is not None and current_t0[0] is not None:
        stage_times[current_stage[0]] = stage_times.get(current_stage[0], 0.0) + (t_run_1 - current_t0[0])

    wall_s = t_run_1 - t_run_0
    cpu_s = t_cpu_1 - t_cpu_0

    audio_sec = 0.0
    if os.path.exists(out_wav):
        info = sf.info(out_wav)
        audio_sec = float(info.duration)

    # Extract QA stats
    segs = qa_report.get("segments", []) if isinstance(qa_report, dict) else []
    passed_cnt = sum(1 for s in segs if s.get("passed"))
    qa_pass_rate = (100.0 * passed_cnt / len(segs)) if segs else 100.0
    wers = [float(s["metrics"]["wer"]) for s in segs if isinstance(s.get("metrics"), dict) and "wer" in s["metrics"]]
    wer_avg = (sum(wers) / len(wers)) if wers else None
    clipped = sum(1 for s in segs if any("CLIP" in str(x).upper() for x in s.get("issues", [])))
    retries_hint = sum(1 for s in segs if isinstance(s.get("metrics"), dict) and int(s["metrics"].get("attempts", 1)) > 1)

    phase_a_s = sum(v for k, v in stage_times.items() if k.startswith("Synthesizing"))
    phase_b_s = sum(v for k, v in stage_times.items() if k.startswith("Whisper"))
    phase_r_s = sum(v for k, v in stage_times.items() if k.startswith("Retrying"))
    phase_c_s = sum(v for k, v in stage_times.items() if k.startswith("Assembling"))

    n_items = len(selected)
    result = {
        "name": cfg["name"],
        "suite": cfg["suite"],
        "workload": cfg["workload"],
        "model_type": cfg["model_type"],
        "mode": cfg["mode"],
        "requested_workers": req_w,
        "loaded_workers": loaded_workers,
        "workers_used": qa_report.get("workers_used", loaded_workers) if isinstance(qa_report, dict) else loaded_workers,
        "order_mode": cfg.get("order_mode", "interleaved"),
        "qa_mode": cfg.get("qa_mode", "off"),
        "qa_max_retries": int(cfg.get("qa_max_retries", 1)),
        "items": n_items,
        "unique_speakers": unique_speakers,
        "total_chars": total_chars,
        "status": str(status)[:120],
        "model_load_s": round(model_load_s, 2),
        "extra_workers_load_s": round(extra_workers_load_s, 2),
        "total_load_s": round(model_load_s + extra_workers_load_s, 2),
        "wall_s": round(wall_s, 2),
        "cpu_s": round(cpu_s, 2),
        "audio_s": round(audio_sec, 2),
        "rtf": round(audio_sec / wall_s, 3) if wall_s > 0 else 0.0,
        "chars_per_sec": round(total_chars / wall_s, 1) if wall_s > 0 else 0.0,
        "segs_per_min": round(n_items * 60.0 / wall_s, 1) if wall_s > 0 else 0.0,
        "phase_a_s": round(phase_a_s, 2),
        "phase_b_whisper_s": round(phase_b_s, 2),
        "phase_b_retry_s": round(phase_r_s, 2),
        "phase_c_s": round(phase_c_s, 2),
        "qa_pass_rate_pct": round(qa_pass_rate, 1),
        "wer_avg": round(wer_avg, 3) if wer_avg is not None else "",
        "needs_review": qa_report.get("needs_review_count", 0) if isinstance(qa_report, dict) else 0,
        "clipped": clipped,
        "retries_hint": retries_hint,
        "peak_torch_alloc_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0,
    }

    with open(cfg["result_json"], "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)


# ---------------------------------------------------------------------------
# Whisper batch-size ablation (Suite 3b — reuses existing WAVs from Suite 1!)
# ---------------------------------------------------------------------------
def _run_whisper_batch_ablation(wav_dir, batch_sizes=(8, 16, 32)):
    import soundfile as sf
    sys.path.insert(0, PROJECT_DIR)
    from qa_gate import WhisperVerifier

    wav_files = sorted(
        os.path.join(wav_dir, f) for f in os.listdir(wav_dir) if f.endswith(".wav")
    )
    if not wav_files:
        print(f"No WAVs found in {wav_dir} for Whisper batch ablation.")
        return []

    wavs = []
    sr = 24000
    for wf in wav_files:
        y, sr = sf.read(wf, dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        wavs.append(y)

    results = []
    verifier = WhisperVerifier(device=0)
    # warm load
    _ = verifier.transcribe_batch(wavs[:2], sr, batch_size=2)
    for bs in batch_sizes:
        t0 = time.monotonic()
        _ = verifier.transcribe_batch(wavs, sr, batch_size=bs)
        dt = time.monotonic() - t0
        results.append({"batch_size": bs, "wav_count": len(wavs), "time_s": round(dt, 2), "segs_per_sec": round(len(wavs) / dt, 2)})
        print(f"  Whisper GPU batch_size={bs}: {len(wavs)} wavs in {dt:.2f}s ({len(wavs)/dt:.2f} seg/s)")
    return results


# ---------------------------------------------------------------------------
# Parent orchestrator
# ---------------------------------------------------------------------------
def _execute_config(cfg, cooldown_s=20.0, cleanup_wavs=True):
    run_id = f"{datetime.now().strftime('%H%M%S')}_{cfg['name']}"
    run_dir = os.path.join(BENCH_ROOT, run_id)
    os.makedirs(run_dir, exist_ok=True)
    result_json = os.path.join(run_dir, "result.json")
    cfg_path = os.path.join(run_dir, "config.json")
    cfg = dict(cfg)
    cfg["run_dir"] = run_dir
    cfg["result_json"] = result_json
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    print(
        f"\n▶ [{cfg['name']}] suite={cfg['suite']} wl={cfg['workload']} model={cfg['model_type']} "
        f"mode={cfg['mode']} w={cfg['num_workers']} qa={cfg['qa_mode']} order={cfg.get('order_mode', 'interleaved')}"
    )

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

    mon = GpuTelemetryMonitor(interval_s=0.5)
    mon.start()
    try:
        proc = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--child-config", cfg_path],
            cwd=PROJECT_DIR,
            env=env,
        )
    finally:
        mon.stop()

    gpu_sum = mon.summary()
    if proc.returncode != 0 or not os.path.exists(result_json):
        res = {
            "name": cfg["name"],
            "suite": cfg["suite"],
            "status": f"CRASH(rc={proc.returncode})",
            **gpu_sum,
        }
        print(f"  ✗ FAILED (rc={proc.returncode})")
    else:
        with open(result_json, encoding="utf-8") as f:
            res = json.load(f)
        res.update(gpu_sum)
        print(
            f"  ✓ wall={res['wall_s']}s | RTF={res['rtf']}x | {res['chars_per_sec']} ch/s | "
            f"{res['segs_per_min']} seg/m | VRAM={res.get('vram_peak_gb', '?')}G | "
            f"GPU={res.get('gpu_util_avg_pct', '?')}% | P={res.get('power_avg_w', '?')}W | "
            f"T={res.get('temp_peak_c', '?')}C | clk={res.get('clock_avg_mhz', '?')}MHz | "
            f"QA={res['qa_pass_rate_pct']}% | w_used={res['workers_used']}"
        )

    if cleanup_wavs and os.path.isdir(run_dir):
        shutil.rmtree(os.path.join(run_dir, "seg_cache"), ignore_errors=True)
        out_w = os.path.join(run_dir, "output.wav")
        if os.path.exists(out_w):
            try:
                os.remove(out_w)
            except OSError:
                pass

    if cooldown_s > 0:
        _cooldown(target_temp_c=60.0, max_wait_s=cooldown_s)
    return res


def _build_configs(suite, project_dir, opt_workers, slice_count, pair):
    cfgs = []
    if suite in ("1", "all"):
        # Pure TTS scaling (no retries, no Whisper)
        for w in (1, 2, 3, 4, 5):
            cfgs.append({
                "name": f"s1_orig_bf16_w{w}_qaoff",
                "suite": "1_pure",
                "workload": "A",
                "model_type": "original",
                "mode": "turbo",
                "num_workers": w,
                "qa_mode": "off",
                "qa_max_retries": 1,
                "slice_count": slice_count,
                "project_dir": project_dir,
            })
        # Realistic E2E scaling (Whisper QA fast + retries=2)
        for w in (1, 2, 3, 4, 5):
            cfgs.append({
                "name": f"s1_orig_bf16_w{w}_qafast",
                "suite": "1_e2e",
                "workload": "A",
                "model_type": "original",
                "mode": "turbo",
                "num_workers": w,
                "qa_mode": "fast",
                "qa_max_retries": 2,
                "slice_count": slice_count,
                "project_dir": project_dir,
            })

    if suite in ("2", "all"):
        for mtype in ("original", "turbo"):
            for mode, tag in (("turbo", "bf16"), ("standard", "fp32")):
                for w in (1, opt_workers):
                    if mtype == "original" and mode == "turbo" and w in (1, opt_workers):
                        # Still allow explicit run if suite == "2", skip duplicate if "all"
                        if suite == "all":
                            continue
                    cfgs.append({
                        "name": f"s2_{mtype}_{tag}_w{w}",
                        "suite": "2_model",
                        "workload": "A",
                        "model_type": mtype,
                        "mode": mode,
                        "num_workers": w,
                        "qa_mode": "fast",
                        "qa_max_retries": 2,
                        "slice_count": slice_count,
                        "project_dir": project_dir,
                    })
        # Solo Uniform sanity check (Workload B)
        for w in (1, opt_workers):
            cfgs.append({
                "name": f"s2_solo_orig_bf16_w{w}",
                "suite": "2_solo",
                "workload": "B",
                "model_type": "original",
                "mode": "turbo",
                "num_workers": w,
                "qa_mode": "off",
                "qa_max_retries": 1,
                "slice_count": slice_count,
                "project_dir": project_dir,
            })

    if suite in ("3", "all"):
        for order_mode in ("interleaved", "lpt", "speaker"):
            cfgs.append({
                "name": f"s3_order_{order_mode}_w{opt_workers}",
                "suite": "3_order",
                "workload": "A",
                "model_type": "original",
                "mode": "turbo",
                "num_workers": opt_workers,
                "qa_mode": "off",
                "qa_max_retries": 1,
                "order_mode": order_mode,
                "slice_count": slice_count,
                "project_dir": project_dir,
            })

    if suite == "4":
        specs = [s.strip() for s in pair.split(",") if s.strip()]
        for sp in specs:
            mtype, mode, w_str = sp.split(":")
            w = int(w_str)
            cfgs.append({
                "name": f"s4_full_{mtype}_{mode}_w{w}",
                "suite": "4_full",
                "workload": "C",
                "model_type": mtype,
                "mode": mode,
                "num_workers": w,
                "qa_mode": "fast",
                "qa_max_retries": 2,
                "slice_count": 354,
                "project_dir": project_dir,
            })
    return cfgs


def _save_reports(results, out_prefix):
    os.makedirs(BENCH_ROOT, exist_ok=True)
    json_path = out_prefix + ".json"
    csv_path = out_prefix + ".csv"
    md_path = out_prefix + ".md"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    cols = [
        "name", "suite", "workload", "model_type", "mode", "requested_workers", "workers_used",
        "order_mode", "qa_mode", "wall_s", "total_load_s", "audio_s", "rtf", "chars_per_sec",
        "segs_per_min", "phase_a_s", "phase_b_whisper_s", "phase_b_retry_s", "phase_c_s",
        "vram_peak_gb", "peak_torch_alloc_gb", "gpu_util_avg_pct", "power_avg_w", "power_peak_w",
        "temp_peak_c", "clock_avg_mhz", "throttle_flags", "wddm_spillover_risk",
        "qa_pass_rate_pct", "wer_avg", "needs_review", "clipped", "status",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in results:
            w.writerow(r)

    # Compute baseline speedup per suite
    baselines = {}
    for r in results:
        if r.get("requested_workers") == 1 and r.get("wall_s"):
            baselines[r.get("suite")] = float(r["wall_s"])

    lines = [
        f"# Benchmark Results ({datetime.now().strftime('%Y-%m-%d %H:%M')})",
        "",
        "| Run | Suite | W (used) | Wall s | Load s | RTF | ch/s | seg/m | Speedup | Eff% | VRAM pk | GPU% | P avg/pk W | T pk °C | Clk MHz | QA% | Status |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in results:
        base = baselines.get(r.get("suite"))
        wall = r.get("wall_s") or 0
        w_used = r.get("workers_used") or 1
        sp = f"{base / wall:.2f}x" if (base and wall > 0) else "-"
        eff = f"{(base / wall) / w_used * 100:.0f}%" if (base and wall > 0 and w_used > 0) else "-"
        lines.append(
            f"| `{r.get('name','')}` | {r.get('suite','')} | {r.get('requested_workers','')}/{w_used} | "
            f"{r.get('wall_s','')} | {r.get('total_load_s','')} | {r.get('rtf','')} | "
            f"{r.get('chars_per_sec','')} | {r.get('segs_per_min','')} | {sp} | {eff} | "
            f"{r.get('vram_peak_gb','')}G | {r.get('gpu_util_avg_pct','')}% | "
            f"{r.get('power_avg_w','')}/{r.get('power_peak_w','')} | {r.get('temp_peak_c','')} | "
            f"{r.get('clock_avg_mhz','')} | {r.get('qa_pass_rate_pct','')}% | {r.get('status','')} |"
        )
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"\nSaved reports:\n  JSON: {json_path}\n  CSV:  {csv_path}\n  MD:   {md_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="1", choices=["1", "2", "3", "4", "all"])
    p.add_argument("--project", default=DEFAULT_PROJECT)
    p.add_argument("--opt-workers", type=int, default=3)
    p.add_argument("--slice-count", type=int, default=40)
    p.add_argument("--cooldown", type=float, default=20.0)
    p.add_argument("--allow-busy-gpu", action="store_true")
    p.add_argument("--pair", default="original:turbo:3,original:turbo:4")
    p.add_argument("--child-config", default=None)
    args = p.parse_args()

    if args.child_config:
        with open(args.child_config, encoding="utf-8") as f:
            cfg = json.load(f)
        _run_child(cfg)
        return

    _check_gpu_preflight(allow_busy=args.allow_busy_gpu)
    cfgs = _build_configs(args.suite, args.project, args.opt_workers, args.slice_count, args.pair)
    print(f"Planned {len(cfgs)} isolated benchmark runs for suite={args.suite}.")

    results = []
    for cfg in cfgs:
        results.append(_execute_config(cfg, cooldown_s=args.cooldown))

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    _save_reports(results, os.path.join(BENCH_ROOT, f"results_s{args.suite}_{ts}"))


if __name__ == "__main__":
    main()
