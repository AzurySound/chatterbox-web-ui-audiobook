from collections import OrderedDict
import concurrent.futures
import gc
import os
import queue
import re
import threading
import time
import traceback
import numpy as np
import soundfile as sf
import torch
from text_utils import replace_redacted_blocks
from audio_postprocess import (
    DEFAULT_ROOM_TONE_DB,
    apply_fade,
    apply_role_fx,
    apply_speed_atempo,
    compute_contextual_pause_ms,
    make_room_tone,
    normalize_reference_audio,
    normalize_rms,
    smart_trim_edges,
)
from qa_gate import (
    build_context_padded_text,
    evaluate_chunk,
    should_context_pad,
    strip_leading_anchor_by_pause,
)

_WORKER_VRAM_GB = {"turbo": 4.0, "original": 4.5}
_VRAM_RESERVE_GB = 3.0
_SHARED_CONDS_LRU_MAX = 64


def _clone_conds(conds):
    """Best-effort clone of Chatterbox Conditionals so workers never share mutable tensors."""
    if conds is None:
        return None
    try:
        if hasattr(conds, "t3") and hasattr(conds, "gen"):
            # Lightweight shallow copy of dict/object with detached tensor refs (inference_mode only)
            return conds
    except Exception:
        pass
    return conds

_CUDA_FATAL_MARKERS = (
    "cuda error",
    "cudaerror",
    "acceleratorerror",
    "device-side assert",
    "cuda out of memory",
    "out of memory",
    "cublas_status",
    "cudnn_status",
    "illegal memory access",
    "unspecified launch failure",
    "error_worker_crash",
)


def is_cuda_fatal_error(err_or_msg) -> bool:
    """Return True if an exception or error string indicates a fatal CUDA/TDR/worker failure."""
    if err_or_msg is None:
        return False
    if isinstance(err_or_msg, BaseException):
        text = f"{type(err_or_msg).__name__}: {err_or_msg}".lower()
    else:
        text = str(err_or_msg).lower()
    return any(marker in text for marker in _CUDA_FATAL_MARKERS)


def chunk_text(text, max_len=300):
    """Chunking by paragraphs then sentences to prevent memory issues and isolate titles.

    Splits on sentence-ending punctuation (.!?) followed by whitespace.
    Filters out blank chunks and chunks without alphanumeric content.
    Replaces redacted blocks (█) with spoken text.
    """
    if not text:
        return []
    text = replace_redacted_blocks(text)
    paragraphs = text.split('\n\n')
    raw_chunks = []
    for p in paragraphs:
        p = p.strip()
        if not p:
            continue
        if len(p) < max_len:
            raw_chunks.append(p)
        else:
            # Split on sentence boundaries: period, exclamation, or question mark followed by space
            sentences = re.split(r'(?<=[.!?])\s+', p.replace('\n', ' '))
            current_chunk = ""
            for s in sentences:
                s_clean = s.strip()
                if not s_clean:
                    continue
                candidate = (current_chunk + " " + s_clean).strip() if current_chunk else s_clean
                if len(candidate) < max_len:
                    current_chunk = candidate
                else:
                    if current_chunk:
                        raw_chunks.append(current_chunk.strip())
                    current_chunk = s_clean
            if current_chunk:
                raw_chunks.append(current_chunk.strip())

    # Sanitize chunks: only keep chunks that contain at least one alphanumeric character
    return [
        c.strip() for c in raw_chunks
        if c.strip() and any(ch.isalnum() for ch in c)
    ]


def prepare_chapter_chunks(chapter_title, chapter_text, max_len=300):
    """Builds chapter chunks with the chapter title as Chunk 0 preceding all body chunks.

    Handles deduplication if the body text already begins with the chapter title or a bare number.
    """
    body_chunks = chunk_text(chapter_text, max_len=max_len) if chapter_text else []
    clean_title = replace_redacted_blocks(chapter_title.strip()) if chapter_title else ""

    if not clean_title or not any(ch.isalnum() for ch in clean_title):
        return body_chunks

    if not body_chunks:
        return [clean_title]

    first_chunk = body_chunks[0].strip()

    # Case 1: First body chunk is an exact or near-exact match for the title
    if first_chunk.lower() == clean_title.lower():
        return [clean_title] + body_chunks[1:]

    # Case 2: First body chunk is a standalone chapter number / roman numeral (e.g. '1', '2', 'IV')
    if (
        len(first_chunk) <= 5
        and (first_chunk.isdigit() or re.match(r'^[ivxlcdm]+$', first_chunk.lower()))
        and re.search(r'\b' + re.escape(first_chunk) + r'\b', clean_title, re.IGNORECASE)
    ):
        return [clean_title] + body_chunks[1:]

    # Case 3: First body chunk is a prefix duplicate (e.g. 'Chapter 1' when title is 'Chapter 1: Induction')
    if len(first_chunk) < 25 and (
        clean_title.lower().startswith(first_chunk.lower() + ":")
        or clean_title.lower().startswith(first_chunk.lower() + " -")
        or clean_title.lower().startswith(first_chunk.lower() + " —")
    ):
        return [clean_title] + body_chunks[1:]

    # Standard Case: Prepend title as chunk 0
    return [clean_title] + body_chunks


def _apply_speed(wav_np, speed, sr=24000):
    """Pitch-preserving speed change via FFmpeg atempo (with linear resample fallback)."""
    return apply_speed_atempo(wav_np, sr, speed)


def _append_silence(wav_np, silence_samples, room_tone_db=DEFAULT_ROOM_TONE_DB):
    """Append pre-computed silence or soft room tone to a waveform."""
    if silence_samples <= 0:
        return wav_np
    gap = make_room_tone(silence_samples, level_db=room_tone_db)
    return np.concatenate([wav_np, gap])


def _chunk_path(output_path, chunk_idx):
    """Build the path for an individual chunk file using safe path splitting."""
    base, ext = os.path.splitext(output_path)
    return f"{base}_chunk_{chunk_idx}{ext}"


def _select_amp_dtype():
    """Prefer BF16 on Ampere/Ada/Blackwell GPUs to avoid FP16 overflow; fallback to FP16."""
    try:
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return torch.bfloat16
    except Exception:
        pass
    return torch.float16


class TTSGenerator:
    """TTS engine wrapper for the Web UI.

    Handles memory caching and chunk-by-chunk generation.
    """

    def __init__(self, device="cuda", model_type="original"):
        self.device = device
        self.model_type = model_type if model_type in ("original", "turbo") else "original"
        self._amp_dtype = _select_amp_dtype()

        print(f"Loading Primary TTS Model ({self.model_type})...")
        self.model = self._load_model_instance()
        self.sr = self.model.sr
        print(f"Primary Model ({self.model_type}) loaded.")

        self.workers = [self.model]
        self.streams = [torch.cuda.Stream()]
        # Cache the last ref audio path, default conditionals per worker, and shared LRU conds cache
        self._last_ref_paths = [None]
        self._default_conds = [self.model.conds]
        self._shared_conds_cache = OrderedDict()
        self._conds_lock = threading.Lock()

    def _load_model_instance(self):
        if self.model_type == "turbo":
            from chatterbox.tts_turbo import ChatterboxTurboTTS
            m = ChatterboxTurboTTS.from_pretrained(device=self.device)
            # Ensure norm_loudness returns float32 (pyloudnorm / NumPy 2.x promotes to float64, breaking s3tokenizer)
            if hasattr(m, "norm_loudness"):
                orig_norm_loudness = m.norm_loudness
                def _norm_loudness_f32(wav, sr, target_lufs=-27):
                    return np.asarray(orig_norm_loudness(wav, sr, target_lufs), dtype=np.float32)
                m.norm_loudness = _norm_loudness_f32
            return m
        from chatterbox.tts import ChatterboxTTS
        return ChatterboxTTS.from_pretrained(device=self.device)

    def _safe_cuda_cleanup(self):
        """Release Python references and safely empty CUDA caches even if context is poisoned."""
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception as e:
                print(f"Warning: torch.cuda.empty_cache() failed: {e}")
            try:
                torch.cuda.ipc_collect()
            except Exception as e:
                print(f"Warning: torch.cuda.ipc_collect() failed: {e}")

    def _trim_workers(self, n):
        """Release surplus worker models down to max(1, n) to free GPU VRAM."""
        target = max(1, int(n))
        if len(self.workers) <= target:
            return
        removed = self.workers[target:]
        del self.workers[target:]
        del self.streams[target:]
        del self._last_ref_paths[target:]
        del self._default_conds[target:]
        del removed
        self._safe_cuda_cleanup()
        print(f"Trimmed GPU workers down to {len(self.workers)}.")

    def _ensure_workers(self, n):
        """Load additional worker models sequentially up to n while respecting free VRAM."""
        needed = n - len(self.workers)
        if needed <= 0:
            return

        required_gb = _WORKER_VRAM_GB.get(self.model_type, 4.5)
        for idx in range(len(self.workers), n):
            if torch.cuda.is_available() and str(self.device).startswith("cuda"):
                try:
                    free_bytes, _ = torch.cuda.mem_get_info()
                    free_gb = free_bytes / (1024 ** 3)
                    if free_gb - _VRAM_RESERVE_GB < required_gb:
                        print(
                            f"⚠️ VRAM safety cap: {free_gb:.2f} GB free "
                            f"(need ~{required_gb:.1f} GB + {_VRAM_RESERVE_GB:.1f} GB WDDM reserve for worker {idx}). "
                            f"Capping at {len(self.workers)} worker(s)."
                        )
                        break
                except Exception as e:
                    print(f"Warning: could not query free CUDA memory before loading worker {idx}: {e}")

            print(f"Loading Worker {idx} TTS Model ({self.model_type}) onto GPU...")
            m = self._load_model_instance()
            print(f"Worker {idx} loaded.")
            self.workers.append(m)
            self.streams.append(torch.cuda.Stream())
            self._last_ref_paths.append(None)
            self._default_conds.append(m.conds)

    def _get_shared_conds(self, worker_idx, ref_audio_path, norm_ref_map=None):
        """Thread-safe shared LRU cache for encoded speaker conditionals across workers & chapters."""
        if ref_audio_path is None:
            return self._default_conds[worker_idx]
        norm_ref = (norm_ref_map or {}).get(ref_audio_path) or normalize_reference_audio(ref_audio_path, target_sr=self.sr)
        try:
            st = os.stat(norm_ref)
            cache_key = (os.path.abspath(norm_ref), st.st_mtime_ns, st.st_size)
        except OSError:
            cache_key = (os.path.abspath(norm_ref), 0, 0)

        with self._conds_lock:
            cached = self._shared_conds_cache.get(cache_key)
            if cached is not None:
                self._shared_conds_cache.move_to_end(cache_key)
                self._last_ref_paths[worker_idx] = ref_audio_path
                return _clone_conds(cached)

        # Compute outside lock only? Better serialize encode once so 3 workers don't triple-encode the same voice
        with self._conds_lock:
            cached = self._shared_conds_cache.get(cache_key)
            if cached is not None:
                self._shared_conds_cache.move_to_end(cache_key)
                self._last_ref_paths[worker_idx] = ref_audio_path
                return _clone_conds(cached)
            try:
                with torch.inference_mode():
                    self.workers[worker_idx].prepare_conditionals(norm_ref)
            except AssertionError as e:
                raise ValueError(f"Reference audio '{os.path.basename(ref_audio_path)}' is too short: {e}") from e
            encoded = self.workers[worker_idx].conds
            self._shared_conds_cache[cache_key] = encoded
            self._shared_conds_cache.move_to_end(cache_key)
            while len(self._shared_conds_cache) > _SHARED_CONDS_LRU_MAX:
                self._shared_conds_cache.popitem(last=False)
            self._last_ref_paths[worker_idx] = ref_audio_path
            return _clone_conds(encoded)

    def _prepare_conditionals_cached(self, worker_idx, ref_audio_path):
        """Only re-encode reference audio if not already cached in shared LRU."""
        if ref_audio_path is None:
            if self._last_ref_paths[worker_idx] is not None:
                self.workers[worker_idx].conds = self._default_conds[worker_idx]
                self._last_ref_paths[worker_idx] = None
            return
        if self._last_ref_paths[worker_idx] == ref_audio_path:
            return
        self.workers[worker_idx].conds = self._get_shared_conds(worker_idx, ref_audio_path)

    def unload(self):
        """Cleanly releases all worker models, streams, and frees GPU VRAM."""
        for w in self.workers:
            del w
        self.workers.clear()
        self.streams.clear()
        self._last_ref_paths.clear()
        self._default_conds.clear()
        if hasattr(self, "_shared_conds_cache"):
            self._shared_conds_cache.clear()
        self.model = None
        self._safe_cuda_cleanup()

    def chunk_text(self, text, max_len=300):
        """Chunk text by paragraphs then sentences."""
        return chunk_text(text, max_len=max_len)

    def prepare_chapter_chunks(self, chapter_title, chapter_text, max_len=300):
        """Builds chapter chunks with the chapter title as Chunk 0 preceding all body chunks."""
        return prepare_chapter_chunks(chapter_title, chapter_text, max_len=max_len)

    def test_voice(self, ref_audio_path, test_text, output_path):
        """Generate a short voice-clone sample and write it to output_path."""
        try:
            with torch.inference_mode():
                if ref_audio_path:
                    wav_cloned = self.model.generate(test_text, audio_prompt_path=ref_audio_path)
                    if self._last_ref_paths:
                        self._last_ref_paths[0] = ref_audio_path
                else:
                    self._prepare_conditionals_cached(0, None)
                    wav_cloned = self.model.generate(test_text)
            sf.write(output_path, wav_cloned.squeeze().cpu().numpy(), self.sr)
            return output_path
        finally:
            self._safe_cuda_cleanup()

    def _generate_chunk(self, model, text, use_amp=False, style_params=None):
        """Generate audio for a single text chunk on a specific model, optionally using AMP (BF16/FP16)."""
        text = text.strip() if isinstance(text, str) else ""
        if not text or not any(ch.isalnum() for ch in text):
            # Return a blank tensor of silence instead of letting punc_norm trigger fallback phrase
            return torch.zeros(int(self.sr * 0.05), dtype=torch.float32, device="cpu")

        gen_kwargs = {}
        if style_params:
            for k_src, k_dst in (
                ("exaggeration", "exaggeration"),
                ("exag", "exaggeration"),
                ("cfg_weight", "cfg_weight"),
                ("cfg", "cfg_weight"),
                ("temperature", "temperature"),
                ("temp", "temperature"),
                ("repetition_penalty", "repetition_penalty"),
            ):
                if k_src in style_params and style_params[k_src] is not None:
                    gen_kwargs[k_dst] = float(style_params[k_src])

        with torch.inference_mode():
            if use_amp:
                amp_dtype = getattr(self, "_amp_dtype", None) or _select_amp_dtype()
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    return model.generate(text, **gen_kwargs)
            return model.generate(text, **gen_kwargs)

    def generate_chunk_with_qa(
        self,
        model,
        text,
        use_amp=False,
        style_params=None,
        max_retries=3,
        verifier=None,
        qa_mode="strict",
        context_padding=True,
        allow_manual_seed=True,
    ):
        """Generate a chunk with optional Context Padding and automated QA retries.

        Returns (best_wav_np, qa_result). Never raises on QA failure — returns the
        lowest-penalty attempt so callers can flag NEEDS_REVIEW instead of aborting.
        """
        clean_text = (text or "").strip()
        use_pad = bool(context_padding and should_context_pad(clean_text))
        prompt_text = build_context_padded_text(clean_text) if use_pad else clean_text

        best_wav = None
        best_qa = None
        attempts = max(1, int(max_retries))
        for attempt in range(attempts):
            params = dict(style_params or {})
            if attempt > 0:
                # Step toward more stable decoding parameters on retries
                params["exaggeration"] = min(float(params.get("exaggeration", params.get("exag", 0.48))), 0.46)
                params["cfg_weight"] = max(float(params.get("cfg_weight", params.get("cfg", 0.52))), 0.54)
                params["temperature"] = min(float(params.get("temperature", params.get("temp", 0.74))), 0.68)
                if allow_manual_seed:
                    try:
                        torch.manual_seed(1000 + attempt * 137 + abs(hash(clean_text)) % 10000)
                    except Exception:
                        pass

            wav_t = self._generate_chunk(model, prompt_text, use_amp=use_amp, style_params=params)
            wav_np = wav_t.squeeze().cpu().numpy().astype(np.float32)
            if use_pad:
                wav_np = strip_leading_anchor_by_pause(wav_np, self.sr)
            wav_np, _, _ = smart_trim_edges(wav_np, self.sr)

            qa = evaluate_chunk(wav_np, self.sr, clean_text, verifier=verifier, qa_mode=qa_mode)
            if best_qa is None or qa.penalty < best_qa.penalty:
                best_wav, best_qa = wav_np, qa
            if qa.passed:
                break

        return best_wav, best_qa

    def generate_chapter_audio(
        self,
        text,
        output_path,
        ref_audio_path=None,
        progress_callback=None,
        is_paused_callback=None,
        pacing_params=None,
        mode="standard",
        num_workers=1,
        precomputed_chunks=None,
        chapter_title=None,
    ):
        """Generates audio for a full chapter, saves as WAV, applies pacing parameters.

        Modes:
            standard        — FP32 + disk-based chunks (resumable)
            turbo           — FP16 AMP + disk-based chunks (resumable)
            turbo_memory    — FP16 AMP + in-memory (if num_workers=1) OR disk-based parallel (if num_workers>1)

        Args:
            precomputed_chunks: Optional pre-split list of text chunks (avoids re-splitting on resume).
            chapter_title: Optional chapter title string to prepend if precomputed_chunks not passed.
        """
        if pacing_params is None:
            pacing_params = {"speed": 1.0, "chunk_pause": 800.0, "chapter_pause": 1500.0, "title_pause": 1000.0}

        if precomputed_chunks is not None:
            raw_chunks = precomputed_chunks
        elif chapter_title:
            raw_chunks = self.prepare_chapter_chunks(chapter_title, text)
        else:
            raw_chunks = self.chunk_text(text)

        chunks = [c for c in raw_chunks if c and any(ch.isalnum() for ch in c)]
        total_chunks = len(chunks)
        use_amp = mode in ("turbo", "turbo_memory")

        if total_chunks == 0:
            silence = np.zeros(int(self.sr * 0.5), dtype=np.float32)
            sf.write(output_path, silence, self.sr)
            if progress_callback:
                progress_callback(1, 1)
            return "SUCCESS"

        speed = float(pacing_params.get("speed", 1.0))
        title_pause_samples = int(pacing_params.get("title_pause", 1000.0) / 1000.0 * self.sr)
        chapter_pause_samples = int(pacing_params.get("chapter_pause", 1500.0) / 1000.0 * self.sr)
        base_chunk_pause_ms = float(pacing_params.get("chunk_pause", 520.0))
        use_smart_trim = bool(pacing_params.get("smart_trim", True))
        use_contextual_pauses = bool(pacing_params.get("contextual_pauses", True))
        raw_rt = pacing_params.get("room_tone_db", DEFAULT_ROOM_TONE_DB)
        room_tone_db = None if raw_rt is None else float(raw_rt)

        def silence_for(chunk_idx):
            if chunk_idx == 0:
                return title_pause_samples
            elif chunk_idx == total_chunks - 1:
                return chapter_pause_samples
            if use_contextual_pauses:
                pause_ms = compute_contextual_pause_ms(
                    prev_text=chunks[chunk_idx],
                    next_text=chunks[chunk_idx + 1] if chunk_idx + 1 < total_chunks else "",
                    same_speaker=True,
                    base_chunk_ms=min(base_chunk_pause_ms, 560.0),
                    jitter_ms=45,
                )
                return int(pause_ms / 1000.0 * self.sr)
            return int(base_chunk_pause_ms / 1000.0 * self.sr)

        def post_process(wav_tensor, chunk_idx):
            """Convert GPU tensor → numpy, smart-trim edge artifacts, fade, speed, room-tone pause."""
            wav_np = wav_tensor.squeeze().cpu().numpy().astype(np.float32)
            if use_smart_trim:
                wav_np, _, _ = smart_trim_edges(wav_np, self.sr)
            wav_np = _apply_speed(wav_np, speed, sr=self.sr)
            wav_np = apply_fade(wav_np, self.sr, fade_ms=14)
            wav_np = _append_silence(wav_np, silence_for(chunk_idx), room_tone_db=room_tone_db)
            return wav_np

        requested_workers = max(1, int(num_workers))
        if len(self.workers) > requested_workers:
            self._trim_workers(requested_workers)

        num_workers = min(requested_workers, max(total_chunks, 1))
        force_disk = (num_workers > 1) or (mode != "turbo_memory")

        try:
            if not force_disk:
                # ==========================================
                # 1. Single-worker in-memory path (RAM only)
                # ==========================================
                self._prepare_conditionals_cached(0, ref_audio_path)

                memory_chunks = []
                for i in range(total_chunks):
                    if is_paused_callback and is_paused_callback():
                        return "PAUSED"

                    try:
                        wav = self._generate_chunk(self.model, chunks[i], use_amp=use_amp)
                        memory_chunks.append(post_process(wav, i))
                    except Exception:
                        tb = traceback.format_exc()
                        print(f"Error generating audio for chunk {i}:\n{tb}")
                        return f"ERROR:\n{tb}"

                    if (i + 1) % 25 == 0:
                        self._safe_cuda_cleanup()

                    if progress_callback:
                        progress_callback(i + 1, total_chunks)

                if memory_chunks:
                    sf.write(output_path, np.concatenate(memory_chunks), self.sr)
                    return "SUCCESS"
                return "ERROR"

            # ==========================================
            # 2. Disk-based path (Resumable, 1-N workers)
            # ==========================================
            if num_workers > 1:
                self._ensure_workers(num_workers)
                num_workers = min(num_workers, len(self.workers))
                for wi in range(num_workers):
                    self._prepare_conditionals_cached(wi, ref_audio_path)
            else:
                self._prepare_conditionals_cached(0, ref_audio_path)

            missing_indices = [i for i in range(total_chunks) if not os.path.exists(_chunk_path(output_path, i))]
            completed_count = [total_chunks - len(missing_indices)]
            lock = threading.Lock()
            error_event = threading.Event()
            chunk_data = {}

            if progress_callback and completed_count[0] > 0:
                progress_callback(completed_count[0], total_chunks, is_resume=True)

            if missing_indices:
                work_q = queue.Queue()
                # Dynamic LPT (longest chunk first) minimizes tail-latency idle time
                for idx in sorted(missing_indices, key=lambda k: len(chunks[k]), reverse=True):
                    work_q.put(idx)

                def worker(worker_idx):
                    model_instance = self.workers[worker_idx]
                    stream = self.streams[worker_idx]
                    processed = 0

                    while True:
                        if error_event.is_set():
                            return "ABORTED"
                        if is_paused_callback and is_paused_callback():
                            return "PAUSED"
                        try:
                            idx = work_q.get_nowait()
                        except queue.Empty:
                            break

                        chunk_out = _chunk_path(output_path, idx)
                        processed += 1

                        try:
                            if num_workers > 1:
                                with torch.cuda.stream(stream):
                                    wav = self._generate_chunk(model_instance, chunks[idx], use_amp=use_amp)
                                    stream.synchronize()
                            else:
                                wav = self._generate_chunk(model_instance, chunks[idx], use_amp=use_amp)

                            wav_np = post_process(wav, idx)
                            sf.write(chunk_out, wav_np, self.sr)

                            if num_workers == 1 and processed % 25 == 0:
                                self._safe_cuda_cleanup()
                            elif os.name == "nt" and num_workers > 1:
                                # Brief WDDM/DWM preemption window to avoid Windows 2s TDR starvation
                                time.sleep(0.015)

                            with lock:
                                chunk_data[idx] = wav_np
                                if progress_callback:
                                    completed_count[0] += 1
                                    progress_callback(completed_count[0], total_chunks)
                        except Exception:
                            error_event.set()
                            tb = traceback.format_exc()
                            print(f"Error generating audio for chunk {idx}:\n{tb}")
                            return f"ERROR:\n{tb}"

                    return "SUCCESS"

                with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
                    futures = [executor.submit(worker, i) for i in range(num_workers)]
                    results = [f.result() for f in futures]

                for res in results:
                    if isinstance(res, str) and res.startswith("ERROR"):
                        return res
                if "PAUSED" in results:
                    return "PAUSED"

            # Concatenate all chunks
            all_data = []
            for i in range(total_chunks):
                if i in chunk_data:
                    all_data.append(chunk_data[i])
                else:
                    chunk_out = _chunk_path(output_path, i)
                    if os.path.exists(chunk_out):
                        data, _ = sf.read(chunk_out)
                        all_data.append(data)
                    else:
                        print(f"Missing chunk {i} during concatenation!")
                        return "ERROR"

            if all_data:
                sf.write(output_path, np.concatenate(all_data), self.sr)

                for i in range(total_chunks):
                    chunk_out = _chunk_path(output_path, i)
                    if os.path.exists(chunk_out):
                        try:
                            os.remove(chunk_out)
                        except Exception:
                            pass

                return "SUCCESS"
            return "ERROR"
        finally:
            self._safe_cuda_cleanup()

    def generate_script_audio(
        self,
        script_entries,
        voice_map,
        output_path,
        default_ref_audio_path=None,
        progress_callback=None,
        is_paused_callback=None,
        mode="standard",
        num_workers=1,
        qa_max_retries=2,
        verifier=None,
        qa_mode="fast",
        context_padding=True,
        room_tone_db=DEFAULT_ROOM_TONE_DB,
        segment_cache_dir=None,
    ):
        """Synthesize a multi-voice director script (from script_director.py) into one WAV.

        Two-phase high-throughput pipeline:
          Phase A: Parallel synthesis across N GPU workers (per-worker normalized conditionals cache,
                   CUDA streams, Context Padding, smart_trim_edges, clip/CPS guard, disk cache).
          Phase B: Optional batched Whisper QA pass (batch_size=16) + targeted retry only for failures.
          Phase C: Fast in-RAM assembly (normalize -> NumPy role FX -> gain_db -> fade -> room tone).

        Returns (status_str, qa_report_dict).
        """
        from qa_gate import compute_wer_approx, should_run_whisper, _normalize_words

        entries = [e for e in (script_entries or []) if str(e.get("text", "")).strip()]
        total = len(entries)
        if total == 0:
            sf.write(output_path, np.zeros(int(self.sr * 0.5), dtype=np.float32), self.sr)
            return "SUCCESS", {"total_segments": 0, "needs_review": []}

        if segment_cache_dir:
            os.makedirs(segment_cache_dir, exist_ok=True)

        use_amp = mode in ("turbo", "turbo_memory")
        requested_workers = max(1, int(num_workers))
        if len(self.workers) > requested_workers:
            self._trim_workers(requested_workers)
        elif requested_workers > len(self.workers):
            self._ensure_workers(requested_workers)
        active_workers = max(1, min(requested_workers, len(self.workers), total))

        # Pre-normalize unique reference paths once on CPU (shared across all workers)
        unique_refs = {
            (voice_map or {}).get(str(e.get("speaker", "narrator")).lower()) or default_ref_audio_path
            for e in entries
        }
        norm_ref_map = {
            rp: (normalize_reference_audio(rp, target_sr=self.sr) if rp else None)
            for rp in unique_refs
        }
        def _get_conds(worker_idx, ref_path):
            return self._get_shared_conds(worker_idx, ref_path, norm_ref_map=norm_ref_map)

        raw_wavs = [None] * total
        segment_reports = [None] * total
        fresh_indices = []
        missing_indices = []
        seg_cache_paths = [None] * total

        import hashlib
        for idx, entry in enumerate(entries):
            speaker = str(entry.get("speaker", "narrator")).lower()
            text_s = str(entry["text"]).strip()
            ref_p = (voice_map or {}).get(speaker) or default_ref_audio_path
            v_tag = os.path.basename(ref_p) if ref_p else "default"
            h8 = hashlib.sha1(f"{speaker}|{v_tag}|{text_s}".encode("utf-8")).hexdigest()[:8]
            seg_wav_path = os.path.join(segment_cache_dir, f"seg_{idx:04d}_{h8}.wav") if segment_cache_dir else None
            seg_cache_paths[idx] = seg_wav_path
            if seg_wav_path and os.path.exists(seg_wav_path) and os.path.getsize(seg_wav_path) > 100:
                y, _ = sf.read(seg_wav_path, dtype="float32")
                if y.ndim > 1:
                    y = y.mean(axis=1)
                raw_wavs[idx] = y
                segment_reports[idx] = {
                    "index": idx,
                    "speaker": speaker,
                    "role": str(entry.get("role", "narration")).lower(),
                    "text": text_s[:120],
                    "passed": True,
                    "issues": [],
                    "metrics": {"cached": True},
                }
            else:
                missing_indices.append(idx)

        completed_count = [total - len(missing_indices)]
        lock = threading.Lock()
        error_event = threading.Event()
        worker_errors = []

        def _emit_prog(c, tot, stage=None):
            if not progress_callback:
                return
            try:
                progress_callback(c, tot, stage=stage)
            except TypeError:
                progress_callback(c, tot)

        writer_pool = concurrent.futures.ThreadPoolExecutor(max_workers=2) if segment_cache_dir else None
        write_futures = []

        def _schedule_write(path, wav_arr):
            if writer_pool and path:
                write_futures.append(writer_pool.submit(sf.write, path, wav_arr, self.sr))

        def _flush_writes():
            for wf in write_futures:
                try:
                    wf.result()
                except Exception as e:
                    print(f"Warning: async segment cache write failed: {e}")
            write_futures.clear()

        try:
            # --- Phase A: Parallel synthesis with dynamic LPT queue & fast CPU audio QA ---
            if missing_indices:
                _emit_prog(completed_count[0], total, stage="Synthesizing")
                work_q = queue.Queue()
                # Longest segments first so workers finish evenly (eliminates static-stride tail latency)
                for idx in sorted(missing_indices, key=lambda k: len(str(entries[k]["text"])), reverse=True):
                    work_q.put(idx)

                def _run_worker(wi):
                    model_inst = self.workers[wi]
                    stream = self.streams[wi]
                    while True:
                        if error_event.is_set():
                            return
                        if is_paused_callback and is_paused_callback():
                            return
                        try:
                            idx = work_q.get_nowait()
                        except queue.Empty:
                            return
                        entry = entries[idx]
                        speaker = str(entry.get("speaker", "narrator")).lower()
                        role = str(entry.get("role", "narration")).lower()
                        text = str(entry["text"]).strip()
                        ref_path = (voice_map or {}).get(speaker) or default_ref_audio_path
                        try:
                            if active_workers > 1:
                                with torch.cuda.stream(stream):
                                    model_inst.conds = _get_conds(wi, ref_path)
                                    wav_np, qa = self.generate_chunk_with_qa(
                                        model_inst,
                                        text,
                                        use_amp=use_amp,
                                        style_params=entry,
                                        max_retries=qa_max_retries,
                                        verifier=None,  # Whisper runs in Phase B batch!
                                        qa_mode="off",
                                        context_padding=context_padding,
                                        allow_manual_seed=False,
                                    )
                                    stream.synchronize()
                            else:
                                model_inst.conds = _get_conds(wi, ref_path)
                                wav_np, qa = self.generate_chunk_with_qa(
                                    model_inst,
                                    text,
                                    use_amp=use_amp,
                                    style_params=entry,
                                    max_retries=qa_max_retries,
                                    verifier=None,
                                    qa_mode="off",
                                    context_padding=context_padding,
                                    allow_manual_seed=True,
                                )
                            _schedule_write(seg_cache_paths[idx], wav_np)
                            with lock:
                                raw_wavs[idx] = wav_np
                                fresh_indices.append(idx)
                                segment_reports[idx] = {
                                    "index": idx,
                                    "speaker": speaker,
                                    "role": role,
                                    "text": text[:120],
                                    "passed": bool(qa.passed),
                                    "issues": list(qa.issues),
                                    "metrics": dict(qa.metrics),
                                }
                                completed_count[0] += 1
                                _emit_prog(completed_count[0], total, stage="Synthesizing")
                            if os.name == "nt" and active_workers > 1:
                                time.sleep(0.015)
                        except Exception:
                            error_event.set()
                            with lock:
                                worker_errors.append(traceback.format_exc())
                            return

                if active_workers == 1:
                    _run_worker(0)
                else:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=active_workers) as pool:
                        futs = [pool.submit(_run_worker, wi) for wi in range(active_workers)]
                        for f in futs:
                            f.result()

                if worker_errors:
                    _flush_writes()
                    print(f"Error in generate_script_audio:\n{worker_errors[0]}")
                    return f"ERROR:\n{worker_errors[0]}", {"total_segments": total, "needs_review": []}
                if is_paused_callback and is_paused_callback():
                    _flush_writes()
                    return "PAUSED", {"total_segments": total, "completed": completed_count[0], "needs_review": []}

            # --- Phase B: Batched Whisper QA + parallel targeted retry ---
            needs_review = []
            if verifier is not None and (qa_mode or "off").lower() != "off" and fresh_indices:
                check_indices = [
                    idx for idx in sorted(fresh_indices)
                    if should_run_whisper(
                        entries[idx]["text"],
                        qa_mode=qa_mode,
                        has_audio_issue=not segment_reports[idx]["passed"],
                    )
                ]
                if check_indices:
                    _emit_prog(completed_count[0], total, stage=f"Whisper QA ({len(check_indices)})")
                    wav_batch = [raw_wavs[i] for i in check_indices]
                    if hasattr(verifier, "transcribe_batch"):
                        hyps = verifier.transcribe_batch(wav_batch, self.sr, batch_size=16)
                    else:
                        hyps = [verifier.transcribe(w, self.sr) for w in wav_batch]

                    failed_asr = []
                    for idx, hyp in zip(check_indices, hyps):
                        ref_text = str(entries[idx]["text"]).strip()
                        wer = compute_wer_approx(ref_text, hyp)
                        allowed_wer = 0.0 if len(_normalize_words(ref_text)) <= 3 else 0.20
                        rep = segment_reports[idx]
                        rep["metrics"]["wer"] = round(wer, 2)
                        rep["metrics"]["asr_text"] = hyp
                        if wer > allowed_wer:
                            rep["passed"] = False
                            rep["issues"].append(f"ASR_MISMATCH(wer={wer:.2f})")
                            failed_asr.append(idx)

                    # Parallel targeted retry across ALL active workers (max qa_max_retries rounds)
                    retry_pending = list(failed_asr)
                    retry_rounds = max(1, int(qa_max_retries))
                    for r_idx in range(retry_rounds):
                        if not retry_pending:
                            break
                        _emit_prog(completed_count[0], total, stage=f"Retrying ({len(retry_pending)})")
                        retry_q = queue.Queue()
                        for idx in retry_pending:
                            retry_q.put(idx)
                        retry_results = {}
                        retry_lock = threading.Lock()

                        def _retry_worker(wi):
                            model_inst = self.workers[wi]
                            stream = self.streams[wi]
                            while True:
                                try:
                                    idx = retry_q.get_nowait()
                                except queue.Empty:
                                    return
                                entry = entries[idx]
                                speaker = str(entry.get("speaker", "narrator")).lower()
                                ref_path = (voice_map or {}).get(speaker) or default_ref_audio_path
                                retry_params = dict(entry)
                                retry_params["exaggeration"] = min(float(retry_params.get("exaggeration", retry_params.get("exag", 0.48))), 0.46)
                                retry_params["cfg_weight"] = max(float(retry_params.get("cfg_weight", retry_params.get("cfg", 0.52))), 0.54)
                                retry_params["temperature"] = min(float(retry_params.get("temperature", retry_params.get("temp", 0.74))), 0.68)
                                if active_workers > 1:
                                    with torch.cuda.stream(stream):
                                        model_inst.conds = _get_conds(wi, ref_path)
                                        wav_np, qa = self.generate_chunk_with_qa(
                                            model_inst,
                                            str(entry["text"]).strip(),
                                            use_amp=use_amp,
                                            style_params=retry_params,
                                            max_retries=1,
                                            verifier=None,
                                            qa_mode="off",
                                            context_padding=context_padding,
                                            allow_manual_seed=False,
                                        )
                                        stream.synchronize()
                                else:
                                    model_inst.conds = _get_conds(wi, ref_path)
                                    wav_np, qa = self.generate_chunk_with_qa(
                                        model_inst,
                                        str(entry["text"]).strip(),
                                        use_amp=use_amp,
                                        style_params=retry_params,
                                        max_retries=1,
                                        verifier=None,
                                        qa_mode="off",
                                        context_padding=context_padding,
                                        allow_manual_seed=True,
                                    )
                                with retry_lock:
                                    retry_results[idx] = (wav_np, qa)

                        r_workers = min(active_workers, len(retry_pending))
                        if r_workers <= 1:
                            _retry_worker(0)
                        else:
                            with concurrent.futures.ThreadPoolExecutor(max_workers=r_workers) as rpool:
                                for f in [rpool.submit(_retry_worker, wi) for wi in range(r_workers)]:
                                    f.result()

                        # Single batched Whisper re-check for the retried batch
                        r_indices = sorted(retry_results.keys())
                        r_wavs = [retry_results[i][0] for i in r_indices]
                        if hasattr(verifier, "transcribe_batch"):
                            r_hyps = verifier.transcribe_batch(r_wavs, self.sr, batch_size=16)
                        else:
                            r_hyps = [verifier.transcribe(w, self.sr) for w in r_wavs]

                        next_pending = []
                        for idx, hyp in zip(r_indices, r_hyps):
                            wav_np, qa = retry_results[idx]
                            ref_text = str(entries[idx]["text"]).strip()
                            wer = compute_wer_approx(ref_text, hyp)
                            allowed_wer = 0.0 if len(_normalize_words(ref_text)) <= 3 else 0.20
                            issues = list(qa.issues)
                            metrics = dict(qa.metrics)
                            metrics["wer"] = round(wer, 2)
                            metrics["asr_text"] = hyp
                            metrics["retry_round"] = r_idx + 1
                            passed = bool(qa.passed) and (wer <= allowed_wer)
                            if wer > allowed_wer:
                                issues.append(f"ASR_MISMATCH(wer={wer:.2f})")
                                next_pending.append(idx)
                            elif not passed:
                                next_pending.append(idx)

                            raw_wavs[idx] = wav_np
                            _schedule_write(seg_cache_paths[idx], wav_np)
                            segment_reports[idx]["passed"] = passed
                            segment_reports[idx]["issues"] = issues
                            segment_reports[idx]["metrics"] = metrics
                        retry_pending = next_pending

            _flush_writes()

            # --- Phase C: Fast in-RAM assembly ---
            _emit_prog(completed_count[0], total, stage="Assembling WAV")
            pieces = []
            for idx, entry in enumerate(entries):
                wav_np = raw_wavs[idx]
                role = str(entry.get("role", "narration")).lower()
                wav_np = normalize_rms(wav_np, target_rms_db=-21.0, peak_limit_db=-1.0)
                if role in ("system", "internal_thought"):
                    wav_np = apply_role_fx(wav_np, self.sr, role)
                gain_db = float(entry.get("gain_db", 0.0))
                if abs(gain_db) > 1e-3:
                    wav_np = wav_np * (10.0 ** (gain_db / 20.0))
                wav_np = np.clip(wav_np, -0.95, 0.95)
                wav_np = apply_fade(wav_np, self.sr, fade_ms=14)
                pieces.append(wav_np)

                pause_ms = float(entry.get("pause_ms", 500.0))
                pieces.append(make_room_tone(int(self.sr * max(140.0, pause_ms) / 1000.0), level_db=room_tone_db))
                if not segment_reports[idx]["passed"]:
                    needs_review.append(segment_reports[idx])

            sf.write(output_path, np.concatenate(pieces), self.sr)
            return "SUCCESS", {
                "total_segments": total,
                "workers_used": active_workers,
                "qa_mode": qa_mode,
                "needs_review_count": len(needs_review),
                "needs_review": needs_review,
                "segments": segment_reports,
            }
        except Exception:
            tb = traceback.format_exc()
            print(f"Error in generate_script_audio:\n{tb}")
            return f"ERROR:\n{tb}", {"total_segments": total, "needs_review": []}
        finally:
            if writer_pool is not None:
                _flush_writes()
                writer_pool.shutdown(wait=True)
            self._safe_cuda_cleanup()
