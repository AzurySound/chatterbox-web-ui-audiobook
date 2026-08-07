import os
import re
import torch
import numpy as np
import concurrent.futures
import threading
import soundfile as sf


def _apply_speed(wav_np, speed):
    """Fast speed change via linear resampling (no FFT).
    
    Uses numpy.interp which is pure C, allocation-free for the common case,
    and avoids a torch tensor round-trip.
    """
    if speed == 1.0:
        return wav_np
    orig_len = len(wav_np)
    new_len = int(orig_len / speed)
    if new_len == 0:
        return wav_np
    old_indices = np.arange(orig_len)
    new_indices = np.linspace(0, orig_len - 1, new_len)
    return np.interp(new_indices, old_indices, wav_np).astype(np.float32)


def _append_silence(wav_np, silence_samples):
    """Append pre-computed silence to a waveform."""
    if silence_samples <= 0:
        return wav_np
    return np.concatenate([wav_np, np.zeros(silence_samples, dtype=np.float32)])


def _chunk_path(output_path, chunk_idx):
    """Build the path for an individual chunk file using safe path splitting."""
    base, ext = os.path.splitext(output_path)
    return f"{base}_chunk_{chunk_idx}{ext}"


class TTSGenerator:
    """TTS engine wrapper for the Web UI.
    
    Handles memory caching and chunk-by-chunk generation.
    """

    def __init__(self, device="cuda"):
        self.device = device
        from chatterbox.tts import ChatterboxTTS
        
        print("Loading Primary TTS Model (English)...")
        self.model = ChatterboxTTS.from_pretrained(device=self.device)
        self.sr = self.model.sr
        print("Primary Model loaded.")
        
        self.workers = [self.model]
        self.streams = [torch.cuda.Stream()]
        # Cache the last ref audio path per worker to skip redundant prepare_conditionals
        self._last_ref_paths = [None]

    def _ensure_workers(self, n):
        """Load additional worker models up to n.
        
        Downloads are serialized (HF Hub uses a file lock), but weight-loading
        onto the GPU happens concurrently for maximum speed.
        """
        needed = n - len(self.workers)
        if needed <= 0:
            return

        def load_one(idx):
            from chatterbox.tts import ChatterboxTTS
            print(f"Loading Worker {idx} TTS Model onto GPU...")
            m = ChatterboxTTS.from_pretrained(device=self.device)
            print(f"Worker {idx} loaded.")
            return m

        indices = list(range(len(self.workers), n))
        with concurrent.futures.ThreadPoolExecutor(max_workers=needed) as ex:
            new_models = list(ex.map(load_one, indices))

        for m in new_models:
            self.workers.append(m)
            self.streams.append(torch.cuda.Stream())
            self._last_ref_paths.append(None)

    def _prepare_conditionals_cached(self, worker_idx, ref_audio_path):
        """Only re-encode reference audio if the path changed for this worker."""
        if ref_audio_path is None:
            return
        if self._last_ref_paths[worker_idx] == ref_audio_path:
            return  # Already prepared — skip
        with torch.inference_mode():
            self.workers[worker_idx].prepare_conditionals(ref_audio_path)
        self._last_ref_paths[worker_idx] = ref_audio_path

    def chunk_text(self, text, max_len=300):
        """Chunking by paragraphs then sentences to prevent memory issues and isolate titles.
        
        Splits on sentence-ending punctuation (.!?) followed by whitespace.
        """
        paragraphs = text.split('\n\n')
        chunks = []
        for p in paragraphs:
            p = p.strip()
            if not p:
                continue
            if len(p) < max_len:
                chunks.append(p)
            else:
                # Split on sentence boundaries: period, exclamation, or question mark followed by space
                sentences = re.split(r'(?<=[.!?])\s+', p.replace('\n', ' '))
                current_chunk = ""
                for s in sentences:
                    if not s.strip():
                        continue
                    candidate = (current_chunk + " " + s).strip() if current_chunk else s
                    if len(candidate) < max_len:
                        current_chunk = candidate
                    else:
                        if current_chunk:
                            chunks.append(current_chunk.strip())
                        current_chunk = s
                if current_chunk:
                    chunks.append(current_chunk.strip())
        return chunks

    def _generate_chunk(self, model, text, use_amp=False):
        """Generate audio for a single text chunk on a specific model, optionally using AMP FP16."""
        if use_amp:
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                return model.generate(text)
        else:
            return model.generate(text)

    def generate_chapter_audio(self, text, output_path, ref_audio_path=None, progress_callback=None, start_chunk=0, is_paused_callback=None, pacing_params=None, mode="standard", num_workers=1, precomputed_chunks=None):
        """Generates audio for a full chapter, saves as WAV, applies pacing parameters.
        
        Modes:
            standard        — FP32 + disk-based chunks (resumable)
            turbo           — FP16 AMP + disk-based chunks (resumable)
            turbo_memory    — FP16 AMP + in-memory (if num_workers=1) OR disk-based parallel (if num_workers>1)
        
        Args:
            precomputed_chunks: Optional pre-split list of text chunks (avoids re-splitting on resume).
        """
        if pacing_params is None:
            pacing_params = {"speed": 1.0, "chunk_pause": 800.0, "chapter_pause": 1500.0, "title_pause": 1000.0}
        
        # Use pre-computed chunks if provided, otherwise split now
        chunks = precomputed_chunks if precomputed_chunks is not None else self.chunk_text(text)
        total_chunks = len(chunks)
        use_amp = mode in ("turbo", "turbo_memory")
        
        # Pre-extract pacing values to avoid per-chunk dict lookups in hot loop
        speed = float(pacing_params.get("speed", 1.0))
        title_pause_samples  = int(pacing_params.get("title_pause",   1000.0) / 1000.0 * self.sr)
        chapter_pause_samples= int(pacing_params.get("chapter_pause", 1500.0) / 1000.0 * self.sr)
        chunk_pause_samples  = int(pacing_params.get("chunk_pause",      0.0) / 1000.0 * self.sr)
        
        def silence_for(chunk_idx):
            if chunk_idx == 0:
                return title_pause_samples
            elif chunk_idx == total_chunks - 1:
                return chapter_pause_samples
            else:
                return chunk_pause_samples
        
        def post_process(wav_tensor, chunk_idx):
            """Convert GPU tensor → numpy, apply speed + silence. Runs on CPU."""
            wav_np = wav_tensor.squeeze().cpu().numpy()
            wav_np = _apply_speed(wav_np, speed)
            wav_np = _append_silence(wav_np, silence_for(chunk_idx))
            return wav_np
        
        # Ensure num_workers doesn't exceed chunks to avoid idle threads
        num_workers = min(num_workers, max(total_chunks, 1))
        
        # If workers > 1, force disk-based path for resume safety.
        # If mode != turbo_memory, it's inherently a disk-based mode.
        force_disk = (num_workers > 1) or (mode != "turbo_memory")
        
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
                except Exception as e:
                    import traceback
                    tb = traceback.format_exc()
                    print(f"Error generating audio for chunk {i}:\n{tb}")
                    return f"ERROR:\n{tb}"
                
                if progress_callback:
                    progress_callback(i + 1, total_chunks)
            
            if memory_chunks:
                sf.write(output_path, np.concatenate(memory_chunks), self.sr)
                return "SUCCESS"
            return "ERROR"
            
        else:
            # ==========================================
            # 2. Disk-based path (Resumable, 1-N workers)
            # ==========================================
            if num_workers > 1:
                self._ensure_workers(num_workers)
                for wi in range(num_workers):
                    self._prepare_conditionals_cached(wi, ref_audio_path)
            else:
                self._prepare_conditionals_cached(0, ref_audio_path)
                    
            # 2a. Sparse Resume Detection: Scan disk for missing chunks
            missing_indices = [i for i in range(total_chunks) if not os.path.exists(_chunk_path(output_path, i))]
            completed_count = [total_chunks - len(missing_indices)]  # mutable for thread safety
            lock = threading.Lock()
            chunk_data = {}  # In-memory cache: idx -> wav_np (avoids disk re-read on fresh runs)
            
            # Fire an initial progress update if we resumed from a partially done state
            if progress_callback and completed_count[0] > 0:
                progress_callback(completed_count[0], total_chunks, is_resume=True)
                
            if missing_indices:
                def worker(worker_idx):
                    model_instance = self.workers[worker_idx]
                    stream = self.streams[worker_idx]
                    
                    # Process chunks assigned to this worker (round-robin among missing_indices)
                    for i in range(worker_idx, len(missing_indices), num_workers):
                        if is_paused_callback and is_paused_callback():
                            return "PAUSED"
                            
                        idx = missing_indices[i]
                        chunk_out = _chunk_path(output_path, idx)
                        
                        try:
                            # GPU generation — use CUDA stream for this worker
                            with torch.cuda.stream(stream):
                                wav = self._generate_chunk(model_instance, chunks[idx], use_amp=use_amp)
                            
                            # CPU post-processing and disk I/O happen OUTSIDE the stream context
                            wav_np = post_process(wav, idx)
                            sf.write(chunk_out, wav_np, self.sr)
                            
                            # Single lock acquisition: cache + counter + callback
                            if progress_callback:
                                with lock:
                                    chunk_data[idx] = wav_np
                                    completed_count[0] += 1
                                    progress_callback(completed_count[0], total_chunks)
                            else:
                                with lock:
                                    chunk_data[idx] = wav_np
                        except Exception as e:
                            import traceback
                            tb = traceback.format_exc()
                            print(f"Error generating audio for chunk {idx}:\n{tb}")
                            return f"ERROR:\n{tb}"
                            
                    return "SUCCESS"
                    
                with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
                    futures = [executor.submit(worker, i) for i in range(num_workers)]
                    results = [f.result() for f in futures]
                    
                if "PAUSED" in results:
                    return "PAUSED"
                for res in results:
                    if res.startswith("ERROR"):
                        return res
                    
            # 2b. Concatenate all chunks
            # Use in-memory cache when available, fall back to disk read for resumed chunks
            all_data = []
            for i in range(total_chunks):
                if i in chunk_data:
                    all_data.append(chunk_data[i])  # Fresh — skip disk I/O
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
                
                # Cleanup temp chunks
                for i in range(total_chunks):
                    chunk_out = _chunk_path(output_path, i)
                    if os.path.exists(chunk_out):
                        try: os.remove(chunk_out)
                        except: pass
                        
                return "SUCCESS"
            return "ERROR"
