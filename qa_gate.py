"""Automated QA Gate for synthesized audiobook chunks.

Checks:
  1. Clipping (samples >= 0.98)
  2. Speaking rate (chars/sec) across ALL text lengths (including 1-2 word lines)
  3. Edge/transient discontinuities
  4. Optional Whisper ASR text verification (WER <= 0.20, 0.00 for <= 3 words)
  5. Context padding helper for short isolated lines (< 25 chars)
"""

import difflib
import re
from dataclasses import dataclass, field
import numpy as np
from audio_postprocess import smart_trim_edges


@dataclass
class QAResult:
    passed: bool
    penalty: float
    issues: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)


_NUM_WORDS = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
    "10": "ten", "11": "eleven", "12": "twelve", "13": "thirteen", "14": "fourteen",
    "15": "fifteen", "16": "sixteen", "17": "seventeen", "18": "eighteen", "19": "nineteen",
    "20": "twenty",
}


def _normalize_words(text):
    clean = (text or "").replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    tokens = re.findall(r"[a-z0-9']+", clean.lower())
    return [_NUM_WORDS.get(t, t) for t in tokens]


def should_run_whisper(text, qa_mode="strict", has_audio_issue=False):
    """Decide whether Whisper ASR should run for a segment under qa_mode ('off'|'fast'|'strict')."""
    mode = (qa_mode or "strict").lower()
    if mode == "off":
        return False
    if mode == "strict":
        return True
    # 'fast': run Whisper on short/fragile lines (< 40 chars) or when basic audio/rate checks flagged an issue
    return bool(has_audio_issue or len((text or "").strip()) < 40)


def compute_wer_approx(ref_text, hyp_text):
    """Sequence-based word error rate approximation in [0.0, 1.0]."""
    rw = _normalize_words(ref_text)
    hw = _normalize_words(hyp_text)
    if not rw:
        return 0.0
    if not hw:
        return 1.0
    return float(1.0 - difflib.SequenceMatcher(None, rw, hw).ratio())


def count_clipped_samples(wav, threshold=0.98):
    arr = np.asarray(wav, dtype=np.float32)
    return int(np.sum(np.abs(arr) >= threshold))


def should_context_pad(text, min_chars=25):
    """Return True if a line is short enough to trigger Chatterbox instability."""
    clean = (text or "").strip()
    return 0 < len(clean) < min_chars


def build_context_padded_text(text, prefix="Okay."):
    """Wrap a short isolated line with a neutral anchor phrase."""
    clean = (text or "").strip()
    return f"{prefix} {clean}" if clean else clean


def strip_leading_anchor_by_pause(wav, sr, min_pause_ms=110, search_max_s=1.8):
    """Strip a leading context-anchor phrase by cutting at the pause after it.

    Returns trimmed waveform (or original trimmed waveform if no clear pause found).
    """
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    hop = max(1, int(sr * 0.01))  # 10ms
    win = max(hop, int(sr * 0.02))  # 20ms
    max_frames = min((len(arr) - win) // hop, int(search_max_s / 0.01))
    if max_frames <= 15:
        return arr

    db = np.array([
        20.0 * np.log10(float(np.sqrt(np.mean(arr[i * hop : i * hop + win] ** 2) + 1e-12)) + 1e-12)
        for i in range(max_frames)
    ], dtype=np.float32)
    is_sil = db < -40.0

    # First find speech start, then the first pause >= min_pause_ms after it
    speech_started = False
    sil_run = 0
    min_sil_frames = max(1, int(min_pause_ms / 10))
    for i in range(max_frames):
        if not is_sil[i]:
            speech_started = True
            sil_run = 0
        elif speech_started:
            sil_run += 1
            if sil_run >= min_sil_frames:
                # Found pause after anchor; resume at next speech frame
                j = i + 1
                total_frames = (len(arr) - win) // hop
                while j < total_frames:
                    seg = arr[j * hop : j * hop + win]
                    cur_db = 20.0 * np.log10(float(np.sqrt(np.mean(seg * seg) + 1e-12)) + 1e-12)
                    if cur_db > -40.0:
                        cut = max(0, j * hop - int(sr * 0.025))
                        return arr[cut:]
                    j += 1
                break
    return arr


class WhisperVerifier:
    """Lazy-loaded Whisper ASR verifier for automated QA checks.

    Prefers faster-whisper (CTranslate2 INT8 on CPU -> 0 GB GPU VRAM) when installed,
    and falls back to transformers pipeline with offline local-cache resilience.
    """

    def __init__(self, model_name="openai/whisper-base.en", device=None, backend="auto"):
        self.model_name = model_name
        self.device = device
        self.backend = backend
        self._pipe = None
        self._fw_model = None
        self._active_backend = None

    def _ensure_loaded(self):
        if self._active_backend is not None:
            return

        # 1. Preferred: faster-whisper on CPU INT8 (frees 1.1-1.6 GB GPU VRAM!)
        if self.backend in ("auto", "faster-whisper"):
            try:
                from faster_whisper import WhisperModel
                fw_name = self.model_name.split("/")[-1].replace("whisper-", "")
                try:
                    self._fw_model = WhisperModel(fw_name, device="cpu", compute_type="int8")
                except Exception:
                    # Offline fallback if HF hub times out and model is already cached locally
                    self._fw_model = WhisperModel(fw_name, device="cpu", compute_type="int8", local_files_only=True)
                self._active_backend = "faster-whisper"
                return
            except ImportError:
                if self.backend == "faster-whisper":
                    raise
            except Exception as e:
                print(f"Warning: faster-whisper init failed ({e}); falling back to transformers.")

        # 2. Fallback: transformers pipeline with offline local-cache retry
        import torch
        from transformers import pipeline

        if self.device is None:
            dev = 0 if torch.cuda.is_available() else -1
            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        else:
            dev = self.device
            dtype = torch.float16 if dev != -1 else torch.float32
        try:
            self._pipe = pipeline(
                "automatic-speech-recognition",
                model=self.model_name,
                device=dev,
                dtype=dtype,
            )
        except Exception as net_err:
            print(f"Warning: HF Whisper load failed ({net_err}); retrying offline from local cache...")
            self._pipe = pipeline(
                "automatic-speech-recognition",
                model=self.model_name,
                device=dev,
                dtype=dtype,
                model_kwargs={"local_files_only": True},
            )
        self._active_backend = "transformers"

    @staticmethod
    def _to_16k(wav, sr):
        arr = np.asarray(wav, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        if sr == 16000:
            return arr
        try:
            from math import gcd
            from scipy.signal import resample_poly
            g = gcd(int(sr), 16000)
            return resample_poly(arr, 16000 // g, int(sr) // g).astype(np.float32)
        except Exception:
            import librosa
            return librosa.resample(arr, orig_sr=sr, target_sr=16000).astype(np.float32)

    def _transcribe_fw(self, arr_16k):
        segs, _ = self._fw_model.transcribe(arr_16k, beam_size=1, vad_filter=False, language="en")
        return " ".join(s.text.strip() for s in segs if s.text).strip()

    def transcribe(self, wav, sr):
        self._ensure_loaded()
        arr = self._to_16k(wav, sr)
        if self._active_backend == "faster-whisper":
            return self._transcribe_fw(arr)
        res = self._pipe({"array": arr, "sampling_rate": 16000})
        return (res.get("text") or "").strip()

    def transcribe_batch(self, wav_list, sr, batch_size=16):
        """Transcribe a batch of waveforms efficiently (0 GB VRAM with faster-whisper CPU)."""
        if not wav_list:
            return []
        self._ensure_loaded()
        if self._active_backend == "faster-whisper":
            return [self._transcribe_fw(self._to_16k(w, sr)) for w in wav_list]
        inputs = [{"array": self._to_16k(w, sr), "sampling_rate": 16000} for w in wav_list]
        outputs = self._pipe(inputs, batch_size=max(1, int(batch_size)))
        return [(o.get("text") or "").strip() for o in outputs]


def evaluate_chunk(wav, sr, text, verifier=None, qa_mode="strict", min_cps=6.5, max_cps=27.5, max_wer=0.20):
    """Evaluate a synthesized audio chunk against quality gates."""
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)

    issues = []
    penalty = 0.0

    # 1. Clipping
    clipped = count_clipped_samples(arr, threshold=0.98)
    if clipped > 0:
        issues.append(f"CLIPPED({clipped})")
        penalty += clipped * 5.0

    # 2. Speaking rate (checked for ALL lengths)
    trimmed, rm_s, rm_e = smart_trim_edges(arr, sr)
    dur_s = max(len(trimmed) / float(sr), 0.05)
    clean_text = (text or "").strip()
    cps = len(clean_text) / dur_s if clean_text else 0.0

    words = _normalize_words(clean_text)
    if len(words) <= 2:
        # Single/two-word lines naturally have wider cps; guard against egregious drags/glitches
        if dur_s > 1.65:
            issues.append(f"SHORT_DRAG({dur_s:.2f}s)")
            penalty += (dur_s - 1.2) * 8.0
        elif dur_s < 0.12:
            issues.append(f"TOO_SHORT({dur_s:.2f}s)")
            penalty += 10.0
    else:
        if cps < min_cps:
            issues.append(f"TOO_SLOW({cps:.1f}cps)")
            penalty += (min_cps - cps) * 2.0
        elif cps > max_cps:
            issues.append(f"TOO_FAST({cps:.1f}cps)")
            penalty += (cps - max_cps) * 2.0

    # 3. Optional Whisper ASR verification (governed by qa_mode)
    hyp = None
    wer = None
    if verifier is not None and clean_text and should_run_whisper(clean_text, qa_mode=qa_mode, has_audio_issue=bool(issues)):
        hyp = verifier.transcribe(arr, sr)
        wer = compute_wer_approx(clean_text, hyp)
        allowed_wer = 0.0 if len(words) <= 3 else max_wer
        if wer > allowed_wer:
            issues.append(f"ASR_MISMATCH(wer={wer:.2f})")
            penalty += wer * 30.0

    metrics = {
        "clipped": clipped,
        "duration_s": round(dur_s, 2),
        "cps": round(cps, 1),
        "edge_artifacts_trimmed": rm_s + rm_e,
    }
    if wer is not None:
        metrics["wer"] = round(wer, 2)
        metrics["asr_text"] = hyp

    return QAResult(
        passed=(len(issues) == 0),
        penalty=round(penalty, 2),
        issues=issues,
        metrics=metrics,
    )
