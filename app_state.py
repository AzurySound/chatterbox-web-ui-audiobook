import atexit
import ctypes
import gc
import os
import re
import subprocess
import threading
import time
from typing import List, Optional
from epub_cache_manager import get_cached_epub_data

if os.name == "nt":
    import winreg
else:
    winreg = None

_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001


def set_keep_awake(enabled: bool):
    """Prevent Windows from entering idle sleep during long audiobook generations."""
    if os.name != "nt":
        return
    try:
        flags = (_ES_CONTINUOUS | _ES_SYSTEM_REQUIRED) if enabled else _ES_CONTINUOUS
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception as e:
        print(f"Warning: SetThreadExecutionState({enabled}) failed: {e}")


def check_windows_tdr_status() -> Optional[str]:
    """Check Windows GPU TDR timeout settings; return an actionable warning if < 30s or unset."""
    if os.name != "nt" or winreg is None:
        return None
    subkey = r"SYSTEM\CurrentControlSet\Control\GraphicsDrivers"
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, subkey) as key:
            tdr_delay = None
            tdr_ddi_delay = None
            try:
                tdr_delay, _ = winreg.QueryValueEx(key, "TdrDelay")
            except FileNotFoundError:
                pass
            try:
                tdr_ddi_delay, _ = winreg.QueryValueEx(key, "TdrDdiDelay")
            except FileNotFoundError:
                pass

        if tdr_delay is None or int(tdr_delay) < 30 or (tdr_ddi_delay is not None and int(tdr_ddi_delay) < 30):
            current = f"{tdr_delay}s" if tdr_delay is not None else "unset (Windows default 2s)"
            return (
                f"⚠️ Windows GPU TDR timeout is {current}. Long TTS kernels or GPU contention "
                "can trigger a driver reset (`CUDA error: unknown error`). "
                "To fix permanently, double-click `fix_tdr_registry.reg` (sets TdrDelay/TdrDdiDelay to 60s) "
                "and reboot Windows."
            )
    except Exception as e:
        print(f"Warning: could not inspect Windows GraphicsDrivers TDR registry keys: {e}")
    return None


def check_windows_pcie_aspm_status() -> Optional[str]:
    """Check if Windows PCIe Link State Power Management (ASPM) is enabled on AC power."""
    if os.name != "nt":
        return None
    try:
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        res = subprocess.run(
            ["powercfg", "/q", "SCHEME_CURRENT", "SUB_PCIEXPRESS", "ASPM"],
            capture_output=True,
            text=True,
            timeout=3,
            creationflags=creationflags,
        )
        if res.returncode != 0 or not res.stdout:
            return None
        match = re.search(r"Current AC Power Setting Index:\s*0x([0-9a-fA-F]+)", res.stdout, re.IGNORECASE)
        if match:
            level = int(match.group(1), 16)
            if level != 0:
                mode_name = {1: "Moderate power savings", 2: "Maximum power savings"}.get(level, f"level {level}")
                return (
                    f"⚠️ Windows PCIe Link State Power Management (ASPM) is set to '{mode_name}' on AC power. "
                    "On laptops with RTX GPUs, aggressive PCIe link sleep between TTS chunks can trigger "
                    "NVIDIA driver resets (`nvlddmkm` Event 153 / `CUDA error: unknown error`) even with TdrDelay=60. "
                    "Disable it via Control Panel → Edit Power Plan → Change advanced power settings → "
                    "PCI Express → Link State Power Management → Plugged in: Off."
                )
    except Exception as e:
        print(f"Warning: could not inspect Windows PCIe ASPM power setting: {e}")
    return None


def check_windows_gpu_warnings() -> List[str]:
    """Return all active Windows GPU stability warnings (TDR timeout, PCIe ASPM)."""
    warnings = []
    for check_fn in (check_windows_tdr_status, check_windows_pcie_aspm_status):
        msg = check_fn()
        if msg:
            warnings.append(msg)
    return warnings


class AppState:
    """Singleton state manager for the Chatterbox Web UI."""

    def __init__(self):
        self._tts = None
        self.is_paused = False
        self.pause_after_chapter = False
        self._epub_cache = {}  # {(path, mtime): (meta_title, meta_author, chapters_list)}
        self._cache_lock = threading.Lock()

        # Idle tracking & auto-unload (10 minutes = 600s)
        self.last_active_time = time.time()
        self.is_generating = False
        self.idle_timeout = 600.0  # 10 minutes
        self._watchdog_thread = None
        self._lock = threading.Lock()
        self._start_watchdog()
        atexit.register(self._cleanup_on_exit)

    def _start_watchdog(self):
        """Starts a background daemon thread to monitor model idle time."""
        if self._watchdog_thread is None or not self._watchdog_thread.is_alive():
            self._watchdog_thread = threading.Thread(target=self._idle_watchdog_loop, daemon=True)
            self._watchdog_thread.start()

    def _idle_watchdog_loop(self):
        """Monitors model inactivity and unloads if idle for > idle_timeout."""
        while True:
            time.sleep(5)  # Check every 5 seconds
            try:
                with self._lock:
                    if self._tts is not None and not self.is_generating:
                        idle_sec = time.time() - self.last_active_time
                        if idle_sec >= self.idle_timeout:
                            print(f"[{time.strftime('%H:%M:%S')}] TTS model idle for {int(idle_sec / 60)} minutes. Auto-unloading from VRAM...")
                            self._unload_tts_internal()
            except Exception as e:
                print(f"[{time.strftime('%H:%M:%S')}] Watchdog error (ignored so watchdog keeps running): {e}")

    def _cleanup_on_exit(self):
        """Ensure worker subprocess and sleep prevention state are cleaned up on app exit."""
        set_keep_awake(False)
        acquired = self._lock.acquire(timeout=1.0)
        try:
            if self._tts is not None:
                try:
                    self._tts.unload()
                except Exception:
                    pass
                self._tts = None
        finally:
            if acquired:
                self._lock.release()

    def set_keep_awake(self, enabled: bool):
        """Enable or disable Windows keep-awake state during generation."""
        set_keep_awake(enabled)

    def touch_activity(self):
        """Updates the last activity timestamp to prevent idle unloading."""
        self.last_active_time = time.time()

    def get_tts(self, model_type="original"):
        """Lazy-load the isolated GPU TTS worker, replacing dead or mismatched workers."""
        model_type = model_type if model_type in ("original", "turbo") else "original"
        with self._lock:
            self.touch_activity()
            if self._tts is not None:
                if getattr(self._tts, "model_type", "original") != model_type:
                    print(f"[{time.strftime('%H:%M:%S')}] Switching TTS model from '{getattr(self._tts, 'model_type', 'original')}' to '{model_type}'. Unloading previous model...")
                    self._unload_tts_internal()
                elif hasattr(self._tts, "is_alive") and not self._tts.is_alive():
                    print(f"[{time.strftime('%H:%M:%S')}] Previous TTS GPU worker exited unexpectedly. Restarting worker...")
                    self._unload_tts_internal()
            if self._tts is None:
                print(f"[{time.strftime('%H:%M:%S')}] Initializing TTS Model '{model_type}' in isolated GPU worker (Lazy Load)...")
                from tts_worker import TTSWorkerClient
                self._tts = TTSWorkerClient(device="cuda", model_type=model_type).start()
            return self._tts

    def restart_tts(self, model_type=None):
        """Force-terminate any existing GPU worker and start a fresh one."""
        with self._lock:
            target_type = model_type if model_type in ("original", "turbo") else getattr(self._tts, "model_type", "original")
            self.touch_activity()
            self._unload_tts_internal()
            from tts_worker import TTSWorkerClient
            print(f"[{time.strftime('%H:%M:%S')}] Spawning fresh TTS GPU worker ({target_type})...")
            self._tts = TTSWorkerClient(device="cuda", model_type=target_type).start()
            return self._tts

    def _unload_tts_internal(self):
        """Internal helper to unload without lock re-acquisition."""
        if self._tts is not None:
            try:
                self._tts.unload()
            except Exception as e:
                print(f"Error during TTS unload: {e}")
            self._tts = None
            gc.collect()
            print(f"[{time.strftime('%H:%M:%S')}] TTS GPU worker terminated and VRAM freed.")

    def unload_tts(self, force: bool = False):
        """Unload TTS worker invoked by user button or forced error recovery."""
        with self._lock:
            if not force and self.is_generating:
                return "⚠️ Cannot unload models while generation is actively running."
            if self._tts is None:
                return "ℹ️ TTS models are not loaded in VRAM."
            self._unload_tts_internal()
            return "🧹 TTS models unloaded successfully. VRAM freed."

    def pause_generation(self):
        self.is_paused = True
        tts = self._tts
        if tts is not None and hasattr(tts, "send_pause"):
            tts.send_pause()
        return "⏸️ Pausing... The generation will stop safely after the current chunk finishes."

    def pause_chapter_generation(self):
        self.pause_after_chapter = True
        return "⏸️ Will pause generation after the current chapter finishes."

    def check_paused(self):
        return self.is_paused

    def check_pause_after_chapter(self):
        return self.pause_after_chapter

    def resume_generation(self):
        self.is_paused = False
        self.pause_after_chapter = False
        tts = self._tts
        if tts is not None and hasattr(tts, "send_resume"):
            tts.send_resume()

    def get_epub_data_cached(self, epub_path):
        """Return (meta_title, meta_author, chapters) using disk and memory cache."""
        try:
            mtime = os.path.getmtime(epub_path)
        except OSError:
            mtime = None
        key = (epub_path, mtime)
        with self._cache_lock:
            if key not in self._epub_cache:
                self._epub_cache.clear()  # Only keep the most recent book in memory
                pdir = os.path.dirname(epub_path)
                meta_title, meta_author, chapters = get_cached_epub_data(epub_path, pdir)
                self._epub_cache[key] = (meta_title, meta_author, chapters)
            return self._epub_cache[key]

    def get_chapters_cached(self, epub_path):
        """Return parsed chapters, using disk cache and falling back to memory cache."""
        _, _, chapters = self.get_epub_data_cached(epub_path)
        return chapters

    def invalidate_epub_cache(self, target_dir_or_name: str):
        """Thread-safely removes cached EPUB entries matching the given directory or project name."""
        with self._cache_lock:
            for k in list(self._epub_cache.keys()):
                if k[0].startswith(target_dir_or_name) or target_dir_or_name in k[0]:
                    self._epub_cache.pop(k, None)


# Export a singleton instance
app_state = AppState()
