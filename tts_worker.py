import multiprocessing.connection as mp_conn
import os
import secrets
import subprocess
import sys
import threading
import time
import traceback

from tts_generator import chunk_text as _cpu_chunk_text
from tts_generator import prepare_chapter_chunks as _cpu_prepare_chapter_chunks

_PIPE_FAMILY = "AF_PIPE" if os.name == "nt" else "AF_UNIX"
_AUTH_ENV_KEY = "CHATTERBOX_WORKER_AUTH"
_PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))


class TTSWorkerClient:
    """Parent-side proxy managing an isolated GPU subprocess for Chatterbox inference."""

    def __init__(self, device="cuda", model_type="original"):
        self.device = device
        self.model_type = model_type if model_type in ("original", "turbo") else "original"
        self.sr = 24000

        self._proc = None
        self._listener = None
        self._cmd_conn = None
        self._ctrl_conn = None
        self._authkey = None
        self._cmd_lock = threading.Lock()
        self._ctrl_lock = threading.Lock()

    def chunk_text(self, text, max_len=300):
        return _cpu_chunk_text(text, max_len=max_len)

    def prepare_chapter_chunks(self, chapter_title, chapter_text, max_len=300):
        return _cpu_prepare_chapter_chunks(chapter_title, chapter_text, max_len=max_len)

    def is_alive(self) -> bool:
        return (
            self._proc is not None
            and self._proc.poll() is None
            and self._cmd_conn is not None
        )

    def _accept_connections(self, timeout: float):
        conns = []
        err = []

        def _accept_loop():
            try:
                c1 = self._listener.accept()
                c2 = self._listener.accept()
                conns.extend((c1, c2))
            except Exception as e:
                err.append(e)

        t = threading.Thread(target=_accept_loop, daemon=True)
        t.start()

        deadline = time.monotonic() + timeout
        while t.is_alive():
            if self._proc is not None and self._proc.poll() is not None:
                rc = self._proc.returncode
                self._unblock_listener()
                t.join(timeout=1.0)
                for c in conns:
                    try:
                        c.close()
                    except Exception:
                        pass
                raise RuntimeError(f"ERROR_WORKER_CRASH: GPU worker process exited during startup (exit code {rc}).")
            if time.monotonic() >= deadline:
                self._unblock_listener()
                t.join(timeout=1.0)
                for c in conns:
                    try:
                        c.close()
                    except Exception:
                        pass
                raise TimeoutError(f"Timed out waiting {timeout:.0f}s for GPU worker IPC handshake.")
            t.join(timeout=0.1)

        if err:
            raise err[0]
        if len(conns) != 2:
            raise RuntimeError("GPU worker IPC handshake incomplete.")
        return conns[0], conns[1]

    def _unblock_listener(self):
        """Best-effort connect/close to unblock accept() on Windows named pipes."""
        addr = self._listener.address if self._listener else None
        if addr and self._authkey:
            try:
                dummy = mp_conn.Client(addr, family=_PIPE_FAMILY, authkey=self._authkey)
                dummy.close()
            except Exception:
                pass
        if self._listener is not None:
            try:
                self._listener.close()
            except Exception:
                pass

    def start(self, timeout: float = 180.0):
        """Spawn the GPU worker subprocess and wait until the TTS model is loaded."""
        if self.is_alive():
            return self

        self._authkey = secrets.token_bytes(16)
        self._listener = mp_conn.Listener(family=_PIPE_FAMILY, authkey=self._authkey)

        env = os.environ.copy()
        env[_AUTH_ENV_KEY] = self._authkey.hex()
        env["PYTHONUNBUFFERED"] = "1"
        # Note: expandable_segments is unsupported on Windows PyTorch; max_split_size_mb limits fragmentation.
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

        worker_script = os.path.abspath(__file__)
        try:
            self._proc = subprocess.Popen(
                [sys.executable, "-u", worker_script, self._listener.address],
                cwd=_PROJECT_DIR,
                env=env,
            )
            self._cmd_conn, self._ctrl_conn = self._accept_connections(timeout=30.0)

            self._cmd_conn.send({
                "cmd": "init",
                "model_type": self.model_type,
                "device": self.device,
            })

            reply = self._recv_with_proc_watch(timeout=timeout)
            if not reply.get("ok"):
                detail = reply.get("traceback") or reply.get("error") or "Unknown initialization error"
                raise RuntimeError(f"GPU worker failed to initialize TTS model:\n{detail}")

            self.sr = int(reply.get("sr", 24000))
            self.model_type = reply.get("model_type", self.model_type)
            return self
        except Exception:
            self.unload()
            raise

    def _recv_with_proc_watch(self, timeout=None):
        """Receive next IPC message while detecting premature worker termination."""
        deadline = (time.monotonic() + timeout) if timeout is not None else None
        while True:
            if self._cmd_conn.poll(0.2):
                return self._cmd_conn.recv()
            if self._proc is not None:
                rc = self._proc.poll()
                if rc is not None:
                    if self._cmd_conn.poll(0):
                        return self._cmd_conn.recv()
                    raise EOFError(f"GPU worker exited unexpectedly with code {rc}")
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("Timed out waiting for GPU worker response.")

    def send_pause(self):
        with self._ctrl_lock:
            if self._ctrl_conn is not None and self.is_alive():
                try:
                    self._ctrl_conn.send({"cmd": "pause"})
                except (OSError, BrokenPipeError):
                    pass

    def send_resume(self):
        with self._ctrl_lock:
            if self._ctrl_conn is not None and self.is_alive():
                try:
                    self._ctrl_conn.send({"cmd": "resume"})
                except (OSError, BrokenPipeError):
                    pass

    def test_voice(self, ref_audio_path, test_text, output_path):
        """Run voice-clone test in the isolated GPU worker subprocess."""
        with self._cmd_lock:
            if not self.is_alive():
                raise RuntimeError("ERROR_WORKER_CRASH: GPU worker process is not running.")
            try:
                self._cmd_conn.send({
                    "cmd": "test_voice",
                    "ref_audio_path": ref_audio_path,
                    "test_text": test_text,
                    "output_path": output_path,
                })
                reply = self._recv_with_proc_watch(timeout=180.0)
            except (EOFError, BrokenPipeError, OSError) as e:
                rc = self._proc.poll() if self._proc is not None else None
                raise RuntimeError(
                    f"ERROR_WORKER_CRASH: GPU worker process terminated unexpectedly (exit code {rc}): {e}"
                ) from e

            if reply.get("ok"):
                return reply.get("output_path", output_path)
            if reply.get("exc_type") == "AssertionError":
                raise AssertionError(reply.get("error", "Reference audio assertion failed"))
            raise RuntimeError(reply.get("traceback") or reply.get("error") or "Voice test failed")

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
        """Execute chapter audio generation inside the isolated GPU worker subprocess."""
        with self._cmd_lock:
            if not self.is_alive():
                return "ERROR_WORKER_CRASH: GPU worker process is not running."

            try:
                self._cmd_conn.send({
                    "cmd": "generate_chapter",
                    "text": text,
                    "output_path": output_path,
                    "ref_audio_path": ref_audio_path,
                    "pacing_params": pacing_params,
                    "mode": mode,
                    "num_workers": int(num_workers),
                    "precomputed_chunks": precomputed_chunks,
                    "chapter_title": chapter_title,
                })

                pause_sent = False
                while True:
                    if is_paused_callback and is_paused_callback() and not pause_sent:
                        self.send_pause()
                        pause_sent = True

                    if not self._cmd_conn.poll(0.2):
                        rc = self._proc.poll() if self._proc is not None else None
                        if rc is not None:
                            if self._cmd_conn.poll(0):
                                msg = self._cmd_conn.recv()
                            else:
                                return f"ERROR_WORKER_CRASH: GPU worker process terminated unexpectedly (exit code {rc})."
                        else:
                            continue
                    else:
                        msg = self._cmd_conn.recv()

                    msg_type = msg.get("type")
                    if msg_type == "progress":
                        if progress_callback:
                            progress_callback(
                                msg["c"],
                                msg["total"],
                                increment=msg.get("increment", False),
                                is_resume=msg.get("is_resume", False),
                            )
                    elif msg_type == "result":
                        if msg.get("ok"):
                            return msg.get("status", "ERROR")
                        detail = msg.get("traceback") or msg.get("error") or "Unknown worker error"
                        return f"ERROR:\n{detail}"
            except (EOFError, BrokenPipeError, OSError) as e:
                rc = self._proc.poll() if self._proc is not None else None
                return f"ERROR_WORKER_CRASH: GPU worker process terminated unexpectedly (exit code {rc}): {e}"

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
        qa_mode="fast",
        context_padding=True,
        segment_cache_dir=None,
    ):
        """Execute Full-Cast multi-voice script generation inside the isolated GPU worker subprocess."""
        with self._cmd_lock:
            if not self.is_alive():
                return "ERROR_WORKER_CRASH: GPU worker process is not running.", {}

            try:
                self._cmd_conn.send({
                    "cmd": "generate_script",
                    "script_entries": script_entries,
                    "voice_map": voice_map,
                    "output_path": output_path,
                    "default_ref_audio_path": default_ref_audio_path,
                    "mode": mode,
                    "num_workers": int(num_workers),
                    "qa_max_retries": int(qa_max_retries),
                    "qa_mode": qa_mode,
                    "context_padding": bool(context_padding),
                    "segment_cache_dir": segment_cache_dir,
                })

                pause_sent = False
                while True:
                    if is_paused_callback and is_paused_callback() and not pause_sent:
                        self.send_pause()
                        pause_sent = True

                    if not self._cmd_conn.poll(0.2):
                        rc = self._proc.poll() if self._proc is not None else None
                        if rc is not None:
                            if self._cmd_conn.poll(0):
                                msg = self._cmd_conn.recv()
                            else:
                                return f"ERROR_WORKER_CRASH: GPU worker process terminated unexpectedly (exit code {rc}).", {}
                        else:
                            continue
                    else:
                        msg = self._cmd_conn.recv()

                    msg_type = msg.get("type")
                    if msg_type == "progress":
                        if progress_callback:
                            try:
                                progress_callback(
                                    msg["c"],
                                    msg["total"],
                                    increment=msg.get("increment", False),
                                    stage=msg.get("stage"),
                                )
                            except TypeError:
                                progress_callback(msg["c"], msg["total"], increment=msg.get("increment", False))
                    elif msg_type == "result":
                        if msg.get("ok"):
                            return msg.get("status", "SUCCESS"), msg.get("qa_report", {})
                        detail = msg.get("traceback") or msg.get("error") or "Unknown worker error"
                        return f"ERROR:\n{detail}", msg.get("qa_report", {})
            except (EOFError, BrokenPipeError, OSError) as e:
                rc = self._proc.poll() if self._proc is not None else None
                return f"ERROR_WORKER_CRASH: GPU worker process terminated unexpectedly (exit code {rc}): {e}", {}

    def unload(self):
        """Terminate the GPU worker subprocess cleanly, forcing kill if unresponsive."""
        graceful_done = False
        if self._cmd_lock.acquire(blocking=False):
            try:
                if self._cmd_conn is not None and self._proc is not None and self._proc.poll() is None:
                    try:
                        self._cmd_conn.send({"cmd": "shutdown"})
                        if self._cmd_conn.poll(1.5):
                            self._cmd_conn.recv()
                        graceful_done = True
                    except Exception:
                        pass
            finally:
                self._cmd_lock.release()

        if not graceful_done and self._ctrl_lock.acquire(timeout=0.2):
            try:
                if self._ctrl_conn is not None and self._proc is not None and self._proc.poll() is None:
                    try:
                        self._ctrl_conn.send({"cmd": "shutdown"})
                    except Exception:
                        pass
            finally:
                self._ctrl_lock.release()

        if self._proc is not None:
            try:
                self._proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    try:
                        self._proc.kill()
                        self._proc.wait(timeout=2.0)
                    except Exception:
                        pass
            except Exception:
                pass

        for conn_attr in ("_cmd_conn", "_ctrl_conn", "_listener"):
            obj = getattr(self, conn_attr, None)
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass
                setattr(self, conn_attr, None)

        self._proc = None


def _configure_worker_stdio():
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _worker_main(pipe_addr: str):
    _configure_worker_stdio()
    auth_hex = os.environ.get(_AUTH_ENV_KEY, "")
    authkey = bytes.fromhex(auth_hex) if auth_hex else None

    cmd_conn = mp_conn.Client(pipe_addr, family=_PIPE_FAMILY, authkey=authkey)
    ctrl_conn = mp_conn.Client(pipe_addr, family=_PIPE_FAMILY, authkey=authkey)

    pause_event = threading.Event()
    shutdown_event = threading.Event()

    def _ctrl_loop():
        while not shutdown_event.is_set():
            try:
                msg = ctrl_conn.recv()
            except (EOFError, OSError):
                if not shutdown_event.is_set():
                    # Parent process vanished unexpectedly; exit so GPU VRAM is freed immediately.
                    os._exit(0)
                break
            cmd = msg.get("cmd") if isinstance(msg, dict) else None
            if cmd == "pause":
                pause_event.set()
            elif cmd == "resume":
                pause_event.clear()
            elif cmd == "shutdown":
                pause_event.set()
                shutdown_event.set()
                break

    ctrl_thread = threading.Thread(target=_ctrl_loop, daemon=True)
    ctrl_thread.start()

    tts = None
    try:
        while not shutdown_event.is_set():
            try:
                msg = cmd_conn.recv()
            except (EOFError, OSError):
                break

            cmd = msg.get("cmd")
            if cmd == "init":
                try:
                    from tts_generator import TTSGenerator
                    pause_event.clear()
                    tts = TTSGenerator(
                        device=msg.get("device", "cuda"),
                        model_type=msg.get("model_type", "original"),
                    )
                    cmd_conn.send({
                        "type": "result",
                        "ok": True,
                        "sr": tts.sr,
                        "model_type": tts.model_type,
                    })
                except Exception as e:
                    cmd_conn.send({
                        "type": "result",
                        "ok": False,
                        "exc_type": type(e).__name__,
                        "error": str(e),
                        "traceback": traceback.format_exc(),
                    })
                    break

            elif cmd == "test_voice":
                try:
                    if tts is None:
                        raise RuntimeError("TTS model not initialized in worker.")
                    out_path = tts.test_voice(
                        msg.get("ref_audio_path"),
                        msg.get("test_text", ""),
                        msg.get("output_path", "temp_voice_test.wav"),
                    )
                    cmd_conn.send({"type": "result", "ok": True, "output_path": out_path})
                except Exception as e:
                    cmd_conn.send({
                        "type": "result",
                        "ok": False,
                        "exc_type": type(e).__name__,
                        "error": str(e),
                        "traceback": traceback.format_exc(),
                    })

            elif cmd == "generate_chapter":
                try:
                    if tts is None:
                        raise RuntimeError("TTS model not initialized in worker.")

                    def _progress_cb(c, total, increment=False, is_resume=False):
                        cmd_conn.send({
                            "type": "progress",
                            "c": c,
                            "total": total,
                            "increment": increment,
                            "is_resume": is_resume,
                        })

                    status = tts.generate_chapter_audio(
                        msg.get("text", ""),
                        msg["output_path"],
                        ref_audio_path=msg.get("ref_audio_path"),
                        progress_callback=_progress_cb,
                        is_paused_callback=pause_event.is_set,
                        pacing_params=msg.get("pacing_params"),
                        mode=msg.get("mode", "standard"),
                        num_workers=msg.get("num_workers", 1),
                        precomputed_chunks=msg.get("precomputed_chunks"),
                        chapter_title=msg.get("chapter_title"),
                    )
                    cmd_conn.send({"type": "result", "ok": True, "status": status})
                except Exception as e:
                    cmd_conn.send({
                        "type": "result",
                        "ok": False,
                        "exc_type": type(e).__name__,
                        "error": str(e),
                        "traceback": traceback.format_exc(),
                    })

            elif cmd == "generate_script":
                try:
                    if tts is None:
                        raise RuntimeError("TTS model not initialized in worker.")

                    qa_mode = str(msg.get("qa_mode", "fast")).lower()
                    verifier = None
                    if qa_mode != "off":
                        if not hasattr(tts, "_whisper_verifier"):
                            from qa_gate import WhisperVerifier
                            tts._whisper_verifier = WhisperVerifier(model_name="openai/whisper-base.en")
                        verifier = tts._whisper_verifier

                    def _s_progress_cb(c, total, increment=False, stage=None):
                        cmd_conn.send({
                            "type": "progress",
                            "c": c,
                            "total": total,
                            "increment": increment,
                            "stage": stage,
                        })

                    status, qa_report = tts.generate_script_audio(
                        msg.get("script_entries") or [],
                        msg.get("voice_map") or {},
                        msg["output_path"],
                        default_ref_audio_path=msg.get("default_ref_audio_path"),
                        progress_callback=_s_progress_cb,
                        is_paused_callback=pause_event.is_set,
                        mode=msg.get("mode", "standard"),
                        num_workers=msg.get("num_workers", 1),
                        qa_max_retries=msg.get("qa_max_retries", 2),
                        verifier=verifier,
                        qa_mode=qa_mode,
                        context_padding=bool(msg.get("context_padding", True)),
                        segment_cache_dir=msg.get("segment_cache_dir"),
                    )
                    cmd_conn.send({"type": "result", "ok": True, "status": status, "qa_report": qa_report})
                except Exception as e:
                    cmd_conn.send({
                        "type": "result",
                        "ok": False,
                        "exc_type": type(e).__name__,
                        "error": str(e),
                        "traceback": traceback.format_exc(),
                    })

            elif cmd == "shutdown":
                shutdown_event.set()
                if tts is not None:
                    try:
                        tts.unload()
                    except Exception:
                        pass
                    tts = None
                try:
                    cmd_conn.send({"type": "result", "ok": True})
                except Exception:
                    pass
                break
    finally:
        shutdown_event.set()
        if tts is not None:
            try:
                tts.unload()
            except Exception:
                pass
        for conn in (cmd_conn, ctrl_conn):
            try:
                conn.close()
            except Exception:
                pass


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.stderr.write("Usage: python tts_worker.py <pipe_address>\n")
        sys.exit(2)
    _worker_main(sys.argv[1])
