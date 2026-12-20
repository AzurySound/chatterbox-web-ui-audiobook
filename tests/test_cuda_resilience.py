import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import soundfile as sf

# Ensure repository root is importable when running unittest from any cwd
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import app_state as app_state_mod
import project_controller
import tts_generator


class TestChunkingAndErrorDetection(unittest.TestCase):
    def test_cpu_chunk_helpers_match_tts_generator_methods(self):
        text = "First sentence here. Second sentence follows!\n\nA standalone short paragraph."
        cpu_chunks = tts_generator.chunk_text(text, max_len=40)
        dummy = object.__new__(tts_generator.TTSGenerator)
        self.assertEqual(cpu_chunks, dummy.chunk_text(text, max_len=40))

        chap_chunks = tts_generator.prepare_chapter_chunks("Chapter 1: Intro", text, max_len=60)
        self.assertEqual(chap_chunks, dummy.prepare_chapter_chunks("Chapter 1: Intro", text, max_len=60))
        self.assertEqual(chap_chunks[0], "Chapter 1: Intro")

    def test_is_cuda_fatal_error_positives_and_negatives(self):
        positives = [
            "torch.AcceleratorError: CUDA error: unknown error",
            "ERROR_WORKER_CRASH: GPU worker process terminated unexpectedly (exit code -1073741819).",
            "RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB",
            "CUDA error: device-side assert triggered",
            RuntimeError("cuDNN_STATUS_EXECUTION_FAILED"),
        ]
        for item in positives:
            with self.subTest(item=item):
                self.assertTrue(tts_generator.is_cuda_fatal_error(item))

        negatives = [
            None,
            "",
            "FileNotFoundError: missing epub",
            ValueError("Reference audio 'foo.wav' is too short"),
            "SUCCESS",
        ]
        for item in negatives:
            with self.subTest(item=item):
                self.assertFalse(tts_generator.is_cuda_fatal_error(item))


class TestTTSGeneratorCleanupAndVRAMCap(unittest.TestCase):
    def test_unload_calls_gc_before_empty_cache_and_survives_cuda_error(self):
        call_order = []

        dummy = object.__new__(tts_generator.TTSGenerator)
        dummy.workers = ["m0", "m1"]
        dummy.streams = ["s0", "s1"]
        dummy._last_ref_paths = [None, None]
        dummy._default_conds = [None, None]
        dummy.model = "m0"

        def fake_gc():
            call_order.append("gc")

        def fake_empty_cache():
            call_order.append("empty_cache")
            raise RuntimeError("CUDA error: unknown error")

        def fake_ipc_collect():
            call_order.append("ipc_collect")

        with (
            mock.patch.object(tts_generator.gc, "collect", side_effect=fake_gc),
            mock.patch.object(tts_generator.torch.cuda, "is_available", return_value=True),
            mock.patch.object(tts_generator.torch.cuda, "empty_cache", side_effect=fake_empty_cache),
            mock.patch.object(tts_generator.torch.cuda, "ipc_collect", side_effect=fake_ipc_collect),
        ):
            # Must not raise even though empty_cache raises CUDA error
            dummy.unload()

        self.assertIsNone(dummy.model)
        self.assertEqual(dummy.workers, [])
        self.assertEqual(dummy.streams, [])
        self.assertEqual(call_order[:2], ["gc", "empty_cache"])
        self.assertIn("ipc_collect", call_order)

    def test_ensure_workers_caps_on_low_vram_and_trim_workers_frees(self):
        dummy = object.__new__(tts_generator.TTSGenerator)
        dummy.device = "cuda"
        dummy.model_type = "turbo"
        dummy.workers = [mock.MagicMock(conds="c0")]
        dummy.streams = ["s0"]
        dummy._last_ref_paths = [None]
        dummy._default_conds = ["c0"]
        dummy.model = dummy.workers[0]

        loaded_count = [0]

        def fake_load():
            loaded_count[0] += 1
            return mock.MagicMock(conds=f"c{loaded_count[0]}")

        # First extra worker sees 8.0 GB free (8.0 - 2.5 = 5.5 >= 4.0 -> allowed)
        # Second extra worker sees 5.0 GB free (5.0 - 2.5 = 2.5 < 4.0 -> capped!)
        mem_responses = [
            (int(8.0 * 1024**3), int(24 * 1024**3)),
            (int(5.0 * 1024**3), int(24 * 1024**3)),
        ]
        with (
            mock.patch.object(dummy, "_load_model_instance", side_effect=fake_load),
            mock.patch.object(tts_generator.torch.cuda, "is_available", return_value=True),
            mock.patch.object(tts_generator.torch.cuda, "mem_get_info", side_effect=mem_responses),
            mock.patch.object(tts_generator.torch.cuda, "Stream", return_value="s_extra"),
            mock.patch.object(dummy, "_safe_cuda_cleanup"),
        ):
            dummy._ensure_workers(4)
            self.assertEqual(len(dummy.workers), 2)

            dummy._trim_workers(1)
            self.assertEqual(len(dummy.workers), 1)
            self.assertEqual(len(dummy.streams), 1)


class TestAppStateWatchdogAndTDR(unittest.TestCase):
    def test_idle_watchdog_loop_survives_unload_exception(self):
        state = object.__new__(app_state_mod.AppState)
        state._tts = mock.MagicMock()
        state.is_generating = False
        state.idle_timeout = 1.0
        state.last_active_time = 0.0
        state._lock = app_state_mod.threading.Lock()

        class StopLoop(BaseException):
            pass

        sleep_calls = [0]

        def fake_sleep(_sec):
            sleep_calls[0] += 1
            if sleep_calls[0] >= 3:
                raise StopLoop()

        unload_calls = [0]

        def failing_unload():
            unload_calls[0] += 1
            raise RuntimeError("Simulated unload failure")

        with (
            mock.patch.object(app_state_mod.time, "sleep", side_effect=fake_sleep),
            mock.patch.object(state, "_unload_tts_internal", side_effect=failing_unload),
        ):
            with self.assertRaises(StopLoop):
                state._idle_watchdog_loop()

        # Loop executed twice despite failing unload on first iteration
        self.assertEqual(unload_calls[0], 2)

    def test_check_windows_tdr_status_missing_low_and_ok(self):
        if os.name != "nt":
            self.skipTest("Windows-specific winreg TDR test")

        def run_with_values(tdr_val, ddi_val):
            fake_key = mock.MagicMock()
            fake_key.__enter__.return_value = fake_key

            def fake_query(_key, name):
                if name == "TdrDelay":
                    if tdr_val is None:
                        raise FileNotFoundError()
                    return (tdr_val, 4)
                if name == "TdrDdiDelay":
                    if ddi_val is None:
                        raise FileNotFoundError()
                    return (ddi_val, 4)
                raise FileNotFoundError()

            with (
                mock.patch.object(app_state_mod.winreg, "OpenKey", return_value=fake_key),
                mock.patch.object(app_state_mod.winreg, "QueryValueEx", side_effect=fake_query),
            ):
                return app_state_mod.check_windows_tdr_status()

        warn_missing = run_with_values(None, None)
        self.assertIsNotNone(warn_missing)
        self.assertIn("fix_tdr_registry.reg", warn_missing)

        warn_low = run_with_values(10, 60)
        self.assertIsNotNone(warn_low)
        self.assertIn("10s", warn_low)

        ok_high = run_with_values(60, 60)
        self.assertIsNone(ok_high)

    def test_check_windows_pcie_aspm_status_parsing(self):
        if os.name != "nt":
            self.skipTest("Windows-specific powercfg ASPM test")

        fake_max_savings = mock.MagicMock(
            returncode=0,
            stdout="Current AC Power Setting Index: 0x00000002\nCurrent DC Power Setting Index: 0x00000002\n",
        )
        fake_off = mock.MagicMock(
            returncode=0,
            stdout="Current AC Power Setting Index: 0x00000000\nCurrent DC Power Setting Index: 0x00000002\n",
        )
        with mock.patch.object(app_state_mod.subprocess, "run", return_value=fake_max_savings):
            warn = app_state_mod.check_windows_pcie_aspm_status()
            self.assertIsNotNone(warn)
            self.assertIn("Maximum power savings", warn)

        with mock.patch.object(app_state_mod.subprocess, "run", return_value=fake_off):
            self.assertIsNone(app_state_mod.check_windows_pcie_aspm_status())

    def test_select_amp_dtype_prefers_bf16_when_supported(self):
        with (
            mock.patch.object(tts_generator.torch.cuda, "is_available", return_value=True),
            mock.patch.object(tts_generator.torch.cuda, "is_bf16_supported", return_value=True),
        ):
            self.assertEqual(tts_generator._select_amp_dtype(), tts_generator.torch.bfloat16)

        with (
            mock.patch.object(tts_generator.torch.cuda, "is_available", return_value=True),
            mock.patch.object(tts_generator.torch.cuda, "is_bf16_supported", return_value=False),
        ):
            self.assertEqual(tts_generator._select_amp_dtype(), tts_generator.torch.float16)


class TestControllerTDRRecovery(unittest.TestCase):
    def _run_chapter_with_worker(self, pdir, epub_path, chapters, fake_get_tts, fake_unload_tts, num_workers=3):
        with (
            mock.patch.object(project_controller, "CUDA_RECOVERY_COOLDOWN_SEC", 0.02),
            mock.patch.object(project_controller, "get_project_dir", return_value=pdir),
            mock.patch.object(project_controller, "_find_project_epub", return_value=epub_path),
            mock.patch.object(project_controller, "get_project_chapters", return_value=chapters),
            mock.patch.object(project_controller, "load_prelude_settings", return_value={"enabled": False}),
            mock.patch.object(project_controller, "save_voice_setting"),
            mock.patch.object(project_controller, "save_chapters"),
            mock.patch.object(project_controller, "save_dictionary"),
            mock.patch.object(project_controller, "save_pacing"),
            mock.patch.object(project_controller, "resolve_ref_audio", return_value=None),
            mock.patch.object(project_controller, "check_windows_gpu_warnings", return_value=[]),
            mock.patch.object(project_controller.app_state, "get_tts", side_effect=fake_get_tts),
            mock.patch.object(project_controller.app_state, "unload_tts", side_effect=fake_unload_tts),
            mock.patch.object(project_controller.app_state, "set_keep_awake"),
        ):
            return list(
                project_controller.generate_selected_chapters(
                    active_project="TestBook",
                    ref_audio=None,
                    preset_dropdown="Default Voice",
                    auto_compile=False,
                    selected_chapters=["Ch 1"],
                    dict_table=[["", ""]],
                    speed=1.0,
                    chunk_pause=800.0,
                    chapter_pause=1500.0,
                    title_pause=1000.0,
                    gen_mode="🚀 Fast AMP (FP16, Resumable)",
                    num_workers=num_workers,
                    m4b_title="TestBook",
                    m4b_author="Author",
                    model_choice=project_controller.MODEL_TYPE_CHOICES[1],
                )
            )

    def test_generate_selected_chapters_recovers_past_3_resets_when_making_progress(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pdir = os.path.join(tmpdir, "TestBook")
            os.makedirs(pdir, exist_ok=True)
            epub_path = os.path.join(pdir, "book.epub")
            with open(epub_path, "wb") as f:
                f.write(b"fake")

            # 5 chunks total: title + 4 short paragraphs
            text = "Para one.\n\nPara two.\n\nPara three.\n\nPara four."
            chapters = [{"title": "Ch 1", "original_title": "Ch 1", "text": text}]
            chunks = tts_generator.prepare_chapter_chunks("Ch 1", text)
            self.assertEqual(len(chunks), 5)

            recorded_worker_counts = []
            unload_calls = []

            class ProgressingCrashingWorker:
                def __init__(self, attempt_id):
                    self.attempt_id = attempt_id
                    self.model_type = "turbo"
                    self.sr = 24000
                    self._alive = True

                def is_alive(self):
                    return self._alive

                def send_pause(self):
                    pass

                def send_resume(self):
                    pass

                def unload(self):
                    self._alive = False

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
                    recorded_worker_counts.append(num_workers)
                    # Attempts 0..3 each make 1 chunk of new progress before hitting a transient TDR reset
                    if self.attempt_id > 0:
                        progress_callback(self.attempt_id, 5, is_resume=True)
                    if self.attempt_id < 4:
                        progress_callback(self.attempt_id + 1, 5)
                        return "ERROR:\ntorch.AcceleratorError: CUDA error: unknown error"
                    sf.write(output_path, np.zeros(2400, dtype=np.float32), 24000)
                    progress_callback(5, 5)
                    return "SUCCESS"

            spawn_counter = [0]

            def fake_get_tts(model_type="original"):
                idx = spawn_counter[0]
                spawn_counter[0] += 1
                return ProgressingCrashingWorker(idx)

            def fake_unload_tts(force=False):
                unload_calls.append(force)
                return "unloaded"

            outputs = self._run_chapter_with_worker(
                pdir, epub_path, chapters, fake_get_tts, fake_unload_tts, num_workers=3
            )

            # All 4 transient resets (exceeding MAX_CUDA_RECOVERY_ATTEMPTS=3) recovered because progress advanced!
            # Single transient resets after progress keep active_workers at 3 without throttling down to 1.
            self.assertEqual(recorded_worker_counts, [3, 3, 3, 3, 3])
            self.assertEqual(unload_calls, [True, True, True, True])
            self.assertEqual(spawn_counter[0], 5)

            final_curr_bar, final_book_bar, final_log, _, _, _ = outputs[-1]
            self.assertIn("100%", final_curr_bar)
            self.assertIn("100%", final_book_bar)
            self.assertIn("chapter recovery #4", final_log)
            self.assertIn("Generation Session Finished!", final_log)

    def test_generate_selected_chapters_stops_after_3_stalled_failures_and_steps_down_workers(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pdir = os.path.join(tmpdir, "TestBook")
            os.makedirs(pdir, exist_ok=True)
            epub_path = os.path.join(pdir, "book.epub")
            with open(epub_path, "wb") as f:
                f.write(b"fake")

            chapters = [{"title": "Ch 1", "original_title": "Ch 1", "text": "Sentence one. Sentence two."}]
            recorded_worker_counts = []
            unload_calls = []

            class AlwaysStallingWorker:
                def __init__(self):
                    self.model_type = "turbo"
                    self.sr = 24000
                    self._alive = True

                def is_alive(self):
                    return self._alive

                def send_pause(self):
                    pass

                def send_resume(self):
                    pass

                def unload(self):
                    self._alive = False

                def generate_chapter_audio(self, *args, **kwargs):
                    recorded_worker_counts.append(kwargs["num_workers"])
                    # Report pre-existing resumed chunk only (zero new progress!)
                    kwargs["progress_callback"](1, 2, is_resume=True)
                    return "ERROR:\ntorch.AcceleratorError: CUDA error: unknown error"

            def fake_get_tts(model_type="original"):
                return AlwaysStallingWorker()

            def fake_unload_tts(force=False):
                unload_calls.append(force)
                return "unloaded"

            outputs = self._run_chapter_with_worker(
                pdir, epub_path, chapters, fake_get_tts, fake_unload_tts, num_workers=3
            )

            # Initial try (3) -> stall 1 keeps 3 -> stall 2 drops to 2 -> stall 3 drops to 1 -> 4th stall stops!
            self.assertEqual(recorded_worker_counts, [3, 3, 2, 1])
            self.assertEqual(len(unload_calls), 4)
            final_log = outputs[-1][2]
            self.assertIn("Recovery limit reached", final_log)
            self.assertIn("Link State Power Management", final_log)


class TestWorkerClientIPCAndAppStateControl(unittest.TestCase):
    def test_generate_chapter_audio_reports_worker_crash_on_midcall_eof(self):
        from tts_worker import TTSWorkerClient

        client = TTSWorkerClient(model_type="turbo")
        fake_proc = mock.MagicMock()
        fake_proc.poll.side_effect = [None, -1073741819]
        fake_conn = mock.MagicMock()
        fake_conn.poll.side_effect = [False, False]

        client._proc = fake_proc
        client._cmd_conn = fake_conn

        res = client.generate_chapter_audio("Hello world.", "out.wav")
        self.assertTrue(res.startswith("ERROR_WORKER_CRASH"))
        self.assertIn("-1073741819", res)

    def test_pause_resume_and_force_unload_forwarding(self):
        state = object.__new__(app_state_mod.AppState)
        fake_worker = mock.MagicMock()
        fake_worker.is_alive.return_value = True
        state._tts = fake_worker
        state.is_paused = False
        state.pause_after_chapter = False
        state.is_generating = True
        state._lock = app_state_mod.threading.Lock()

        msg = state.pause_generation()
        self.assertTrue(state.is_paused)
        self.assertIn("Pausing", msg)
        fake_worker.send_pause.assert_called_once()

        state.resume_generation()
        self.assertFalse(state.is_paused)
        self.assertFalse(state.pause_after_chapter)
        fake_worker.send_resume.assert_called_once()

        blocked = state.unload_tts(force=False)
        self.assertIn("Cannot unload", blocked)
        fake_worker.unload.assert_not_called()

        forced = state.unload_tts(force=True)
        self.assertIn("unloaded successfully", forced)
        fake_worker.unload.assert_called_once()
        self.assertIsNone(state._tts)


if __name__ == "__main__":
    unittest.main()
