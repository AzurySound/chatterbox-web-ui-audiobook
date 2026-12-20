import os
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import api_server
import progress_manager
import studio_service


class TestStudioAPI(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.projects_dir = os.path.join(self.tmp.name, "projects")
        self.presets_dir = os.path.join(self.tmp.name, "presets")
        os.makedirs(self.projects_dir, exist_ok=True)
        os.makedirs(self.presets_dir, exist_ok=True)

        # Create a sample project with 2 chapters (1 generated, 1 pending)
        self.proj_id = "SampleBook"
        self.pdir = os.path.join(self.projects_dir, self.proj_id)
        os.makedirs(self.pdir, exist_ok=True)
        with open(os.path.join(self.pdir, "SampleBook.epub"), "wb") as f:
            f.write(b"fake-epub")
        sf.write(os.path.join(self.pdir, "chapter_0000.wav"), np.zeros(24000, dtype=np.float32), 24000)

        self.sample_chapters = [
            {"title": "Chapter 1: Dawn", "text": "The sun rose over the valley."},
            {"title": "Chapter 2: Noon", "text": "Shadows shortened at midday."},
        ]

        self.patches = [
            mock.patch.object(progress_manager, "PROJECTS_DIR", self.projects_dir),
            mock.patch.object(progress_manager, "PRESETS_DIR", self.presets_dir),
            mock.patch.object(studio_service, "PROJECTS_DIR", self.projects_dir),
            mock.patch.object(studio_service, "PRESETS_DIR", self.presets_dir),
            mock.patch.object(
                studio_service.app_state,
                "get_epub_data_cached",
                return_value=("Sample Book", "Jane Doe", self.sample_chapters),
            ),
        ]
        for p in self.patches:
            p.start()
        self.client = TestClient(api_server.app)

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def test_root_serves_html_and_list_projects(self):
        r_idx = self.client.get("/")
        self.assertEqual(r_idx.status_code, 200)
        self.assertIn("Chatterbox Audiobook Studio", r_idx.text)

        r_list = self.client.get("/api/projects")
        self.assertEqual(r_list.status_code, 200)
        projs = r_list.json()["projects"]
        self.assertEqual(len(projs), 1)
        self.assertEqual(projs[0]["id"], "SampleBook")
        self.assertEqual(projs[0]["done_chapters"], 1)
        self.assertEqual(projs[0]["total_chapters"], 2)

    def test_path_traversal_rejected(self):
        r = self.client.get("/api/projects/..%5Csecrets")
        self.assertEqual(r.status_code, 400)

    def test_project_detail_and_settings_round_trip(self):
        r = self.client.get(f"/api/projects/{self.proj_id}")
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertEqual(data["title"], "Sample Book")
        self.assertEqual(data["chapters"][0]["status"], "done")
        self.assertEqual(data["chapters"][1]["status"], "pending")

        r_sel = self.client.put(
            f"/api/projects/{self.proj_id}/chapters/selection",
            json={"selected_indices": [1]},
        )
        self.assertEqual(r_sel.status_code, 200)
        self.assertEqual(r_sel.json()["selected_titles"], ["Chapter 2: Noon"])

        r_edit = self.client.put(
            f"/api/projects/{self.proj_id}/chapters/1",
            json={"title": "Chapter 2: High Noon", "text": "Edited text body."},
        )
        self.assertEqual(r_edit.status_code, 200)
        self.assertEqual(r_edit.json()["title"], "Chapter 2: High Noon")
        self.assertTrue(r_edit.json()["edited"])

        r_dict = self.client.put(
            f"/api/projects/{self.proj_id}/dictionary",
            json={"rows": [["Noon", "Newn"]]},
        )
        self.assertEqual(r_dict.status_code, 200)

        r_pacing = self.client.put(
            f"/api/projects/{self.proj_id}/pacing",
            json={"speed": 1.2, "chunk_pause": 500, "chapter_pause": 1000, "title_pause": 750},
        )
        self.assertEqual(r_pacing.status_code, 200)

        r_set = self.client.put(
            f"/api/projects/{self.proj_id}/settings",
            json={"model_type": "turbo", "mode": "Fast AMP", "num_workers": 2, "auto_compile": False},
        )
        self.assertEqual(r_set.status_code, 200)
        updated = r_set.json()
        self.assertEqual(updated["model_type"], "turbo")
        self.assertEqual(updated["num_workers"], 2)
        self.assertFalse(updated["auto_compile"])

    def test_audio_streaming_and_m4b_download(self):
        r_aud = self.client.get(
            f"/api/projects/{self.proj_id}/audio/0",
            headers={"Range": "bytes=0-1023"},
        )
        self.assertIn(r_aud.status_code, (200, 206))
        self.assertGreater(len(r_aud.content), 0)

        r_missing = self.client.get(f"/api/projects/{self.proj_id}/audio/1")
        self.assertEqual(r_missing.status_code, 404)

    def test_voices_upload_and_gpu_status(self):
        wav_path = os.path.join(self.tmp.name, "voice.wav")
        sf.write(wav_path, np.zeros(24000, dtype=np.float32), 24000)
        with open(wav_path, "rb") as f:
            r_up = self.client.post(
                "/api/voices/presets",
                data={"preset_name": "My Narrator"},
                files={"file": ("voice.wav", f, "audio/wav")},
            )
        self.assertEqual(r_up.status_code, 200)
        self.assertEqual(r_up.json()["name"], "My Narrator.wav")

        r_list = self.client.get("/api/voices")
        self.assertEqual(r_list.status_code, 200)
        names = [v["name"] for v in r_list.json()["voices"]]
        self.assertIn("My Narrator.wav", names)

        r_gpu = self.client.get("/api/gpu/status")
        self.assertEqual(r_gpu.status_code, 200)
        self.assertIn("worker_loaded", r_gpu.json())

    def test_rename_and_delete_project(self):
        r_ren = self.client.patch(f"/api/projects/{self.proj_id}", json={"new_name": "RenamedBook"})
        self.assertEqual(r_ren.status_code, 200)
        self.assertEqual(r_ren.json()["id"], "RenamedBook")

        r_del = self.client.delete("/api/projects/RenamedBook")
        self.assertEqual(r_del.status_code, 200)
        self.assertFalse(os.path.exists(os.path.join(self.projects_dir, "RenamedBook")))

    def test_background_generation_with_cuda_recovery(self):
        calls = [0]

        class FakeWorker:
            def __init__(self):
                self.model_type = "turbo"
                self.sr = 24000

            def is_alive(self):
                return True

            def send_pause(self):
                pass

            def send_resume(self):
                pass

            def unload(self):
                pass

            def generate_chapter_audio(self, text, output_path, progress_callback=None, **kwargs):
                calls[0] += 1
                if calls[0] == 1:
                    progress_callback(1, 2)
                    return "ERROR:\ntorch.AcceleratorError: CUDA error: unknown error"
                progress_callback(1, 2, is_resume=True)
                sf.write(output_path, np.zeros(2400, dtype=np.float32), 24000)
                progress_callback(2, 2)
                return "SUCCESS"

        jm = studio_service.JobManager()
        with (
            mock.patch.object(studio_service, "job_manager", jm),
            mock.patch.object(studio_service, "CUDA_RECOVERY_COOLDOWN_SEC", 0.02),
            mock.patch.object(studio_service.app_state, "get_tts", return_value=FakeWorker()),
            mock.patch.object(studio_service.app_state, "unload_tts"),
            mock.patch.object(studio_service.app_state, "set_keep_awake"),
            mock.patch.object(studio_service, "check_windows_gpu_warnings", return_value=[]),
        ):
            r = self.client.post(
                "/api/generation/start",
                json={"project": self.proj_id, "auto_compile": False, "num_workers": 2},
            )
            self.assertEqual(r.status_code, 200)

            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                st = self.client.get("/api/generation/state").json()
                if st["status"] == "idle":
                    break
                time.sleep(0.05)

            self.assertEqual(calls[0], 2)
            self.assertTrue(os.path.exists(os.path.join(self.pdir, "chapter_0001.wav")))


if __name__ == "__main__":
    unittest.main()
