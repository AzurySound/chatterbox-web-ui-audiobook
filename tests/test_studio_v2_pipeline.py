import json
import os
import tempfile
import unittest
import numpy as np
import soundfile as sf

from audio_postprocess import (
    compute_contextual_pause_ms,
    make_room_tone,
    normalize_reference_audio,
    normalize_rms,
    smart_trim_edges,
)
from qa_gate import (
    build_context_padded_text,
    compute_wer_approx,
    evaluate_chunk,
    should_context_pad,
    strip_leading_anchor_by_pause,
)
from script_director import (
    build_casting_passport,
    build_director_prompt,
    merge_adjacent_same_speaker,
    parse_and_validate_script,
    resolve_voice_assignments,
)


class _FakeVerifier:
    def __init__(self, text):
        self.text = text

    def transcribe(self, wav, sr):
        return self.text


class TestAudioPostprocess(unittest.TestCase):
    def test_normalize_rms_and_peak_limit(self):
        sr = 24000
        t = np.linspace(0, 1.0, sr, dtype=np.float32)
        loud = 0.9 * np.sin(2 * np.pi * 220 * t)
        norm = normalize_rms(loud, target_rms_db=-23.0, peak_limit_db=-3.0)
        rms_db = 20.0 * np.log10(np.sqrt(np.mean(norm ** 2)))
        self.assertAlmostEqual(rms_db, -23.0, delta=0.5)
        self.assertLessEqual(float(np.max(np.abs(norm))), 10.0 ** (-3.0 / 20.0) + 1e-4)

    def test_normalize_reference_audio_caches_without_modifying_source(self):
        sr = 24000
        t = np.linspace(0, 1.0, sr, dtype=np.float32)
        sig = 0.8 * np.sin(2 * np.pi * 300 * t)
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "loud_ref.wav")
            cache = os.path.join(td, "cache")
            sf.write(src, sig, sr)
            out1 = normalize_reference_audio(src, cache_dir=cache)
            out2 = normalize_reference_audio(src, cache_dir=cache)
            self.assertEqual(out1, out2)
            self.assertNotEqual(os.path.abspath(out1), os.path.abspath(src))
            y, _ = sf.read(out1, dtype="float32")
            rms_db = 20.0 * np.log10(np.sqrt(np.mean(y ** 2)))
            self.assertAlmostEqual(rms_db, -23.0, delta=0.5)

    def test_smart_trim_edges_strips_isolated_click_islands(self):
        sr = 24000
        sil_short = np.zeros(int(sr * 0.25), dtype=np.float32)
        click = 0.25 * np.ones(int(sr * 0.04), dtype=np.float32)
        t = np.linspace(0, 0.8, int(sr * 0.8), dtype=np.float32)
        speech = 0.35 * np.sin(2 * np.pi * 240 * t)
        wav = np.concatenate([sil_short, click, sil_short, speech, sil_short, click, sil_short])
        trimmed, rm_s, rm_e = smart_trim_edges(wav, sr)
        self.assertEqual(rm_s, 1)
        self.assertEqual(rm_e, 1)
        self.assertLess(len(trimmed), int(sr * 1.0))
        self.assertGreater(len(trimmed), int(sr * 0.75))

    def test_room_tone_is_quiet_and_nonzero(self):
        rt = make_room_tone(24000, level_db=-62.0, seed=1)
        rms_db = 20.0 * np.log10(np.sqrt(np.mean(rt ** 2)))
        self.assertAlmostEqual(rms_db, -62.0, delta=0.5)
        self.assertGreater(float(np.max(np.abs(rt))), 0.0)

    def test_contextual_pause_differentiation(self):
        p_switch = compute_contextual_pause_ms("Hello.", "Hi.", same_speaker=False, jitter_ms=0)
        p_sent = compute_contextual_pause_ms("He walked.", "She looked.", same_speaker=True, jitter_ms=0)
        p_para = compute_contextual_pause_ms("Done.", "Next.", is_paragraph_break=True, jitter_ms=0)
        p_scene = compute_contextual_pause_ms("End.", "Later.", is_scene_break=True, jitter_ms=0)
        self.assertLess(p_switch, p_sent)
        self.assertLess(p_sent, p_para)
        self.assertLess(p_para, p_scene)

    def test_apply_role_fx_pure_dsp(self):
        from audio_postprocess import apply_role_fx
        sr = 24000
        t = np.linspace(0, 0.5, int(sr * 0.5), dtype=np.float32)
        sig = 0.3 * np.sin(2 * np.pi * 440 * t)
        for role in ("system", "internal_thought"):
            out = apply_role_fx(sig, sr, role)
            self.assertEqual(out.shape, sig.shape)
            self.assertEqual(out.dtype, np.float32)
            self.assertGreater(float(np.max(np.abs(out))), 0.05)

    def test_whisper_fast_resample_24k_to_16k(self):
        from qa_gate import WhisperVerifier
        sr = 24000
        t = np.linspace(0, 1.0, sr, dtype=np.float32)
        sig = 0.25 * np.sin(2 * np.pi * 300 * t)
        out = WhisperVerifier._to_16k(sig, sr)
        self.assertEqual(len(out), 16000)
        self.assertEqual(out.dtype, np.float32)


class TestQAGate(unittest.TestCase):
    def _tone(self, dur_s=1.0, amp=0.25, sr=24000):
        t = np.linspace(0, dur_s, int(sr * dur_s), dtype=np.float32)
        return amp * np.sin(2 * np.pi * 220 * t)

    def test_evaluate_chunk_detects_clipping(self):
        sr = 24000
        y = self._tone(dur_s=1.5, amp=0.25, sr=sr)
        y[500:505] = 0.995
        res = evaluate_chunk(y, sr, "This is a clean normal test sentence.")
        self.assertFalse(res.passed)
        self.assertTrue(any("CLIPPED" in i for i in res.issues))

    def test_evaluate_chunk_catches_short_word_hallucination(self):
        sr = 24000
        y = self._tone(dur_s=0.6, amp=0.25, sr=sr)
        res = evaluate_chunk(y, sr, "Advice?", verifier=_FakeVerifier("Guidedies."))
        self.assertFalse(res.passed)
        self.assertTrue(any("ASR_MISMATCH" in i for i in res.issues))

    def test_evaluate_chunk_passes_clean_speech(self):
        sr = 24000
        text = "The knock on my door was a timid one."
        y = self._tone(dur_s=2.0, amp=0.25, sr=sr)
        res = evaluate_chunk(y, sr, text, verifier=_FakeVerifier(text))
        self.assertTrue(res.passed)
        self.assertEqual(res.metrics["wer"], 0.0)

    def test_context_padding_and_strip(self):
        self.assertTrue(should_context_pad("Advice?"))
        self.assertFalse(should_context_pad("The knock on my door was a timid one."))
        self.assertEqual(build_context_padded_text("Advice?", prefix="Well."), "Well. Advice?")

        sr = 24000
        anchor = self._tone(dur_s=0.4, amp=0.3, sr=sr)
        pause = np.zeros(int(sr * 0.2), dtype=np.float32)
        target = self._tone(dur_s=0.55, amp=0.3, sr=sr)
        stripped = strip_leading_anchor_by_pause(np.concatenate([anchor, pause, target]), sr)
        self.assertAlmostEqual(len(stripped) / sr, 0.55, delta=0.06)

    def test_wer_approx(self):
        self.assertEqual(compute_wer_approx("I... why?", "I. Why?"), 0.0)
        self.assertEqual(compute_wer_approx("What\u2019s wrong with this?", "What's wrong with this?"), 0.0)
        self.assertEqual(compute_wer_approx("1. Good Morning Brother", "One. Good morning, brother."), 0.0)
        self.assertEqual(compute_wer_approx("Advice?", "Guidedies."), 1.0)

    def test_qa_mode_selection(self):
        from qa_gate import should_run_whisper
        self.assertFalse(should_run_whisper("Advice?", qa_mode="off"))
        self.assertTrue(should_run_whisper("Advice?", qa_mode="fast"))
        self.assertFalse(should_run_whisper("This is a long, healthy narration sentence that passes rate checks.", qa_mode="fast"))
        self.assertTrue(should_run_whisper("This is a long, healthy narration sentence that passes rate checks.", qa_mode="strict"))
        self.assertTrue(should_run_whisper("Long sentence", qa_mode="fast", has_audio_issue=True))

    def test_presets_recursive_hidden_and_traversal_guard(self):
        from progress_manager import get_presets, safe_preset_path
        from studio_service import validate_preset_name
        presets = get_presets()
        self.assertIn("Default Voice", presets)
        self.assertIn("samharris.mp3", presets)
        self.assertTrue(any(p.startswith("wtc_harvested/") for p in presets))
        self.assertEqual(validate_preset_name("wtc_harvested/wtc_narrator.wav"), "wtc_harvested/wtc_narrator.wav")
        with self.assertRaises(ValueError):
            validate_preset_name("../secret.wav")
        with self.assertRaises(ValueError):
            safe_preset_path("../../etc/passwd")

    def test_static_js_syntax(self):
        import shutil, subprocess
        node = shutil.which("node")
        if not node:
            self.skipTest("node not available")
        for js in ("static/app.js", "static/director.js", "static/voice_studio.js"):
            res = subprocess.run([node, "--check", js], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, msg=f"JS syntax error in {js}:\n{res.stderr}")


class TestScriptDirector(unittest.TestCase):
    def test_prompt_and_parse_roundtrip(self):
        prompt = build_director_prompt(
            "Hello world.",
            known_characters={"valencia": {"gender": "female", "note": "quiet"}},
            chapter_title="Chapter 139",
        )
        self.assertIn("valencia", prompt)
        self.assertIn("Chapter 139", prompt)

        raw = """```json
        {
          "characters": {
            "narrator": {"gender": "male", "note": "POV"},
            "valencia": {"gender": "female", "note": "quiet"},
            "minor_guard": {"gender": "male", "note": "background"},
            "random_voice": {"gender": "unknown", "note": ""}
          },
          "script": [
            {"speaker": "narrator", "role": "narration", "emotion": "calm", "pause_ms": 400, "text": "The door opened."},
            {"speaker": "narrator", "role": "narration", "emotion": "calm", "pause_ms": 500, "text": "I looked up."},
            {"speaker": "valencia", "role": "dialogue", "emotion": "whisper", "pause_ms": 300, "text": "No devils."},
            {"speaker": "minor_guard", "role": "dialogue", "emotion": "neutral", "pause_ms": 300, "text": "Halt."},
            {"speaker": "random_voice", "role": "dialogue", "emotion": "neutral", "pause_ms": 300, "text": "Hey."}
          ]
        }
        ```"""
        parsed = parse_and_validate_script(raw)
        merged = merge_adjacent_same_speaker(parsed["script"])
        self.assertEqual(len(merged), 4)
        self.assertEqual(merged[0]["text"], "The door opened. I looked up.")

        passport = build_casting_passport(parsed, min_tier1_share=0.20)
        resolved = resolve_voice_assignments(
            passport,
            user_voice_map={"valencia": "jennifer.wav"},
            narrator_voice="eric.wav",
            generic_male_voice="generic_m.wav",
            generic_female_voice="generic_f.wav",
        )
        self.assertEqual(resolved["narrator"], "eric.wav")
        self.assertEqual(resolved["valencia"], "jennifer.wav")
        self.assertEqual(resolved["minor_guard"], "generic_m.wav")
        self.assertEqual(resolved["random_voice"], "eric.wav")

    def test_auto_assign_voices_respects_gender_lang_exclusions_and_manual(self):
        from script_director import auto_assign_voices

        available = [
            "Default Voice",
            "andronova.mp3",
            "chonishvili.mp3",
            "Jennifer English.mp3",
            "Kerrigan_LoV.mp3",
            "Cate Blanchett.mp3",
            "Ray Porter stereo.mp3",
            "JackSepticEye.mp3",
            "samharris.mp3",
        ]
        meta = {
            "andronova.mp3": {"gender": "female", "lang": "ru"},
            "chonishvili.mp3": {"gender": "male", "lang": "ru"},
            "Jennifer English.mp3": {"gender": "female", "lang": "en"},
            "Kerrigan_LoV.mp3": {"gender": "female", "lang": "en"},
            "Cate Blanchett.mp3": {"gender": "female", "lang": "en"},
            "Ray Porter stereo.mp3": {"gender": "male", "lang": "en"},
            "JackSepticEye.mp3": {"gender": "male", "lang": "en"},
            "samharris.mp3": {"gender": "male", "lang": "en"},
        }
        passport = [
            {"speaker": "narrator", "gender": "male", "share_pct": 60.0},
            {"speaker": "heroine", "gender": "female", "share_pct": 15.0},
            {"speaker": "sister", "gender": "female", "share_pct": 10.0},
            {"speaker": "rival", "gender": "male", "share_pct": 8.0},
        ]
        existing = {"heroine": "Kerrigan_LoV.mp3"}
        excluded = ["Cate Blanchett.mp3", "samharris.mp3"]

        assigned = auto_assign_voices(
            passport,
            available_voices=available,
            presets_meta=meta,
            existing_voice_map=existing,
            excluded_voices=excluded,
            book_lang="en",
        )
        # Manual choice preserved
        self.assertEqual(assigned["heroine"], "Kerrigan_LoV.mp3")
        # Sister gets distinct English female voice (not RU, not excluded, not male)
        self.assertEqual(assigned["sister"], "Jennifer English.mp3")
        # Male roles never receive RU or excluded voices
        self.assertIn(assigned["narrator"], ("Ray Porter stereo.mp3", "JackSepticEye.mp3"))
        self.assertIn(assigned["rival"], ("Ray Porter stereo.mp3", "JackSepticEye.mp3"))
        self.assertNotIn("Cate Blanchett.mp3", assigned.values())
        self.assertNotIn("samharris.mp3", assigned.values())
        self.assertNotIn("andronova.mp3", assigned.values())
        self.assertNotIn("chonishvili.mp3", assigned.values())
        self.assertEqual(assigned["__generic_female__"], "Jennifer English.mp3")


class TestStudioServiceUIContracts(unittest.TestCase):
    def test_script_segment_count_and_qa_summary(self):
        import hashlib
        import studio_service
        import progress_manager

        with tempfile.TemporaryDirectory() as td:
            orig_dir = progress_manager.PROJECTS_DIR
            orig_svc_dir = studio_service.PROJECTS_DIR
            try:
                progress_manager.PROJECTS_DIR = td
                studio_service.PROJECTS_DIR = td
                proj = "UnitTest_UI_Book"
                pdir = progress_manager.get_project_dir(proj)
                title = "1. Test Chapter"
                h = hashlib.md5(title.encode("utf-8")).hexdigest()

                scripts_dir = os.path.join(pdir, "scripts")
                qa_dir = os.path.join(pdir, "qa_reports")
                os.makedirs(scripts_dir, exist_ok=True)
                os.makedirs(qa_dir, exist_ok=True)

                with open(os.path.join(scripts_dir, f"{h}.json"), "w", encoding="utf-8") as f:
                    json.dump({"script": [{"text": "One."}, {"text": " "}, {"text": "Two."}]}, f)
                with open(os.path.join(qa_dir, f"{h}.json"), "w", encoding="utf-8") as f:
                    json.dump({"total_segments": 2, "needs_review_count": 1, "needs_review": [{"index": 1}]}, f)

                self.assertEqual(studio_service._get_script_segment_count(proj, title), 2)
                qa = studio_service._get_qa_summary(proj, title)
                self.assertTrue(qa["has_report"])
                self.assertEqual(qa["needs_review_count"], 1)
                self.assertEqual(qa["total_segments"], 2)

                progress_manager.save_studio_settings(proj, qa_mode="strict", mastering=False)
                st = progress_manager.load_studio_settings(proj)
                self.assertEqual(st["qa_mode"], "strict")
                self.assertFalse(st["mastering"])

                progress_manager.save_studio_settings(proj, qa_mode="bogus")
                self.assertEqual(progress_manager.load_studio_settings(proj)["qa_mode"], "fast")

                # Reset chapter audio test
                wav_path = os.path.join(pdir, "chapter_0000.wav")
                seg_dir = os.path.join(pdir, "scripts_audio", "ch_0000")
                os.makedirs(seg_dir, exist_ok=True)
                with open(wav_path, "wb") as f:
                    f.write(b"RIFF")
                with open(os.path.join(seg_dir, "seg_0000_abcd1234.wav"), "wb") as f:
                    f.write(b"RIFF")

                res1 = studio_service.reset_chapter_audio(proj, 0, clear_segments=False)
                self.assertEqual(res1["removed"], 1)
                self.assertFalse(os.path.exists(wav_path))
                self.assertTrue(os.path.isdir(seg_dir))

                res2 = studio_service.reset_chapter_audio(proj, 0, clear_segments=True)
                self.assertEqual(res2["removed"], 1)
                self.assertFalse(os.path.isdir(seg_dir))

                # Legacy unhashed seg_0000.wav must not be counted as progress
                self.assertIsNone(studio_service._HASHED_SEG_RE.match("seg_0000.wav"))
                self.assertIsNotNone(studio_service._HASHED_SEG_RE.match("seg_0000_abcd1234.wav"))
            finally:
                progress_manager.PROJECTS_DIR = orig_dir
                studio_service.PROJECTS_DIR = orig_svc_dir

    def test_default_room_tone_is_pure_silence(self):
        from audio_postprocess import DEFAULT_ROOM_TONE_DB, make_room_tone
        self.assertIsNone(DEFAULT_ROOM_TONE_DB)
        gap = make_room_tone(1200)
        self.assertEqual(len(gap), 1200)
        self.assertEqual(float(np.max(np.abs(gap))), 0.0)

    def test_llm_director_lossless_and_vocative_guardrail(self):
        from llm_director import attribute_chapter_with_llm, segment_chapter_lossless, validate_and_repair_attributions

        raw = (
            "1. Test\n\n"
            "“Good morning, brother!” she laughed.\n\n"
            "“Kiri, I have to pack. Why don’t you go pester Fortov?”"
        )
        items, refs = segment_chapter_lossless("1. Test", raw)
        self.assertEqual(len(refs), 2)
        self.assertIn("Kiri, I have to pack", refs[1]["text"])

        chars = {
            "narrator": {"gender": "male", "note": "POV"},
            "zorian": {"gender": "male", "note": "MC"},
            "kirielle": {"gender": "female", "note": "sister", "aliases": ["kiri"]},
        }
        # Deliberately feed wrong speaker on vocative line D002
        repaired, warnings = validate_and_repair_attributions(
            refs,
            {1: {"speaker": "kirielle", "emotion": "playful"}, 2: {"speaker": "kirielle", "emotion": "neutral"}},
            chars,
            pov_speaker="zorian",
        )
        self.assertEqual(repaired[1]["speaker"], "kirielle")
        self.assertEqual(repaired[2]["speaker"], "zorian")
        self.assertTrue(any("vocative guardrail" in w for w in warnings))

        # Mock LLM caller roundtrip
        def fake_llm(_prompt):
            return {
                "new_characters": {"train_girl": {"gender": "female", "note": "student"}},
                "attributions": [
                    {"id": 1, "speaker": "kirielle", "emotion": "playful"},
                    {"id": 2, "speaker": "zorian", "emotion": "sad"},
                ],
            }

        validated, updated_chars, w2 = attribute_chapter_with_llm(
            "1. Test", raw, chars, llm_caller=fake_llm
        )
        self.assertEqual(w2, [])
        self.assertIn("train_girl", updated_chars)
        dlgs = [e for e in validated["script"] if e["role"] == "dialogue"]
        self.assertEqual([d["speaker"] for d in dlgs], ["kirielle", "zorian"])

    def test_smart_casting_age_and_note_scoring(self):
        from script_director import auto_assign_voices, infer_character_traits

        t_girl = infer_character_traits({"gender": "female", "note": "crying little girl whose bike fell in creek"})
        self.assertEqual(t_girl["age"], "child")
        self.assertIn("young", t_girl["tags"])

        t_witch = infer_character_traits({"gender": "female", "note": "eccentric old witch"})
        self.assertEqual(t_witch["age"], "elder")
        self.assertIn("eccentric", t_witch["tags"])

        available = ["Cherami Leigh as V.mp3", "Tricia Helfer.mp3", "derived/child_girl_bright.wav"]
        meta = {
            "Cherami Leigh as V.mp3": {"gender": "female", "lang": "en", "age": "adult", "tags": ["gritty", "action", "low"], "f0_hz": 153.8},
            "Tricia Helfer.mp3": {"gender": "female", "lang": "en", "age": "elder", "tags": ["mature", "deep", "warm"], "f0_hz": 133.3},
            "derived/child_girl_bright.wav": {"gender": "female", "lang": "en", "age": "child", "tags": ["bright", "young", "soft"], "f0_hz": 252.6},
        }
        chars_meta = {
            "park_girl": {"gender": "female", "note": "crying little girl whose bike fell in creek"},
            "silverlake": {"gender": "female", "note": "eccentric old witch"},
        }
        passport = [
            {"speaker": "park_girl", "gender": "female", "share_pct": 1.0},
            {"speaker": "silverlake", "gender": "female", "share_pct": 5.0},
        ]
        assigned = auto_assign_voices(
            passport,
            available_voices=available,
            presets_meta=meta,
            existing_voice_map={},
            excluded_voices=[],
            book_lang="en",
            characters_meta=chars_meta,
        )
        self.assertEqual(assigned["park_girl"], "derived/child_girl_bright.wav")
        self.assertEqual(assigned["silverlake"], "Tricia Helfer.mp3")

    def test_voice_profiler_and_age_variant_on_synth_wav(self):
        import progress_manager
        import voice_library_tools

        sr = 24000
        t = np.linspace(0, 1.2, int(sr * 1.2), dtype=np.float32)
        sig = 0.25 * np.sin(2 * np.pi * 200.0 * t)

        with tempfile.TemporaryDirectory() as td:
            orig_presets = progress_manager.PRESETS_DIR
            orig_vl_presets = voice_library_tools.PRESETS_DIR
            try:
                progress_manager.PRESETS_DIR = td
                voice_library_tools.PRESETS_DIR = td
                src_path = os.path.join(td, "base_f.wav")
                sf.write(src_path, sig, sr)

                prof = voice_library_tools.profile_voice_file(src_path)
                self.assertIsNotNone(prof["f0_hz"])
                self.assertAlmostEqual(prof["f0_hz"], 200.0, delta=6.0)
                self.assertEqual(prof["suggested_gender"], "female")

                created = voice_library_tools.create_age_variant_preset("base_f.wav", "child_test", preset_style="child_girl")
                self.assertTrue(os.path.isfile(os.path.join(td, "derived", "child_test.wav")))
                self.assertEqual(created["meta"]["age"], "child")
                self.assertGreater(created["meta"]["f0_hz"], 225.0)
            finally:
                progress_manager.PRESETS_DIR = orig_presets
                voice_library_tools.PRESETS_DIR = orig_vl_presets

    def test_tagging_estimator_speed_calibration_and_stop(self):
        from llm_director import (
            _TaggingCancelled,
            attribute_chapter_with_llm,
            estimate_tagging_work,
            load_model_speeds,
            record_model_speed,
        )

        with tempfile.TemporaryDirectory() as td:
            stats_path = os.path.join(td, "llm_speed_stats.json")
            empty_est = estimate_tagging_work(
                [{"title": "Cover", "text": "Just narration, no quotes."}],
                model="qwen2.5:14b",
                stats_path=stats_path,
            )
            self.assertEqual(empty_est["windows"], 0)
            self.assertEqual(empty_est["dialogues"], 0)
            self.assertEqual(empty_est["est_seconds"], 0.0)

            dlg_text = "\n\n".join(f'“Line {i}!” said Zorian.' for i in range(35))
            est1 = estimate_tagging_work(
                [{"title": "Ch 1", "text": dlg_text}],
                model="qwen2.5:14b",
                stats_path=stats_path,
            )
            self.assertEqual(est1["dialogues"], 35)
            self.assertEqual(est1["windows"], 2)
            self.assertGreater(est1["est_seconds"], 0.0)
            self.assertFalse(est1["calibrated"])

            val = record_model_speed("qwen2.5:14b", windows=4, elapsed_sec=10.0, stats_path=stats_path)
            self.assertAlmostEqual(val, 2.5, delta=0.1)
            self.assertAlmostEqual(load_model_speeds(stats_path)["qwen2.5:14b"], 2.5, delta=0.1)

            est2 = estimate_tagging_work(
                [{"title": "Ch 1", "text": dlg_text}],
                model="qwen2.5:14b",
                stats_path=stats_path,
            )
            self.assertTrue(est2["calibrated"])
            self.assertAlmostEqual(est2["est_seconds"], 5.0, delta=0.3)

            # Verify stop_check cancels cleanly
            with self.assertRaises(_TaggingCancelled):
                attribute_chapter_with_llm(
                    "Ch 1",
                    dlg_text,
                    {"narrator": {"gender": "male", "note": ""}, "zorian": {"gender": "male", "note": ""}},
                    llm_caller=lambda _p: {"new_characters": {}, "attributions": []},
                    stop_check=lambda: True,
                )

            # Verify tagged_by is recorded on completed chapter
            validated, _, _ = attribute_chapter_with_llm(
                "Ch 1",
                "“Hi,” said Zorian.",
                {"narrator": {"gender": "male", "note": ""}, "zorian": {"gender": "male", "note": ""}},
                model="qwen2.5:14b",
                llm_caller=lambda _p: {"new_characters": {}, "attributions": [{"id": 1, "speaker": "zorian", "emotion": "neutral"}]},
            )
            self.assertEqual(validated.get("tagged_by"), "llm:qwen2.5:14b")
            self.assertEqual(validated.get("coverage_pct"), 100.0)

    def test_flexible_attribution_parser_quote_fix_and_retry(self):
        from llm_director import _normalize_epub_quotes, _parse_llm_attributions, attribute_chapter_with_llm, segment_chapter_lossless

        # Flexible parser handles list/int, string Dxxx, dict-of-dicts, dict-of-strings, and top-level Dxxx
        a1, nc1 = _parse_llm_attributions({
            "new_characters": {"briam": {"gender": "male", "note": "drake owner"}},
            "attributions": [{"id": "D001", "speaker": "briam", "emotion": "warm"}],
        })
        self.assertEqual(a1[1], {"speaker": "briam", "emotion": "warm"})
        self.assertIn("briam", nc1)

        a2, _ = _parse_llm_attributions({"attributions": {"D002": "ilsa: serious"}})
        self.assertEqual(a2[2], {"speaker": "ilsa", "emotion": "serious"})

        a3, _ = _parse_llm_attributions({"D003": {"speaker": "zach", "emotion": "playful"}})
        self.assertEqual(a3[3], {"speaker": "zach", "emotion": "playful"})

        # EPUB mismatched quote typo normalization
        fixed = _normalize_epub_quotes("“Astro-“ began Zorian. “Wait, planar alignment?”")
        items, refs = segment_chapter_lossless("Ch", fixed)
        self.assertEqual([r["text"] for r in refs], ["Astro-", "Wait, planar alignment?"])
        self.assertTrue(any("began Zorian" in it["text"] for it in items if it["role"] == "narration"))

        # Coverage gate retry fetches missing ID
        calls = {"n": 0}
        def flaky_llm(_p):
            calls["n"] += 1
            if calls["n"] == 1:
                return {"attributions": [{"id": 1, "speaker": "zorian", "emotion": "neutral"}]}
            return {"attributions": [{"id": 2, "speaker": "ilsa", "emotion": "calm"}]}

        raw = "“Hi.”\n\n“Hello,” said Ilsa."
        validated, _, _ = attribute_chapter_with_llm(
            "Ch",
            raw,
            {"narrator": {"gender": "male", "note": ""}, "zorian": {"gender": "male", "note": ""}, "ilsa": {"gender": "female", "note": ""}},
            llm_caller=flaky_llm,
        )
        self.assertEqual(calls["n"], 2)
        self.assertEqual(validated["coverage_pct"], 100.0)

    def test_aliases_from_characters_and_pov_vocative_guardrail(self):
        from llm_director import (
            build_alias_map,
            build_external_tag_only_prompt,
            segment_chapter_lossless,
            validate_and_repair_attributions,
        )

        chars = {
            "narrator": {"gender": "male", "note": "POV"},
            "zorian": {"gender": "male", "note": "MC"},
            "benisek": {"gender": "male", "note": "classmate", "aliases": ["ben"]},
        }
        amap = build_alias_map(chars)
        self.assertEqual(amap["ben"], "benisek")

        raw = "“Zorian! Over here!”\n\n“Hello Ben,” replied Zorian."
        _, refs = segment_chapter_lossless("2. Test", raw)
        # Simulate swapped first pair like qwen2.5:14b did
        repaired, warnings = validate_and_repair_attributions(
            refs,
            {1: {"speaker": "zorian", "emotion": "neutral"}, 2: {"speaker": "benisek", "emotion": "neutral"}},
            chars,
            pov_speaker="zorian",
        )
        self.assertEqual(repaired[1]["speaker"], "benisek")
        self.assertEqual(repaired[2]["speaker"], "zorian")
        self.assertEqual(len(warnings), 2)

        prompt = build_external_tag_only_prompt("2. Test", raw, chars)
        self.assertIn("[D001]", prompt)
        self.assertIn("[aliases: ben]", prompt)

    def test_external_batch_prompt_compact_parser_and_salvage(self):
        from llm_director import (
            build_external_batch_prompt,
            parse_external_batch_response,
            split_chapters_into_batches,
        )

        chapters = [
            {"index": 0, "title": "Cover", "text": "No dialogue here."},
            {"index": 1, "title": "Ch 1", "text": "“One!” said Zorian. “Two!”"},
            {"index": 2, "title": "Ch 2", "text": "“Three!” “Four!” “Five!”"},
        ]
        batches = split_chapters_into_batches(chapters, target_dialogues=3, skip_indices=set())
        self.assertEqual(len(batches), 2)
        self.assertEqual(batches[0]["chapter_indices"], [1])
        self.assertEqual(batches[1]["chapter_indices"], [2])

        chars = {"narrator": {"gender": "male", "note": ""}, "zorian": {"gender": "male", "note": ""}, "benisek": {"gender": "male", "note": ""}}
        p_full = build_external_batch_prompt(chapters[1:], chars, follow_up=False)
        p_follow = build_external_batch_prompt(chapters[1:], chars, follow_up=True)
        self.assertLess(len(p_follow), len(p_full))
        self.assertIn("=== CHAPTER 1:", p_follow)

        # Ultra-compact format with truncation inside second chapter
        truncated = (
            '```json\n'
            '{"new_characters": {"briam": {"gender": "male", "note": "drake"}}, '
            '"chapters": ['
            '{"c": 1, "a": {"1": ["zorian", "playful"], "2": ["benisek", "neutral"]}}, '
            '{"c": 2, "a": {"1": ["zor'
        )
        res = parse_external_batch_response(truncated)
        self.assertTrue(res["truncated"])
        self.assertIn("briam", res["new_characters"])
        self.assertEqual(len(res["chapters"]), 1)
        self.assertEqual(res["chapters"][0]["chapter_idx"], 1)
        self.assertEqual(res["chapters"][0]["attributions"][1], {"speaker": "zorian", "emotion": "playful"})
        self.assertEqual(res["chapters"][0]["attributions"][2], {"speaker": "benisek", "emotion": "neutral"})


if __name__ == "__main__":
    unittest.main()
