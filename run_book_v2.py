"""CLI runner for generating chapters of 'Mother of Learning Full-Cast v2'
using Director Script JSONs, tiered voice casting, Whisper QA gate,
Context Padding, smart edge trimming, and studio M4B mastering.

Examples:
  # Generate single test chapter (Chapter 1: Good Morning Brother)
  .\\venv_cuda\\Scripts\\python.exe run_book_v2.py --chapter 1 --whisper-qa

  # Nightly batch run across all chapters (resumable, skips existing WAVs)
  .\\venv_cuda\\Scripts\\python.exe run_book_v2.py --all --whisper-qa --build-m4b
"""

import argparse
import json
import os
import time

from m4b_builder import build_m4b
from progress_manager import (
    PRESETS_DIR,
    get_project_dir,
    load_chapter_script,
    load_chapters,
    load_characters,
    load_voice_map,
    save_qa_report,
)
from qa_gate import WhisperVerifier
from script_director import build_casting_passport, resolve_voice_assignments
from tts_generator import TTSGenerator

BOOK_TITLE = "Mother of Learning Full-Cast v2"


def _resolve_preset_paths(voice_map_names):
    """Turn preset filenames (including subdirs like wtc_harvested/...) into absolute paths."""
    resolved = {}
    for spk, rel in voice_map_names.items():
        if not rel or rel == "Default Voice":
            continue
        p = os.path.join(PRESETS_DIR, rel)
        if os.path.exists(p):
            resolved[spk] = p
        else:
            print(f"  Warning: preset not found for '{spk}': {p}")
    return resolved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--book", default=BOOK_TITLE)
    parser.add_argument("--chapter", type=int, default=None, help="Single chapter index (0-based; 1 = Ch.1 Good Morning Brother)")
    parser.add_argument("--all", action="store_true", help="Generate all chapters sequentially (resumable)")
    parser.add_argument("--whisper-qa", action="store_true", help="Enable Whisper ASR verification per segment")
    parser.add_argument("--qa-mode", default="fast", choices=["off", "fast", "strict"])
    parser.add_argument("--workers", type=int, default=3, help="Number of parallel GPU workers (auto-capped by VRAM)")
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--mode", default="turbo", choices=["standard", "turbo"])
    parser.add_argument("--build-m4b", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    pdir = get_project_dir(args.book)
    chapters = load_chapters(args.book) or []
    characters = load_characters(args.book)
    raw_voice_map = load_voice_map(args.book)

    if not chapters:
        raise SystemExit(f"No chapters found in project '{args.book}'. Run build_book_scripts.py first.")

    if args.all:
        indices = list(range(len(chapters)))
    elif args.chapter is not None:
        indices = [args.chapter]
    else:
        indices = [1]  # Default: Chapter 1 test run

    verifier = WhisperVerifier(model_name="openai/whisper-base.en") if args.whisper_qa else None
    tts = TTSGenerator(device="cuda", model_type="original")

    narrator_rel = raw_voice_map.get("narrator")
    narrator_path = os.path.join(PRESETS_DIR, narrator_rel) if narrator_rel else None
    gen_m = os.path.join(PRESETS_DIR, raw_voice_map["__generic_male__"]) if raw_voice_map.get("__generic_male__") else None
    gen_f = os.path.join(PRESETS_DIR, raw_voice_map["__generic_female__"]) if raw_voice_map.get("__generic_female__") else None

    for idx in indices:
        title = chapters[idx]
        out_wav = os.path.join(pdir, f"chapter_{idx:04d}.wav")
        if os.path.exists(out_wav) and not args.overwrite:
            print(f"[skip] {idx:03d} {title} (already exists)")
            continue

        script_data = load_chapter_script(args.book, title)
        if not script_data:
            print(f"[skip] {idx:03d} {title} (no script JSON)")
            continue

        passport = build_casting_passport(script_data)
        user_paths = _resolve_preset_paths({k: v for k, v in raw_voice_map.items() if not k.startswith("__")})
        final_voice_map = resolve_voice_assignments(
            passport,
            user_voice_map=user_paths,
            narrator_voice=narrator_path if (narrator_path and os.path.exists(narrator_path)) else None,
            generic_male_voice=gen_m if (gen_m and os.path.exists(gen_m)) else None,
            generic_female_voice=gen_f if (gen_f and os.path.exists(gen_f)) else None,
        )

        # Also create mastered preview m4a for single-chapter test runs
        t0 = time.time()
        print(f"\n=== [{idx:03d}/{len(chapters)-1}] Generating: {title} ({len(script_data['script'])} segments) ===")

        def _prog(done, total):
            if done == 1 or done % 15 == 0 or done == total:
                print(f"  progress: {done}/{total} ({done / total * 100:.0f}%)")

        seg_cache = os.path.join(pdir, "scripts_audio", f"ch_{idx:04d}")
        status, qa_report = tts.generate_script_audio(
            script_entries=script_data["script"],
            voice_map=final_voice_map,
            output_path=out_wav,
            default_ref_audio_path=narrator_path if (narrator_path and os.path.exists(narrator_path)) else None,
            progress_callback=_prog,
            mode=args.mode,
            num_workers=args.workers,
            qa_max_retries=args.max_retries,
            verifier=verifier,
            qa_mode=args.qa_mode if args.whisper_qa else "off",
            context_padding=True,
            segment_cache_dir=seg_cache,
        )
        qa_report["chapter_title"] = title
        qa_report["elapsed_s"] = round(time.time() - t0, 1)
        qa_report["status"] = status
        save_qa_report(args.book, title, qa_report)
        print(f"  status={status} | elapsed={qa_report['elapsed_s']}s | needs_review={qa_report.get('needs_review_count', 0)}")

    if args.build_m4b:
        ch_wavs = [
            (chapters[i], os.path.join(pdir, f"chapter_{i:04d}.wav"))
            for i in range(len(chapters))
            if os.path.exists(os.path.join(pdir, f"chapter_{i:04d}.wav"))
        ]
        if ch_wavs:
            out_m4b = os.path.join(pdir, f"{args.book}.m4b")
            build_m4b(ch_wavs, args.book, out_m4b, author="nobody103", mastering=True, sample_rate=44100, bitrate="128k")


if __name__ == "__main__":
    main()
