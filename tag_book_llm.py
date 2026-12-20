"""CLI to run Tag-Only Local LLM Attribution (Ollama) on one or all chapters of a project.

Examples:
    .\\venv_cuda\\Scripts\\python.exe tag_book_llm.py --project "Mother of Learning Full-Cast v2" --chapter 1 --model qwen2.5:14b
    .\\venv_cuda\\Scripts\\python.exe tag_book_llm.py --project "Mother of Learning Full-Cast v2" --all --model gemma4:26b
"""

import argparse
import json
import os
from collections import defaultdict

from llm_director import DEFAULT_OLLAMA_MODEL, DEFAULT_OLLAMA_URL, attribute_chapter_with_llm
from progress_manager import (
    get_project_dir,
    load_chapter_script,
    load_characters,
    load_voice_map,
    save_chapter_script,
    save_characters,
)


def rebuild_book_passport(project: str, chapters: list[dict]):
    pdir = get_project_dir(project)
    chars = load_characters(project)
    voice_map = load_voice_map(project)
    book_char_counts = defaultdict(int)
    book_line_counts = defaultdict(int)
    total_chars = 0
    total_segments = 0

    for ch in chapters:
        sc = load_chapter_script(project, ch["title"])
        if not sc:
            continue
        for item in sc.get("script") or []:
            n = len(item.get("text", ""))
            spk = item.get("speaker", "narrator")
            book_char_counts[spk] += n
            book_line_counts[spk] += 1
            total_chars += n
            total_segments += 1

    passport = []
    for spk, cnt in sorted(book_char_counts.items(), key=lambda kv: kv[1], reverse=True):
        share = cnt / max(total_chars, 1) * 100.0
        passport.append({
            "speaker": spk,
            "gender": chars.get(spk, {}).get("gender", "unknown"),
            "lines": book_line_counts[spk],
            "share_pct": round(share, 2),
            "assigned_voice": voice_map.get(spk, "auto_pool"),
        })

    out_path = os.path.join(pdir, "book_casting_passport.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "book_title": project,
                "total_chapters": len(chapters),
                "total_segments": total_segments,
                "total_chars": total_chars,
                "passport": passport,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    return passport, total_segments


def main():
    parser = argparse.ArgumentParser(description="Tag chapter dialogues using a local Ollama LLM (lossless).")
    parser.add_argument("--project", required=True, help="Project folder name inside projects/")
    parser.add_argument("--chapter", type=int, default=None, help="Chapter index (0-based or matching parsed_structure.json)")
    parser.add_argument("--all", action="store_true", help="Tag all chapters in the project")
    parser.add_argument("--model", default=DEFAULT_OLLAMA_MODEL, help=f"Ollama model tag (default: {DEFAULT_OLLAMA_MODEL})")
    parser.add_argument("--url", default=DEFAULT_OLLAMA_URL, help=f"Ollama base URL (default: {DEFAULT_OLLAMA_URL})")
    parser.add_argument("--pov", default="zorian", help="Main POV speaker ID (default: zorian)")
    args = parser.parse_args()

    pdir = get_project_dir(args.project)
    ps_path = os.path.join(pdir, "parsed_structure.json")
    with open(ps_path, encoding="utf-8") as f:
        chapters = json.load(f)["chapters"]

    if args.all:
        indices = list(range(len(chapters)))
    elif args.chapter is not None:
        if args.chapter < 0 or args.chapter >= len(chapters):
            raise SystemExit(f"Chapter index {args.chapter} out of range (0..{len(chapters) - 1})")
        indices = [args.chapter]
    else:
        raise SystemExit("Specify --chapter N or --all")

    chars = load_characters(args.project)
    for idx in indices:
        ch = chapters[idx]
        title = ch["title"]
        print(f"[{idx + 1}/{len(chapters)}] Tagging '{title}' with {args.model}...")
        validated, chars, warnings = attribute_chapter_with_llm(
            title,
            ch["text"],
            known_characters=chars,
            model=args.model,
            base_url=args.url,
            pov_speaker=args.pov,
            progress_callback=lambda w, t: print(f"  window {w}/{t}"),
        )
        save_characters(args.project, chars)
        save_chapter_script(args.project, title, validated)
        if warnings:
            print(f"  {len(warnings)} guardrail note(s):")
            for w in warnings[:8]:
                print(f"    - {w}")
        print(f"  Saved {len(validated['script'])} segments.")

    passport, total_segs = rebuild_book_passport(args.project, chapters)
    print(f"Updated book_casting_passport.json ({total_segs:,} total segments, {len(passport)} speakers).")


if __name__ == "__main__":
    main()
