import argparse
import os
import sys
from epub_parser import extract_chapters_from_epub
from m4b_builder import build_m4b
from tts_generator import TTSGenerator


def main():
    parser = argparse.ArgumentParser(description="Audiobook Generator with Chatterbox TTS")
    parser.add_argument("epub", help="Path to the EPUB file")
    parser.add_argument("--voice", help="Path to the reference audio file (optional)", default=None)
    parser.add_argument("--output", help="Output m4b file path", default="audiobook.m4b")
    parser.add_argument(
        "--model",
        choices=["original", "turbo"],
        default="original",
        help="TTS model architecture to use ('original' 500M or 'turbo' 350M)",
    )
    args = parser.parse_args()

    epub_path = args.epub
    if not os.path.exists(epub_path):
        print(f"Error: EPUB file not found at {epub_path}")
        sys.exit(1)

    print(f"Starting audiobook generation for: {epub_path}")
    book_title = os.path.basename(epub_path).replace(".epub", "")

    print("\n[1/3] Extracting text from EPUB...")
    chapters = extract_chapters_from_epub(epub_path)
    print(f"Found {len(chapters)} chapters.")
    if not chapters:
        print("No readable chapters found.")
        sys.exit(1)

    print("\n[2/3] Generating audio for chapters...")
    tts = TTSGenerator(model_type=args.model)
    chapter_wavs = []

    for i, chapter in enumerate(chapters):
        title = chapter['title']
        text = chapter['text']
        print(f"Processing Chapter {i + 1}/{len(chapters)}: {title}")

        out_wav = f"temp_chapter_{i}.wav"
        status = tts.generate_chapter_audio(text, out_wav, ref_audio_path=args.voice, chapter_title=title)
        if status == "SUCCESS":
            chapter_wavs.append((title, out_wav))
        else:
            print(f"Skipping chapter {title} due to generation status: {status}")

    print("\n[3/3] Compiling final M4B audiobook...")
    output_m4b = args.output
    build_m4b(chapter_wavs, book_title, output_m4b)

    print("\nAll done!")


if __name__ == "__main__":
    main()
