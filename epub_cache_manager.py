import json
import os
from ebooklib import epub
from epub_parser import extract_chapters_from_epub, extract_metadata_from_epub


def get_cached_epub_data(epub_path, project_dir):
    """
    Get parsed metadata and chapters for an EPUB file.
    Uses parsed_structure.json inside the project directory as a disk cache.
    Re-parses the EPUB only if it has been modified.
    """
    cache_path = os.path.join(project_dir, "parsed_structure.json")

    try:
        current_mtime = os.path.getmtime(epub_path)
    except OSError:
        current_mtime = None

    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            # Check if cache is valid by comparing the cached modification time
            if data.get("epub_mtime") == current_mtime:
                return data.get("meta_title"), data.get("meta_author"), data.get("chapters", [])
        except Exception as e:
            print(f"Warning: Failed to load parsed cache at {cache_path}: {e}")

    # Cache is invalid or doesn't exist, parse the EPUB once from scratch
    print(f"Parsing EPUB: {epub_path} (Cache miss/invalid)...")
    book = epub.read_epub(epub_path)
    chapters = extract_chapters_from_epub(book)
    meta_title, meta_author = extract_metadata_from_epub(book)

    # Save to disk cache
    try:
        cache_data = {
            "epub_mtime": current_mtime,
            "meta_title": meta_title,
            "meta_author": meta_author,
            "chapters": chapters,
        }
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(cache_data, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"Warning: Failed to write parsed cache to {cache_path}: {e}")

    return meta_title, meta_author, chapters
