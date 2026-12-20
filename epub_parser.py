import os
import re
import urllib.parse
import ebooklib
from ebooklib import epub
from bs4 import BeautifulSoup
from text_utils import replace_redacted_blocks


def _load_book(epub_source):
    if isinstance(epub_source, str):
        return epub.read_epub(epub_source)
    return epub_source


def extract_metadata_from_epub(epub_path):
    """
    Reads an EPUB file (or loaded EpubBook) and extracts its title and author metadata.
    Returns (title, author).
    """
    try:
        book = _load_book(epub_path)

        titles = book.get_metadata('DC', 'title')
        creators = book.get_metadata('DC', 'creator')

        title = titles[0][0] if titles else None
        author = creators[0][0] if creators else None

        # Strip potential garbage
        if title:
            title = title.strip()
        if author:
            author = author.strip()

        return title, author
    except Exception as e:
        raise ValueError(f"Failed to read EPUB metadata from {epub_path}: {e}")


def _build_toc_map(book):
    """
    Recursively traverses book.toc to map normalized href file paths
    to their full hierarchical chapter titles (e.g. 'Part I - Chapter 1: Induction').
    """
    toc_map = {}

    def traverse(toc_list, prefix=""):
        for item in toc_list:
            if isinstance(item, tuple):
                section, subitems = item
                sec_title = getattr(section, 'title', '')
                sec_href = getattr(section, 'href', '')
                clean_sec_title = re.sub(r'\s+', ' ', sec_title).strip() if sec_title else ''
                new_prefix = f"{prefix} - {clean_sec_title}" if prefix and clean_sec_title else (clean_sec_title or prefix)
                if sec_href:
                    process_item(sec_href, new_prefix or clean_sec_title)
                traverse(subitems, new_prefix)
            elif hasattr(item, 'href') and hasattr(item, 'title'):
                title = re.sub(r'\s+', ' ', item.title).strip()
                full_title = f"{prefix} - {title}" if prefix and prefix != title else title
                process_item(item.href, full_title)

    def process_item(href, title):
        if not href or not title:
            return
        parsed = urllib.parse.urlparse(href)
        file_path = urllib.parse.unquote(parsed.path).replace('\\', '/').lstrip('/')
        if file_path and file_path not in toc_map:
            toc_map[file_path] = title

    if hasattr(book, 'toc') and book.toc:
        traverse(book.toc)
    return toc_map


def extract_chapters_from_epub(epub_path):
    """
    Reads an EPUB file (or loaded EpubBook) and extracts text chapter by chapter using a tiered approach:
    1. EPUB Table of Contents (TOC/NCX/NAV) matching
    2. Reading spine chronological order
    3. Multi-heading / semantic class combination (e.g., 'Chapter 1' + 'Induction')
    4. Cleaned filename fallback

    Returns a list of dictionaries containing 'title' and 'text'.
    """
    try:
        book = _load_book(epub_path)
        toc_map = _build_toc_map(book)
        chapters = []

        # Collect document items in reading order (spine)
        spine_items = []
        if hasattr(book, 'spine') and book.spine:
            for item_ref in book.spine:
                item = book.get_item_with_id(item_ref[0])
                if item and item.get_type() == ebooklib.ITEM_DOCUMENT:
                    spine_items.append(item)

        # Fallback if spine is missing/empty
        if not spine_items:
            spine_items = list(book.get_items_of_type(ebooklib.ITEM_DOCUMENT))

        for item in spine_items:
            name = item.get_name()
            content = item.get_content().decode('utf-8', errors='ignore')
            soup = BeautifulSoup(content, 'html.parser')

            # --- Tier 1: Match from TOC map ---
            candidate_title = None
            norm_name = name.replace('\\', '/').lstrip('/')

            for href_key, toc_title in toc_map.items():
                if (
                    norm_name == href_key
                    or norm_name.endswith('/' + href_key)
                    or href_key.endswith('/' + norm_name)
                    or os.path.basename(norm_name) == os.path.basename(href_key)
                ):
                    candidate_title = toc_title
                    break

            # --- Tier 2: Document <title> tag in HTML head ---
            if not candidate_title:
                doc_title = soup.find('title')
                if doc_title and doc_title.get_text(strip=True):
                    t = doc_title.get_text(strip=True)
                    if len(t) < 120 and not t.lower().endswith(('.xhtml', '.html', '.htm', '.xml')):
                        candidate_title = t

            # --- Tier 3: HTML Headings and Semantic Classes ---
            heading_candidates = []
            for h in soup.find_all(['h1', 'h2', 'h3', 'h4']):
                text = h.get_text(separator=' ', strip=True)
                text = re.sub(r'\s+', ' ', text).strip()
                if text and len(text) < 150:
                    heading_candidates.append(text)

            if not heading_candidates:
                for p in soup.find_all(['p', 'div']):
                    classes = " ".join(p.get('class') or []).lower()
                    if any(k in classes for k in ['title', 'chapter', 'heading']) and not any(
                        k in classes for k in ['nav', 'toc', 'copyright', 'author', 'publisher']
                    ):
                        text = p.get_text(separator=' ', strip=True)
                        text = re.sub(r'\s+', ' ', text).strip()
                        if text and 2 < len(text) < 100:
                            heading_candidates.append(text)
                            break

            # Combine composite headings if e.g. "Chapter 1" and "The Beginning"
            html_title = None
            if len(heading_candidates) >= 2:
                h1, h2 = heading_candidates[0], heading_candidates[1]
                # Check if first heading is a short prefix like "Chapter 1" or "Part I"
                if len(h1) < 30 and any(
                    w in h1.lower()
                    for w in [
                        'chapter', 'part', 'book', 'act', 'section', 'episode',
                        'prologue', 'epilogue', '1', '2', '3', '4', '5', '6',
                        '7', '8', '9', '0', 'i', 'ii', 'iii', 'iv', 'v'
                    ]
                ):
                    html_title = f"{h1}: {h2}"
                else:
                    html_title = h1
            elif heading_candidates:
                html_title = heading_candidates[0]

            final_title = candidate_title or html_title

            # --- Tier 4: Cleaned Filename Fallback ---
            if not final_title:
                clean_fn = os.path.splitext(os.path.basename(name))[0]
                clean_fn = re.sub(r'^[\d_-]+', '', clean_fn)
                clean_fn = clean_fn.replace('_', ' ').strip()
                final_title = clean_fn or "Untitled Chapter"

            # Clean up whitespace and redacted blocks in title
            final_title = re.sub(r'\s+', ' ', final_title).strip()
            final_title = replace_redacted_blocks(final_title)

            # Convert <br> tags to newlines
            for br in soup.find_all('br'):
                br.replace_with('\n\n')

            # Append double newlines to the end of block-level elements
            for block in soup.find_all(['p', 'div', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'li', 'blockquote']):
                block.append('\n\n')

            # Extract text without a separator to keep inline tags glued
            text = soup.get_text(separator='')
            text = re.sub(r'\n{3,}', '\n\n', text).strip()
            text = replace_redacted_blocks(text)

            # Only keep chapters that have sufficient text content
            if len(text) > 100:
                chapters.append({
                    'title': final_title,
                    'text': text
                })

        return chapters
    except Exception as e:
        raise ValueError(f"Failed to extract chapters from {epub_path}: {e}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        chapters = extract_chapters_from_epub(sys.argv[1])
        print(f"Extracted {len(chapters)} chapters.")
        for i, ch in enumerate(chapters):
            print(f"Chapter {i+1}: {ch['title']} ({len(ch['text'])} chars)")
