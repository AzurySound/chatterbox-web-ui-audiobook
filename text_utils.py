import datetime
import os
import re

REDACTED_PATTERN = re.compile(r'([█▓▒░■▀▄]+(?:[\s\-]+[█▓▒░■▀▄]+)*)')
REDACTED_WORD_PATTERN = re.compile(r'[█▓▒░■▀▄]+')


def sanitize_filename(name: str, default: str = "Unknown_Project") -> str:
    """Sanitizes a name to safe filesystem characters (alphanumeric, space, '_', '-')."""
    if not name:
        return default
    safe = "".join(c for c in str(name) if c.isalnum() or c in (' ', '_', '-')).rstrip()
    return safe if safe else default


def replace_redacted_blocks(text: str) -> str:
    """
    Finds sequences of block characters (█, ▓, ▒, ░, ■, ▀, ▄) and replaces them
    with '[redacted N words]' or '[redacted 1 word]'.
    """
    if not text:
        return text

    def replacer(match):
        matched_str = match.group(0)
        words = REDACTED_WORD_PATTERN.findall(matched_str)
        count = len(words)
        word_label = 'word' if count == 1 else 'words'
        return f'[redacted {count} {word_label}]'

    return REDACTED_PATTERN.sub(replacer, text)


def normalize_dict_table(dict_data):
    """Normalizes a Gradio Dataframe / pandas DataFrame / list of lists into a list of [orig, repl] rows."""
    if dict_data is None:
        return []
    if hasattr(dict_data, "values"):
        return dict_data.values.tolist()
    if hasattr(dict_data, "to_dict"):
        return dict_data.to_dict(orient="records")
    return dict_data


def apply_dictionary(text: str, dict_data) -> str:
    """Replaces words in text according to the pronunciation dictionary table."""
    if not text or not dict_data:
        return text

    rows = normalize_dict_table(dict_data)
    for row in rows:
        if isinstance(row, (list, tuple)) and len(row) >= 2:
            orig, repl = row[0], row[1]
            if orig and repl and str(orig).strip():
                escaped = re.escape(str(orig).strip())
                pattern = r'\b' + escaped + r'\b'
                text = re.sub(pattern, str(repl).strip(), text)
    return text


def format_prelude_text(text: str, title: str = "", author: str = "", voice: str = "") -> str:
    """Expands {title}, {author}, {voice}, {year} placeholders in prelude text if present."""
    if not text:
        return ""
    title_str = title.strip() if title and title.strip() else "Untitled Audiobook"
    author_str = author.strip() if author and author.strip() else "an Unknown Author"
    voice_str = os.path.splitext(voice.strip())[0] if voice and voice.strip() and voice.strip() != "Default Voice" else "Default"
    year_str = str(datetime.datetime.now().year)
    return (
        text.replace("{title}", title_str)
            .replace("{author}", author_str)
            .replace("{voice}", voice_str)
            .replace("{year}", year_str)
    )


def get_default_prelude_text(title: str = "", author: str = "", voice: str = "") -> str:
    """Generates the default copyright & credits prelude text."""
    title_str = title.strip() if title and title.strip() else "Untitled Audiobook"
    author_str = author.strip() if author and author.strip() else "an Unknown Author"
    voice_str = voice.strip() if voice and voice.strip() and voice.strip() != "Default Voice" else "Default"
    year_str = str(datetime.datetime.now().year)
    return (
        f"{title_str}, written by {author_str}. "
        f"Narrated by Chatterbox text-to-speech model with a generated voice {voice_str}. "
        f"Copyright {year_str} {author_str}. All rights reserved."
    )
