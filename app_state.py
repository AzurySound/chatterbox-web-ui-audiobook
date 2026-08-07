import os
from epub_cache_manager import get_cached_epub_data

class AppState:
    """Singleton state manager for the Chatterbox Web UI."""
    def __init__(self):
        self._tts = None
        self.is_paused = False
        self.pause_after_chapter = False
        self._epub_cache = {}  # {(path, mtime): chapters_list}

    def get_tts(self):
        """Lazy-load the TTS model only when needed to save VRAM on boot."""
        if self._tts is None:
            print("Initializing TTS Model for Web UI (Lazy Load)...")
            from tts_generator import TTSGenerator
            self._tts = TTSGenerator(device="cuda")
        return self._tts

    def pause_generation(self):
        self.is_paused = True
        return "⏸️ Pausing... The generation will stop safely after the current chunk finishes."
        
    def pause_chapter_generation(self):
        self.pause_after_chapter = True
        return "⏸️ Will pause generation after the current chapter finishes."

    def check_paused(self):
        return self.is_paused

    def check_pause_after_chapter(self):
        return self.pause_after_chapter

    def resume_generation(self):
        self.is_paused = False
        self.pause_after_chapter = False

    def get_chapters_cached(self, epub_path):
        """Return parsed chapters, using disk cache and falling back to memory cache."""
        try:
            mtime = os.path.getmtime(epub_path)
        except OSError:
            mtime = None
        key = (epub_path, mtime)
        if key not in self._epub_cache:
            self._epub_cache.clear()  # Only keep the most recent book in memory
            pdir = os.path.dirname(epub_path)
            _, _, chapters = get_cached_epub_data(epub_path, pdir)
            self._epub_cache[key] = chapters
        return self._epub_cache[key]

# Export a singleton instance
app_state = AppState()
