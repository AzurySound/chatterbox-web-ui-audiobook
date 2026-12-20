import os
import re
import subprocess
import soundfile as sf
from audio_postprocess import STUDIO_MASTERING_AF


def get_audio_duration_ms(wav_path):
    """Returns duration in milliseconds."""
    info = sf.info(wav_path)
    return int((info.frames / info.samplerate) * 1000)


def _parse_out_time(line):
    """Parse FFmpeg -progress output line 'out_time=HH:MM:SS.ms' into total seconds."""
    m = re.match(r'out_time=(\d+):(\d+):(\d+)\.(\d+)', line)
    if m:
        h, mi, s, frac = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
        return h * 3600 + mi * 60 + s + frac / 1_000_000
    return None


def _terminal_progress_bar(percent, elapsed_str, total_str, width=30):
    """Print an in-place terminal progress bar using carriage return."""
    filled = int(width * percent / 100)
    bar = '█' * filled + '░' * (width - filled)
    print(f"\r  Encoding M4B: [{bar}] {percent:5.1f}%  {elapsed_str} / {total_str}  ", end='', flush=True)


def _seconds_to_hms(secs):
    """Format seconds as HH:MM:SS."""
    secs = int(secs)
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def build_m4b(
    chapter_wavs,
    book_title,
    output_m4b,
    author="Chatterbox TTS",
    progress_callback=None,
    mastering=True,
    sample_rate=44100,
    bitrate="128k",
):
    """
    Takes a list of tuples (chapter_title, wav_path),
    combines them into an M4B audiobook with named chapter markers.

    Args:
        chapter_wavs:      List of (chapter_title, wav_path) tuples.
        book_title:        Book title for M4B metadata.
        output_m4b:        Output file path.
        author:            Author/artist tag.
        progress_callback: Optional callable(percent: float, elapsed_str: str, total_str: str)
                           called on each FFmpeg progress update.
        mastering:         Apply studio FFmpeg mastering chain (EQ, soft comp, loudnorm -16.4 LUFS).
        sample_rate:       Output AAC sample rate (default 44100 for studio air/clarity).
        bitrate:           Output AAC bitrate (default "128k").
    """
    if not chapter_wavs:
        print("No audio files to combine.")
        return

    # Ensure all paths are absolute so FFmpeg resolves them correctly
    output_m4b = os.path.abspath(output_m4b)
    output_dir = os.path.dirname(output_m4b)

    # 1. Calculate total duration so we can compute progress percentage
    total_ms = sum(get_audio_duration_ms(wav_path) for _, wav_path in chapter_wavs)
    total_secs = total_ms / 1000.0
    total_str = _seconds_to_hms(total_secs)

    # 2. Build concat list in the project directory (not cwd)
    concat_file_path = os.path.join(output_dir, "_concat_list.txt")
    with open(concat_file_path, "w", encoding="utf-8") as f:
        for _, wav_path in chapter_wavs:
            safe_path = os.path.abspath(wav_path).replace('\\', '/')
            f.write(f"file '{safe_path}'\n")

    # 3. Build ffmetadata in the project directory
    metadata_path = os.path.join(output_dir, "_ffmetadata.txt")
    with open(metadata_path, "w", encoding="utf-8") as f:
        f.write(";FFMETADATA1\n")
        f.write(f"title={book_title}\n")
        f.write(f"album={book_title}\n")
        f.write(f"artist={author}\n")
        f.write(f"genre=Audiobook\n")
        f.write(f"media_type=2\n\n")  # iTunes media type 2 = Audiobook

        current_time = 0
        for title, wav_path in chapter_wavs:
            duration = get_audio_duration_ms(wav_path)
            end_time = current_time + duration

            f.write("[CHAPTER]\n")
            f.write("TIMEBASE=1/1000\n")
            f.write(f"START={current_time}\n")
            f.write(f"END={end_time}\n")
            f.write(f"title={title}\n\n")

            current_time = end_time

    # 4. FFmpeg: concat → encode → embed metadata + chapters
    #    -progress pipe:1  → machine-readable progress to stdout
    #    -nostats          → suppress default stderr stats (avoids double output)
    #    -map 0:a          → explicitly select audio from the concat input
    #    -ar 24000         → preserve ChatterboxTTS native sample rate
    #    -b:a 64k          → standard audiobook bitrate
    #    -movflags +faststart → optimise for streaming/podcast apps
    print(f"\n  Starting M4B encoding  ({len(chapter_wavs)} chapters, total {total_str})")
    print()  # blank line so the progress bar has room

    cmd = [
        "ffmpeg", "-y",
        "-f", "concat",
        "-safe", "0",
        "-i", concat_file_path,
        "-i", metadata_path,
        "-map", "0:a",
        "-map_metadata", "1",
        "-map_chapters", "1",
    ]
    if mastering:
        cmd.extend(["-af", STUDIO_MASTERING_AF])
    cmd.extend([
        "-c:a", "aac",
        "-ar", str(int(sample_rate)),
        "-b:a", str(bitrate),
        "-movflags", "+faststart",
        "-progress", "pipe:1",   # write progress key=value pairs to stdout
        "-nostats",               # suppress default stats on stderr
        output_m4b,
    ])

    success = False

    try:
        # Write stderr to a temp file to avoid the classic PIPE deadlock:
        # if we read stdout in a loop and stderr fills its OS buffer, the
        # child process blocks trying to write stderr and we deadlock.
        stderr_file = os.path.join(output_dir, "_ffmpeg_stderr.log")
        with open(stderr_file, "w", encoding="utf-8", errors="replace") as stderr_fh:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=stderr_fh,
                text=True,
                encoding="utf-8",
                errors="replace"
            )

            # Read FFmpeg progress output line by line in real time
            for raw_line in proc.stdout:
                line = raw_line.strip()

                if line.startswith("out_time="):
                    elapsed_secs = _parse_out_time(line)
                    if elapsed_secs is not None and total_secs > 0:
                        percent = min(elapsed_secs / total_secs * 100.0, 100.0)
                        elapsed_str = _seconds_to_hms(elapsed_secs)
                        _terminal_progress_bar(percent, elapsed_str, total_str)
                        if progress_callback:
                            progress_callback(percent, elapsed_str, total_str)

                elif line == "progress=end":
                    _terminal_progress_bar(100.0, total_str, total_str)
                    if progress_callback:
                        progress_callback(100.0, total_str, total_str)

            proc.wait()

        print()  # newline after progress bar

        # Read stderr log for error reporting
        stderr_out = ""
        if os.path.exists(stderr_file):
            with open(stderr_file, "r", encoding="utf-8", errors="replace") as sf_log:
                stderr_out = sf_log.read()
            try:
                os.remove(stderr_file)
            except Exception:
                pass

        if proc.returncode != 0:
            print(f"  ❌ FFmpeg error (exit code {proc.returncode}).")
            if stderr_out:
                print(f"  FFMPEG STDERR:\n{stderr_out}")
        else:
            print(f"  ✅ M4B saved: {output_m4b}")
            success = True

    except FileNotFoundError:
        print("\n  ❌ 'ffmpeg' not found. Please install FFmpeg and add it to PATH.")
    except Exception as e:
        print(f"\n  ❌ Error executing FFmpeg: {e}")
    finally:
        if os.path.exists(concat_file_path):
            os.remove(concat_file_path)
        if os.path.exists(metadata_path):
            os.remove(metadata_path)

    return success


if __name__ == "__main__":
    pass
