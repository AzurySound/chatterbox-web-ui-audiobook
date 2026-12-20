"""Build a clean, brand-new 'Mother of Learning Full-Cast v2' project from scratch
with validated Script JSONs for all 109 chapters, full Character Bible,
Book-Wide Casting Passport (80/20 rule), and hybrid voice_map.json.

Does NOT modify the existing 'Mother of Learning - nobody103' project.
"""

import json
import os
import re
import shutil
from collections import defaultdict

from progress_manager import (
    get_project_dir,
    save_chapter_script,
    save_chapters,
    save_characters,
    save_pacing,
    save_studio_settings,
    save_voice_map,
    save_voice_setting,
)
from script_director import (
    EMOTION_PRESETS,
    build_casting_passport,
    merge_adjacent_same_speaker,
    parse_and_validate_script,
)

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC_PROJ = os.path.join(ROOT, "projects", "Mother of Learning - nobody103")
NEW_BOOK_TITLE = "Mother of Learning Full-Cast v2"

# Comprehensive Character Bible for Mother of Learning (all 109 chapters)
CHARACTERS = {
    "narrator": {"gender": "male", "note": "main POV narrator (Zorian Kazinski)"},
    "zorian": {"gender": "male", "note": "dry, analytical teenage mage"},
    "zach": {"gender": "male", "note": "Zach Noveda, energetic confident time-looper"},
    "kael": {"gender": "male", "note": "Kael, earnest young alchemist"},
    "alanic": {"gender": "male", "note": "Alanic, mature calm mentor"},
    "xvim": {"gender": "male", "note": "Xvim Chao, strict sharp Academy teacher"},
    "daimen": {"gender": "male", "note": "Daimen, accomplished older brother"},
    "ilsa": {"gender": "female", "note": "Ilsa Zileti, mature calm Academy teacher"},
    "taiven": {"gender": "female", "note": "Taiven, adventurous direct friend"},
    "silverlake": {"gender": "female", "note": "Silverlake, eccentric old witch"},
    "kirielle": {"gender": "female", "note": "Kirielle, energetic younger sister"},
    "matriarch": {"gender": "female", "note": "aranea matriarch (telepathy)"},
    "novelty": {"gender": "female", "note": "young aranea (telepathy)"},
    "resolve": {"gender": "female", "note": "Spear of Resolve (telepathy)"},
    "ichl": {"gender": "male", "note": "Ichl, necromancer/invader"},
    "benisek": {"gender": "male", "note": "Benisek, friendly classmate"},
    "haslush": {"gender": "male", "note": "Haslush, veteran mage"},
    "imaya": {"gender": "female", "note": "Imaya, warm older landlady"},
    "tinami": {"gender": "female", "note": "Tinami Aope, composed noble classmate"},
    "mother": {"gender": "female", "note": "Zorian's demanding mother"},
    "raynie": {"gender": "female", "note": "Raynie, shifter girl"},
    "jornak": {"gender": "male", "note": "Jornak, sharp cult leader"},
    "red_robe": {"gender": "male", "note": "mysterious third time-looper"},
    "akoja": {"gender": "female", "note": "Akoja, serious rule-following classmate"},
    "kana": {"gender": "female", "note": "Kana, polite young woman"},
    "lukav": {"gender": "male", "note": "Lukav, academy peer"},
    "sudomir": {"gender": "male", "note": "Sudomir, mayor of Cyoria"},
    "kyron": {"gender": "male", "note": "Kyron, guard captain"},
    "orissa": {"gender": "female", "note": "Orissa, noblewoman"},
    "panaxeth": {"gender": "male", "note": "primordial entity"},
    "fortov": {"gender": "male", "note": "Fortov, older brother"},
    "nora": {"gender": "female", "note": "Nora, academy student"},
    "edwin": {"gender": "male", "note": "Edwin, acquaintance"},
}

SPEAKER_NAMES = [k for k in CHARACTERS if k != "narrator"]
ALIASES = {
    "kiri": "kirielle",
    "little sister": "kirielle",
    "younger sister": "kirielle",
    "mom": "mother",
    "mama": "mother",
    "red robe": "red_robe",
    "miss zulecki": "ilsa",
    "ms. zulecki": "ilsa",
    "teacher": "ilsa",
    "spear of resolve": "resolve",
}
VERBS = r"(?:said|asked|replied|responded|added|continued|nodded|sighed|muttered|snapped|whispered|shouted|laughed|smiled|frowned|shrugged|explained|admitted|interrupted|offered|agreed|warned|suggested|called|exclaimed|answered|murmured|retorted|whined|began|grumbled|yelled|told|sniffed|pleaded|scowled|protested|insisted|tried|stammered|blurted|corrected|mumbled|snorted|groaned)"
TOKEN_PAT = re.compile(r"(\[[^\]]+\]|“[^”]+”|\"[^\"]+\")")


def _find_mentioned_speakers(text_low):
    """Return ordered list of canonical speakers mentioned in text (including aliases)."""
    found = []
    for alias, canon in ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", text_low) and canon not in found:
            found.append(canon)
    for spk in SPEAKER_NAMES:
        token = spk.replace("_", " ")
        if re.search(rf"\b{re.escape(token)}\b", text_low) and spk not in found:
            found.append(spk)
    return found


def _gender_of(spk):
    return str(CHARACTERS.get(spk, {}).get("gender", "unknown")).lower()


def guess_emotion(text, tag_ctx="", is_telepathy=False):
    ctx = (tag_ctx + " " + text).lower()
    if any(w in ctx for w in ("whisper", "murmur", "mutter", "softly", "quietly")):
        return "whisper"
    if any(w in ctx for w in ("shout", "yell", "snap", "angry", "glare", "furious", "snarl", "growl")):
        return "angry"
    if any(w in ctx for w in ("laugh", "grin", "chuckle", "teas", "smirk", "smile", "amused")):
        return "playful"
    if any(w in ctx for w in ("sigh", "sad", "tired", "weary", "regret", "sorrow")):
        return "sad"
    if any(w in ctx for w in ("shock", "gasp", "startl", "surpris", "blink")):
        return "surprised"
    if any(w in ctx for w in ("urg", "warn", "tense", "nervous", "worri", "danger", "panic")):
        return "tense"
    if text.strip().endswith("!"):
        return "surprised"
    if is_telepathy:
        return "serious"
    return "neutral"


def detect_speaker(ctx, last_speaker="zorian", last_male="zorian", last_female=None, lookahead_low="", is_telepathy=False):
    low = ctx.lower()
    if is_telepathy:
        if "matriarch" in low:
            return "matriarch"
        if "novelty" in low:
            return "novelty"
        if "resolve" in low:
            return "resolve"
        if "zorian" in low:
            return "zorian"
        return last_speaker if last_speaker in ("matriarch", "novelty", "resolve", "zorian") else "matriarch"

    # 1. Explicit "verb Alias/Name" or "Alias/Name verb" in local attribution context
    for alias, canon in ALIASES.items():
        if re.search(rf"\b{VERBS}\s+(?:the\s+)?{re.escape(alias)}\b", low) or re.search(rf"\b{re.escape(alias)}\s+(?:\w+\s+)?{VERBS}\b", low):
            return canon
    for spk in SPEAKER_NAMES:
        token = spk.replace("_", " ")
        if re.search(rf"\b{VERBS}\s+(?:the\s+)?{re.escape(token)}\b", low) or re.search(rf"\b{re.escape(token)}\s+(?:\w+\s+)?{VERBS}\b", low):
            return spk

    # 2. Gender-aware pronoun attribution ("she said", "her answer", "he asked")
    is_female_pron = bool(re.search(rf"\b(?:she\s+(?:\w+\s+)?{VERBS}|was\s+her\s+(?:only\s+)?answer|her\s+voice)\b", low))
    is_male_pron = bool(re.search(rf"\bhe\s+(?:\w+\s+)?{VERBS}\b", low))
    if is_female_pron and not is_male_pron:
        if last_female:
            return last_female
        # Lookahead up to 2 paragraphs for the first female character mentioned
        for spk in _find_mentioned_speakers(lookahead_low):
            if _gender_of(spk) == "female":
                return spk
    if is_male_pron and not is_female_pron:
        return last_male or "zorian"

    # 3. Direct mention of a speaker in local tag (avoid picking addressee when possible)
    local_mentions = _find_mentioned_speakers(low)
    if local_mentions:
        return local_mentions[0]

    # 4. Early-scene opening before first name appears ("an annoyingly cheerful voice" + lookahead "little sister")
    if "voice" in low and lookahead_low:
        for spk in _find_mentioned_speakers(lookahead_low):
            if spk != "zorian":
                return spk

    return last_speaker if last_speaker != "narrator" else "zorian"


def split_long(text, max_len=280):
    text = re.sub(r"\s+", " ", (text or "")).strip()
    if not text:
        return []
    if len(text) <= max_len:
        return [text]
    sents = re.split(r"(?<=[.!?])\s+", text)
    out, cur = [], ""
    for s in sents:
        s = s.strip()
        if not s:
            continue
        if not cur:
            cur = s
        elif len(cur) + 1 + len(s) <= max_len:
            cur += " " + s
        else:
            out.append(cur)
            cur = s
    if cur:
        out.append(cur)
    return out


def build_chapter_script(title, raw_text):
    paras = [p.strip() for p in re.split(r"\n\s*\n", raw_text or "") if p.strip()]
    script = [{
        "speaker": "narrator",
        "role": "title",
        "emotion": "calm",
        "pause_ms": 1100,
        "text": title,
    }]
    title_low = title.lower().strip()
    title_stripped = re.sub(r"^\d+\.\s*", "", title_low).strip()
    last_speaker = "zorian"
    last_male = "zorian"
    last_female = None

    for p_idx, p in enumerate(paras):
        low_p = p.lower().strip()
        # Skip duplicate chapter header lines at top ("1. Good Morning Brother", "Good Morning Brother", "Chapter 001")
        if p_idx < 4 and (low_p == title_low or low_p == title_stripped or re.fullmatch(r"chapter\s+\d+", low_p)):
            continue
        if re.fullmatch(r"[-*_~\s]{3,}", p):
            script[-1]["pause_ms"] = 2000
            # Reset scene memory so speakers never leak across scene breaks
            last_speaker = "zorian"
            last_male = "zorian"
            last_female = None
            continue

        lookahead_low = " ".join(paras[p_idx + 1 : p_idx + 3]).lower()
        parts = TOKEN_PAT.split(p)
        narration_ctx = " ".join(pt for pt in parts if pt and pt[0] not in "[“\"")
        para_spk = None

        # Update scene memory of most recently mentioned male/female characters
        for ms in _find_mentioned_speakers(narration_ctx.lower()):
            g = _gender_of(ms)
            if g == "female":
                last_female = ms
            elif g == "male":
                last_male = ms

        for k, part in enumerate(parts):
            pt = part.strip()
            if not pt:
                continue
            is_tele = pt.startswith("[") and pt.endswith("]")
            is_quote = (pt.startswith("“") and pt.endswith("”")) or (pt.startswith('"') and pt.endswith('"'))

            if is_tele or is_quote:
                inner = pt[1:-1].strip()
                if not inner or not any(ch.isalnum() for ch in inner):
                    continue
                local_ctx = ""
                if k + 1 < len(parts) and parts[k + 1].strip() and parts[k + 1].strip()[0] not in "[“\"":
                    local_ctx += " " + parts[k + 1][:140]
                if not local_ctx.strip() and k > 0 and parts[k - 1].strip() and parts[k - 1].strip()[0] not in "[“\"":
                    local_ctx += " " + parts[k - 1][-140:]
                if not local_ctx.strip():
                    local_ctx = narration_ctx

                spk = detect_speaker(
                    local_ctx,
                    last_speaker=para_spk or last_speaker,
                    last_male=last_male,
                    last_female=last_female,
                    lookahead_low=lookahead_low,
                    is_telepathy=is_tele,
                )
                # Vocative guardrail: if the line opens by addressing `spk` directly ("Kiri, I have to pack"),
                # it is spoken TO `spk`, not BY `spk`.
                from llm_director import _extract_leading_vocative, build_alias_map
                _voc = _extract_leading_vocative(inner, build_alias_map(CHARACTERS))
                if _voc and spk == _voc:
                    spk = "zorian" if _voc != "zorian" else (last_female or "zorian")
                para_spk = spk
                last_speaker = spk
                if _gender_of(spk) == "female":
                    last_female = spk
                elif _gender_of(spk) == "male":
                    last_male = spk
                emo = guess_emotion(inner, local_ctx, is_telepathy=is_tele)
                preset = EMOTION_PRESETS.get(emo, EMOTION_PRESETS["neutral"])
                role = "internal_thought" if is_tele else "dialogue"
                chunks = split_long(inner, max_len=300)
                for j, seg_t in enumerate(chunks):
                    script.append({
                        "speaker": spk,
                        "role": role,
                        "emotion": emo,
                        "pause_ms": 280 if (k < len(parts) - 1 or j < len(chunks) - 1) else 720,
                        "text": seg_t,
                        "exag": preset["exag"],
                        "cfg": preset["cfg"],
                        "temp": preset["temp"],
                        "gain_db": preset["gain_db"],
                    })
            else:
                chunks = split_long(pt, max_len=320)
                preset = EMOTION_PRESETS["calm"]
                for j, seg_t in enumerate(chunks):
                    if not any(ch.isalnum() for ch in seg_t):
                        continue
                    is_end = (k == len(parts) - 1) and (j == len(chunks) - 1)
                    script.append({
                        "speaker": "narrator",
                        "role": "narration",
                        "emotion": "calm",
                        "pause_ms": 760 if is_end else 340,
                        "text": seg_t,
                        "exag": preset["exag"],
                        "cfg": preset["cfg"],
                        "temp": preset["temp"],
                        "gain_db": preset["gain_db"],
                    })

    validated = parse_and_validate_script(json.dumps({"characters": CHARACTERS, "script": script}, ensure_ascii=False))
    validated["script"] = merge_adjacent_same_speaker(validated["script"], max_chars=320)
    return validated


def main():
    new_dir = get_project_dir(NEW_BOOK_TITLE)
    src_epub = os.path.join(SRC_PROJ, "Mother of Learning - nobody103.epub")
    dst_epub = os.path.join(new_dir, "Mother of Learning - nobody103.epub")
    if os.path.exists(src_epub) and not os.path.exists(dst_epub):
        shutil.copy2(src_epub, dst_epub)

    with open(os.path.join(SRC_PROJ, "parsed_structure.json"), encoding="utf-8") as f:
        ps = json.load(f)
    shutil.copy2(os.path.join(SRC_PROJ, "parsed_structure.json"), os.path.join(new_dir, "parsed_structure.json"))

    chapters = ps["chapters"]
    book_char_counts = defaultdict(int)
    book_line_counts = defaultdict(int)
    total_chars = 0
    total_segments = 0
    chapter_titles = []

    for idx, ch in enumerate(chapters):
        title = ch["title"]
        chapter_titles.append(title)
        validated = build_chapter_script(title, ch["text"])
        save_chapter_script(NEW_BOOK_TITLE, title, validated)
        total_segments += len(validated["script"])
        for item in validated["script"]:
            n = len(item["text"])
            book_char_counts[item["speaker"]] += n
            book_line_counts[item["speaker"]] += 1
            total_chars += n

    # Save project configuration
    save_characters(NEW_BOOK_TITLE, CHARACTERS)
    save_chapters(NEW_BOOK_TITLE, chapter_titles)
    save_pacing(NEW_BOOK_TITLE, speed=1.0, chunk_pause=520.0, chapter_pause=1800.0, title_pause=1100.0)
    save_voice_setting(NEW_BOOK_TITLE, "wtc_harvested/wtc_narrator.wav", model_type="original")
    save_studio_settings(
        NEW_BOOK_TITLE,
        mode="Fast AMP",
        num_workers=1,
        auto_compile=True,
        m4b_title="Mother of Learning (Full-Cast v2)",
        m4b_author="nobody103",
    )

    # Hybrid voice map: Worth the Candle harvested + existing studio presets (NO Default Voice, NO Sam Harris!)
    voice_map = {
        "narrator": "wtc_harvested/wtc_narrator.wav",
        "zorian": "wtc_harvested/wtc_narrator.wav",
        "zach": "Ray Porter stereo.mp3",
        "kael": "JackSepticEye.mp3",
        "alanic": "wtc_harvested/wtc_grak.wav",
        "xvim": "Grakhuil Leadbraids By Eric Summerer.mp3",
        "daimen": "Eric Summerer 2.mp3",
        "ilsa": "Tricia Helfer.mp3",
        "taiven": "wtc_harvested/wtc_amaryllis.wav",
        "silverlake": "Kerrigan_LoV.mp3",
        "kirielle": "Cherami Leigh as V.mp3",
        "matriarch": "Cate Blanchett.mp3",
        "novelty": "wtc_harvested/wtc_valencia.wav",
        "resolve": "Cate Blanchett cool.mp3",
        "imaya": "Tricia Helfer.mp3",
        "tinami": "wtc_harvested/wtc_amaryllis.wav",
        "mother": "Cate Blanchett cool.mp3",
        "raynie": "Jennifer English.mp3",
        "akoja": "wtc_harvested/wtc_valencia.wav",
        "__generic_male__": "Ray Porter stereo.mp3",
        "__generic_female__": "Jennifer English.mp3",
    }
    # Preserve existing user voice_map.json unless --reset-voices is explicitly passed
    import sys
    existing_vm_path = os.path.join(new_dir, "voice_map.json")
    if os.path.exists(existing_vm_path) and "--reset-voices" not in sys.argv:
        from progress_manager import load_voice_map
        voice_map = load_voice_map(NEW_BOOK_TITLE)
        print("Preserving existing voice_map.json (pass --reset-voices to overwrite).")
    else:
        save_voice_map(NEW_BOOK_TITLE, voice_map)

    # Save book-wide Casting Passport (80/20 rule)
    passport = []
    for spk, cnt in sorted(book_char_counts.items(), key=lambda kv: kv[1], reverse=True):
        share = cnt / max(total_chars, 1) * 100.0
        passport.append({
            "speaker": spk,
            "gender": CHARACTERS.get(spk, {}).get("gender", "unknown"),
            "lines": book_line_counts[spk],
            "share_pct": round(share, 2),
            "assigned_voice": voice_map.get(spk, "auto_pool"),
        })
    with open(os.path.join(new_dir, "book_casting_passport.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "book_title": NEW_BOOK_TITLE,
                "total_chapters": len(chapters),
                "total_segments": total_segments,
                "total_chars": total_chars,
                "passport": passport,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(f"BUILT PROJECT: {new_dir}")
    print(f"Chapters: {len(chapters)} | Total segments: {total_segments:,} | Total chars: {total_chars:,}")
    print("\nTop 15 speakers across ALL 109 chapters:")
    for row in passport[:15]:
        print(f"  {row['speaker']:12s} | {row['share_pct']:5.2f}% | {row['lines']:5d} lines | -> {row['assigned_voice']}")


if __name__ == "__main__":
    main()
