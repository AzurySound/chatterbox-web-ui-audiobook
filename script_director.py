"""External LLM-Director prompt builder, script validator, and 3-tier casting helper.

Keeps LLM execution completely decoupled from Chatterbox (no API keys required):
  1. Export a ready-to-use prompt + chapter text to any LLM (Gemini / ChatGPT / Claude / local).
  2. Paste the returned JSON back into Chatterbox to validate and save chapter_XXXX_script.json.
  3. Build a Casting Passport showing each character's share of dialogue (80/20 rule)
     and resolve voices with automatic Tier-1 / Tier-2 / Tier-3 fallbacks.
"""

import json
import re
from collections import defaultdict

NARRATOR_SPEAKER = "narrator"

# Emotion -> stable synthesis presets (calibrated from Chapter 139 F0 & loudness benchmarks)
EMOTION_PRESETS = {
    "calm": {"exag": 0.44, "cfg": 0.54, "temp": 0.72, "gain_db": -1.2},
    "neutral": {"exag": 0.45, "cfg": 0.52, "temp": 0.74, "gain_db": -0.5},
    "warm": {"exag": 0.52, "cfg": 0.48, "temp": 0.74, "gain_db": 0.6},
    "gentle": {"exag": 0.48, "cfg": 0.50, "temp": 0.73, "gain_db": -0.6},
    "serious": {"exag": 0.52, "cfg": 0.48, "temp": 0.74, "gain_db": 0.2},
    "tense": {"exag": 0.58, "cfg": 0.44, "temp": 0.76, "gain_db": 1.0},
    "angry": {"exag": 0.64, "cfg": 0.40, "temp": 0.78, "gain_db": 2.0},
    "surprised": {"exag": 0.58, "cfg": 0.44, "temp": 0.78, "gain_db": 1.2},
    "sad": {"exag": 0.48, "cfg": 0.48, "temp": 0.73, "gain_db": -1.4},
    "whisper": {"exag": 0.44, "cfg": 0.50, "temp": 0.72, "gain_db": -3.8},
    "playful": {"exag": 0.54, "cfg": 0.46, "temp": 0.76, "gain_db": 1.0},
    "system": {"exag": 0.34, "cfg": 0.62, "temp": 0.65, "gain_db": -0.5},
}

VALID_ROLES = {"title", "narration", "dialogue", "internal_thought", "system"}


def build_director_prompt(chapter_text, known_characters=None, chapter_title=""):
    """Build a copy-paste prompt for any external LLM to convert chapter text into Script JSON."""
    known_block = ""
    if known_characters:
        known_list = "\n".join(
            f"- {name}: gender={info.get('gender', 'unknown')}, note={info.get('note', '')}"
            for name, info in known_characters.items()
        )
        known_block = (
            "\nKnown characters from earlier chapters (reuse exact names!):\n"
            f"{known_list}\n"
        )

    header = f"Chapter Title: {chapter_title}\n" if chapter_title else ""
    return f"""You are an expert audiobook director. Convert the chapter below into a JSON script for multi-voice TTS synthesis.
Do NOT rewrite, summarize, or omit any words from the chapter text — preserve the prose faithfully.
Strip quotation marks around dialogue lines only when assigned to a character speaker.

Rules:
1. Keep speaker names consistent (lowercase snake_case, always use "narrator" for narration and attribution tags like "I said" or "she replied", and "system" for LitRPG notifications/stats).
2. Keep segments reasonably sized (~30-260 chars). Merge short attribution tags (like "I said.") with adjacent narration from the SAME speaker when possible so TTS doesn't get isolated 1-2 word fragments.
3. Choose role from: title, narration, dialogue, internal_thought, system.
4. Choose emotion from: calm, neutral, warm, gentle, serious, tense, angry, surprised, sad, whisper, playful, system.
5. Set pause_ms realistically: 240-360 for speaker switches, 450-600 inside a paragraph, 750-950 at paragraph breaks, 1800-2400 at scene breaks.
6. Return ONLY valid JSON matching this schema:

{{
  "characters": {{
    "narrator": {{"gender": "male", "note": "main POV narrator"}},
    "character_name": {{"gender": "female|male|unknown", "note": "brief vocal impression"}}
  }},
  "script": [
    {{
      "speaker": "narrator",
      "role": "narration",
      "emotion": "calm",
      "pause_ms": 500,
      "text": "Exact text here..."
    }}
  ]
}}
{known_block}
{header}--- CHAPTER TEXT START ---
{chapter_text.strip()}
--- CHAPTER TEXT END ---
"""


def _extract_json_block(raw_text):
    """Extract JSON string from raw LLM output (supports markdown ```json fences)."""
    text = (raw_text or "").strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fence:
        return fence.group(1).strip()
    return text


def parse_and_validate_script(raw_json_str):
    """Parse, validate, and enrich an externally generated Script JSON.

    Returns dict {"characters": {...}, "script": [...]}.
    Raises ValueError on invalid structure.
    """
    payload = json.loads(_extract_json_block(raw_json_str))
    if not isinstance(payload, dict) or "script" not in payload or not isinstance(payload["script"], list):
        raise ValueError("Script JSON must be an object containing a 'script' list.")

    characters = payload.get("characters") or {}
    if not isinstance(characters, dict):
        characters = {}

    normalized_script = []
    for idx, entry in enumerate(payload["script"]):
        if not isinstance(entry, dict):
            raise ValueError(f"Script entry #{idx} must be an object.")
        text = str(entry.get("text", "")).strip()
        if not text:
            continue
        speaker = str(entry.get("speaker", NARRATOR_SPEAKER)).strip().lower() or NARRATOR_SPEAKER
        role = str(entry.get("role", "narration")).strip().lower()
        if role not in VALID_ROLES:
            role = "dialogue" if speaker != NARRATOR_SPEAKER else "narration"
        emotion = str(entry.get("emotion", "calm" if role == "narration" else "neutral")).strip().lower()
        preset = EMOTION_PRESETS.get(emotion, EMOTION_PRESETS["neutral"])
        pause_ms = float(entry.get("pause_ms", 500.0))

        normalized_script.append({
            "speaker": speaker,
            "role": role,
            "emotion": emotion,
            "text": text,
            "exag": float(entry.get("exag", preset["exag"])),
            "cfg": float(entry.get("cfg", preset["cfg"])),
            "temp": float(entry.get("temp", preset["temp"])),
            "gain_db": float(entry.get("gain_db", preset["gain_db"])),
            "pause_ms": max(140.0, min(pause_ms, 4000.0)),
        })

        if speaker not in characters:
            characters[speaker] = {"gender": "unknown", "note": ""}

    if not normalized_script:
        raise ValueError("Script contains no non-empty spoken segments.")

    return {"characters": characters, "script": normalized_script}


def merge_adjacent_same_speaker(script, max_chars=320):
    """Merge consecutive NARRATION entries only, never merging dialogue lines across turns."""
    if not script:
        return []
    merged = [dict(script[0])]
    for entry in script[1:]:
        prev = merged[-1]
        can_merge = (
            prev["speaker"] == entry["speaker"]
            and prev["role"] == "narration"
            and entry["role"] == "narration"
            and len(prev["text"]) + 1 + len(entry["text"]) <= max_chars
            and prev["pause_ms"] <= 650
        )
        if can_merge:
            prev["text"] = f"{prev['text'].rstrip()} {entry['text'].lstrip()}"
            prev["pause_ms"] = entry["pause_ms"]
            if entry["exag"] > prev["exag"]:
                prev["exag"] = entry["exag"]
                prev["cfg"] = entry["cfg"]
                prev["emotion"] = entry["emotion"]
                prev["gain_db"] = max(prev["gain_db"], entry["gain_db"])
        else:
            merged.append(dict(entry))
    return merged


def build_casting_passport(script_data, min_tier1_share=0.04):
    """Compute per-character dialogue share and classify into Tier 1 / 2 / 3 (80/20 rule)."""
    characters = script_data.get("characters", {})
    script = script_data.get("script", [])

    char_counts = defaultdict(int)
    line_counts = defaultdict(int)
    total_chars = 0
    for item in script:
        spk = item["speaker"]
        n = len(item["text"])
        char_counts[spk] += n
        line_counts[spk] += 1
        total_chars += n

    total_chars = max(total_chars, 1)
    passport = []
    for spk, cnt in sorted(char_counts.items(), key=lambda kv: kv[1], reverse=True):
        share = cnt / total_chars
        info = characters.get(spk, {})
        gender = str(info.get("gender", "unknown")).lower()
        if spk == NARRATOR_SPEAKER:
            tier = "tier1_narrator"
        elif spk == "system":
            tier = "tier1_special"
        elif share >= min_tier1_share:
            tier = "tier1_main"
        elif gender in ("male", "female"):
            tier = "tier2_generic"
        else:
            tier = "tier3_fallback"

        passport.append({
            "speaker": spk,
            "gender": gender,
            "note": info.get("note", ""),
            "lines": line_counts[spk],
            "share_pct": round(share * 100.0, 1),
            "tier": tier,
        })
    return passport


def resolve_voice_assignments(
    passport,
    user_voice_map,
    narrator_voice,
    generic_male_voice=None,
    generic_female_voice=None,
):
    """Map every speaker to a guaranteed valid voice using 3-tier fallback.

    Never leaves a speaker unassigned even if the user only has 1-2 voice presets.
    """
    user_map = {k.lower(): v for k, v in (user_voice_map or {}).items() if v}
    resolved = {}
    for entry in passport:
        spk = entry["speaker"]
        gender = entry.get("gender", "unknown")
        if spk in user_map:
            resolved[spk] = user_map[spk]
        elif spk == NARRATOR_SPEAKER:
            resolved[spk] = narrator_voice
        elif gender == "female" and generic_female_voice:
            resolved[spk] = generic_female_voice
        elif gender == "male" and generic_male_voice:
            resolved[spk] = generic_male_voice
        else:
            resolved[spk] = narrator_voice
    return resolved


AGE_LEVELS = ("child", "teen", "young_adult", "adult", "elder")
_AGE_IDX = {a: i for i, a in enumerate(AGE_LEVELS)}

_TRAIT_KEYWORDS = {
    "bright": ("bright", "cheerful", "energetic", "excited", "lively", "bubbly"),
    "young": ("little", "young", "child", "kid", "girl", "boy", "teen", "first-year", "younger"),
    "soft": ("soft", "gentle", "crying", "timid", "quiet", "polite", "warm"),
    "warm": ("warm", "kind", "friendly", "landlady", "mentor", "calm"),
    "calm": ("calm", "composed", "measured", "steady", "narrator", "pov"),
    "dry": ("dry", "analytical", "sarcastic", "cynical"),
    "sharp": ("sharp", "strict", "demanding", "confident", "direct", "adventurous", "fierce"),
    "stern": ("strict", "stern", "captain", "mayor", "professor", "authoritative", "guard"),
    "eccentric": ("eccentric", "witch", "quirky", "mysterious"),
    "deep": ("deep", "low", "veteran", "old", "elder", "primordial"),
    "gritty": ("gritty", "mercenary", "rough", "action", "invader", "necromancer", "cult"),
}


def infer_character_traits(char_info):
    """Infer normalized {gender, age, tags} from a character entry's explicit fields and note."""
    info = char_info or {}
    gender = str(info.get("gender") or "unknown").lower().strip()
    note_low = str(info.get("note") or "").lower()
    explicit_age = str(info.get("age") or "").lower().strip()
    age = explicit_age if explicit_age in _AGE_IDX else "unknown"

    if age == "unknown" and note_low:
        if any(w in note_low for w in ("little girl", "little boy", "child", "kid", "younger sister", "younger brother")):
            age = "child"
        elif any(w in note_low for w in ("teen", "teenage", "first-year", "adolescent")):
            age = "teen"
        elif any(w in note_low for w in ("young woman", "young man", "young alchemist", "classmate", "peer", "student", "shifter girl")):
            age = "young_adult"
        elif any(w in note_low for w in ("old ", "elder", "ancient", "witch", "veteran", "grandma", "grandpa")):
            age = "elder"
        elif any(w in note_low for w in ("mother", "father", "teacher", "mentor", "captain", "mayor", "landlady", "noblewoman", "leader")):
            age = "adult"

    tags = {str(t).lower().strip() for t in (info.get("tags") or []) if str(t).strip()}
    for tag, kws in _TRAIT_KEYWORDS.items():
        if any(kw in note_low for kw in kws):
            tags.add(tag)
    if age == "child":
        tags.update({"young", "bright", "soft"})
    elif age == "elder":
        tags.add("mature")

    return {"gender": gender, "age": age, "tags": tags}


def score_voice_for_character(char_traits, preset_meta, usage_count=0):
    """Score how well a voice preset fits a character beyond simple gender matching."""
    p_info = preset_meta or {}
    p_age = str(p_info.get("age") or "unknown").lower().strip()
    p_tags = {str(t).lower().strip() for t in (p_info.get("tags") or []) if str(t).strip()}
    c_age = char_traits.get("age", "unknown")
    c_tags = char_traits.get("tags") or set()
    c_gender = char_traits.get("gender", "unknown")

    score = 0.0

    # 1. Age compatibility & strong mismatch guardrails
    if c_age in _AGE_IDX and p_age in _AGE_IDX:
        dist = abs(_AGE_IDX[c_age] - _AGE_IDX[p_age])
        if dist == 0:
            score += 30.0
        elif dist == 1:
            score += 12.0
        elif dist >= 2:
            score -= 25.0 * (dist - 1)
    if c_age == "child":
        if p_age in ("adult", "elder"):
            score -= 45.0
        if p_tags & {"gritty", "action", "harsh", "stern", "low"}:
            score -= 35.0
    elif c_age == "elder" and p_age == "child":
        score -= 50.0

    # 2. Style / archetype tag overlap
    score += 10.0 * len(c_tags & p_tags)

    # 3. Pitch (F0) alignment with character age/gender
    f0 = p_info.get("f0_hz")
    if f0 is not None:
        try:
            f0 = float(f0)
            if c_gender == "female":
                target = {"child": 245.0, "teen": 220.0, "young_adult": 205.0, "adult": 170.0, "elder": 150.0}.get(c_age, 185.0)
            else:
                target = {"child": 220.0, "teen": 155.0, "young_adult": 135.0, "adult": 120.0, "elder": 108.0}.get(c_age, 125.0)
            diff = abs(f0 - target)
            score += max(-8.0, 10.0 - diff / 10.0)
        except (TypeError, ValueError):
            pass

    # 4. Diversity penalty so minor characters spread across suitable voices
    score -= 8.0 * float(usage_count)
    return score


def auto_assign_voices(
    passport,
    available_voices,
    presets_meta=None,
    existing_voice_map=None,
    excluded_voices=None,
    book_lang="en",
    characters_meta=None,
):
    """Automatically assign missing voices using multi-factor scoring (gender, lang, age, F0, tags, note).

    Guarantees:
      - Never overwrites an existing manual assignment in existing_voice_map.
      - Never assigns any preset listed in excluded_voices or 'Default Voice'.
      - Female roles only receive female presets matching book_lang; male only male.
      - Auto-populates __generic_male__ and __generic_female__ pools if missing.
    """
    meta = presets_meta or {}
    chars_meta = characters_meta or {}
    excluded = {str(x).replace("\\", "/") for x in (excluded_voices or [])}
    excluded.add("Default Voice")
    lang = (book_lang or "en").lower()

    pools = {"male": [], "female": []}
    for v in sorted(available_voices or []):
        vn = str(v).replace("\\", "/")
        if vn in excluded:
            continue
        info = meta.get(vn) or {}
        v_lang = str(info.get("lang", "")).lower()
        if v_lang and v_lang != lang:
            continue
        v_gender = str(info.get("gender", "unknown")).lower()
        if v_gender in pools:
            pools[v_gender].append(vn)

    result = dict(existing_voice_map or {})
    usage = defaultdict(int)
    for k, v in result.items():
        if not k.startswith("__") and v:
            usage[v] += 1

    def _pick(pool, char_traits=None):
        if not pool:
            return None
        if char_traits is None:
            choice = min(pool, key=lambda name: (usage[name], name))
        else:
            choice = max(
                pool,
                key=lambda name: (score_voice_for_character(char_traits, meta.get(name), usage[name]), -usage[name], name),
            )
        usage[choice] += 1
        return choice

    # Assign narrator first if missing
    narrator_entry = next((e for e in passport if e.get("speaker") == NARRATOR_SPEAKER), None)
    if NARRATOR_SPEAKER not in result or not result.get(NARRATOR_SPEAKER):
        n_info = {**(chars_meta.get(NARRATOR_SPEAKER) or {}), **(narrator_entry or {})}
        n_traits = infer_character_traits(n_info)
        n_gender = n_traits["gender"] if n_traits["gender"] in ("male", "female") else "male"
        pick = _pick(pools.get(n_gender, []), n_traits) or _pick(pools["male"], n_traits) or _pick(pools["female"], n_traits)
        if pick:
            result[NARRATOR_SPEAKER] = pick

    # Fill missing speakers in descending share order using multi-factor scoring
    ordered = sorted(passport or [], key=lambda e: float(e.get("share_pct") or 0.0), reverse=True)
    for entry in ordered:
        spk = entry.get("speaker")
        if not spk or (result.get(spk) and result[spk] not in excluded):
            continue
        merged_info = {**(chars_meta.get(spk) or {}), **entry}
        traits = infer_character_traits(merged_info)
        gender = traits["gender"]
        if gender in ("male", "female"):
            pick = _pick(pools[gender], traits)
            if pick:
                result[spk] = pick
        else:
            if result.get(NARRATOR_SPEAKER):
                result[spk] = result[NARRATOR_SPEAKER]

    # Populate generic pools if missing
    if not result.get("__generic_male__") and pools["male"]:
        result["__generic_male__"] = min(pools["male"], key=lambda n: (usage[n], n))
    if not result.get("__generic_female__") and pools["female"]:
        result["__generic_female__"] = min(pools["female"], key=lambda n: (usage[n], n))

    return result
