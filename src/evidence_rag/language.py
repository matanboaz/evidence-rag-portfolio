"""Best-effort language profiles; Unicode scripts are not language labels."""
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

from langdetect import DetectorFactory, detect_langs
from langdetect.lang_detect_exception import LangDetectException

DetectorFactory.seed = 0

SCRIPTS = ("HEBREW", "ARABIC", "LATIN", "CYRILLIC", "GREEK", "HIRAGANA", "KATAKANA",
           "HANGUL", "DEVANAGARI", "BENGALI", "THAI", "ARMENIAN", "GEORGIAN", "TAMIL",
           "TELUGU", "GUJARATI", "GURMUKHI", "LAO", "ETHIOPIC", "TIBETAN", "MYANMAR",
           "KHMER", "SINHALA", "MONGOLIAN")


def script_of(ch: str) -> str | None:
    if not ch.isalpha():
        return None
    name = unicodedata.name(ch, "")
    if "IDEOGRAPH" in name:
        return "han"
    return next((script.lower() for script in SCRIPTS if name.startswith(script)), "other")


@dataclass(frozen=True)
class LanguageProfile:
    classification: str
    languages: tuple[str, ...]
    scripts: tuple[str, ...]
    note: str = "Best-effort profile; short or ambiguous text can remain undetermined."


def _guess(text: str) -> str | None:
    if sum(ch.isalpha() for ch in text) < 26:
        return None
    try:
        guesses = detect_langs(text)
    except LangDetectException:
        return None
    return guesses[0].lang if guesses and guesses[0].prob >= 0.86 else None


def detect_language(text: str) -> LanguageProfile:
    """Combine Unicode script evidence with conservative language guesses."""
    text = unicodedata.normalize("NFKC", text)
    counts = Counter(script for ch in text if (script := script_of(ch)))
    scripts = tuple(k for k, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])) if n >= 3)
    languages = set()
    if "hebrew" in scripts:
        languages.add("he")
    japanese = bool({"hiragana", "katakana"} & set(scripts))
    if japanese:
        languages.add("ja")
    for script in scripts:
        if script == "hebrew" or (japanese and script in {"hiragana", "katakana", "han"}):
            continue
        strand = "".join(ch if script_of(ch) == script else " " for ch in text)
        for span in re.split(r"(?<=[.!?。！？])\s+|\n+", text):
            same_script = "".join(ch if script_of(ch) == script else " " for ch in span)
            if guess := _guess(same_script):
                languages.add(guess)
        if guess := _guess(strand):
            languages.add(guess)
    structural = set(scripts)
    if japanese:
        structural.difference_update({"hiragana", "katakana", "han"})
        structural.add("japanese")
    if "hebrew" in structural and "latin" in structural:
        classification = "mixed"
    elif len(languages) > 1:
        classification = "mixed"
    elif len(languages) == 1:
        classification = "single-language"
    else:
        classification = "undetermined"
    return LanguageProfile(classification, tuple(sorted(languages)), scripts)


def search_normalize(text: str, profile: LanguageProfile | None = None) -> str:
    """Universal normalization with optional Hebrew mark folding only."""
    text = unicodedata.normalize("NFKC", text.casefold())
    has_hebrew = "hebrew" in profile.scripts if profile else any(script_of(ch) == "hebrew" for ch in text)
    if has_hebrew:
        text = "".join(ch for ch in text if not ("\u0591" <= ch <= "\u05c7" and unicodedata.combining(ch)))
    return text


def search_tokens(text: str, profile: LanguageProfile | None = None) -> list[str]:
    """Small Unicode tokenizer; for unspaced CJK, include character bigrams."""
    normalized = search_normalize(text, profile)
    words: list[str] = []
    letters: list[str] = []
    cjk_run: list[str] = []
    cjk_scripts = {"han", "hiragana", "katakana"}

    def flush():
        if letters:
            words.append("".join(letters))
            letters.clear()
        if cjk_run:
            words.extend(cjk_run)
            words.extend(a + b for a, b in zip(cjk_run, cjk_run[1:]))
            cjk_run.clear()

    for ch in normalized:
        script = script_of(ch)
        if script in cjk_scripts:
            if letters:
                flush()
            cjk_run.append(ch)
        elif ch.isalnum() or (letters and unicodedata.category(ch).startswith("M")):
            if cjk_run:
                flush()
            letters.append(ch)
        else:
            flush()
    flush()
    return words
