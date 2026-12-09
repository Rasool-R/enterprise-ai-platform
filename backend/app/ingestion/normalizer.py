"""Unicode normalization for English and Persian enterprise text."""

import re
import unicodedata
from typing import Literal

DetectedLanguage = Literal["fa", "en", "mixed", "unknown"]

_CHAR_TRANSLATION = str.maketrans(
    {
        "\u064a": "\u06cc",  # Arabic Yeh -> Persian Yeh (ی)
        "\u0649": "\u06cc",  # Alef Maksura -> Persian Yeh (ی)
        "\u0643": "\u06a9",  # Arabic Kaf -> Persian Kaf (ک)
        "\u0629": "\u0647",  # Teh Marbuta -> Heh (ه)
        "\u06c0": "\u0647",  # Heh with Yeh above -> Heh (ه)
        "\u0623": "\u0627",  # Alef with Hamza above -> Alef (ا)
        "\u0625": "\u0627",  # Alef with Hamza below -> Alef (ا)
        "\u0671": "\u0627",  # Alef Wasla -> Alef (ا)
        "\u0624": "\u0648",  # Waw with Hamza -> Waw (و)
        "\u00a0": " ",  # Non-breaking space -> ASCII space
        "\u202f": " ",  # Narrow no-break space -> ASCII space
        "\u200b": "",  # Zero-width space -> strip
        "\ufeff": "",  # BOM -> strip
        "\u00ad": "",  # Soft hyphen -> strip
        "\u0640": "",  # Tatweel/Kashida -> strip
        "\u200e": "",  # LRM -> strip
        "\u200f": "",  # RLM -> strip
    }
)

_DIGIT_TRANSLATION = str.maketrans(
    "۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩",
    "01234567890123456789",
)

_BIDI_CONTROL_RE = re.compile(r"[\u202a-\u202e\u2066-\u2069]")
_DIACRITICS_RE = re.compile(r"[\u064b-\u065f\u0670]")
_MULTI_ZWNJ_RE = re.compile(r"\u200c{2,}")
_SPACED_ZWNJ_RE = re.compile(r"[ \t]*\u200c[ \t]*")
_HORIZONTAL_SPACE_RE = re.compile(r"[ \t]+")
_TRAILING_LINE_SPACE_RE = re.compile(r"[ \t]+\n|\n[ \t]+")
_EXCESS_NEWLINES_RE = re.compile(r"\n{3,}")

_PERSIAN_LETTER_RE = re.compile(r"[\u0600-\u06ff]")
_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")


def normalize_text(text: str, *, normalize_digits: bool = True) -> str:
    """Normalize English/Persian Unicode variants, ZWNJ spacing, digits, and whitespace."""
    if not text:
        return ""

    result = unicodedata.normalize("NFC", text)
    result = result.replace("\r\n", "\n").replace("\r", "\n")
    result = result.translate(_CHAR_TRANSLATION)
    result = _BIDI_CONTROL_RE.sub("", result)
    result = _DIACRITICS_RE.sub("", result)

    if normalize_digits:
        result = result.translate(_DIGIT_TRANSLATION)

    result = _MULTI_ZWNJ_RE.sub("\u200c", result)
    result = _SPACED_ZWNJ_RE.sub("\u200c", result)
    result = _HORIZONTAL_SPACE_RE.sub(" ", result)
    result = _TRAILING_LINE_SPACE_RE.sub("\n", result)
    result = _EXCESS_NEWLINES_RE.sub("\n\n", result)
    return result.strip()


def detect_language(text: str) -> DetectedLanguage:
    """Classify text language as Persian, English, mixed, or unknown."""
    persian_count = len(_PERSIAN_LETTER_RE.findall(text))
    latin_count = len(_LATIN_LETTER_RE.findall(text))
    total = persian_count + latin_count
    if total == 0:
        return "unknown"

    persian_ratio = persian_count / total
    if persian_ratio >= 0.8:
        return "fa"
    if persian_ratio <= 0.2:
        return "en"
    return "mixed"
