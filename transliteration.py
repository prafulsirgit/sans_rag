"""
transliteration.py - Detect script type and convert between Latin and Devanagari
Uses indic-transliteration library.
"""
import re
import logging
from typing import Tuple

logger = logging.getLogger(__name__)

# Devanagari Unicode range: U+0900–U+097F
DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")


def is_devanagari(text: str) -> bool:
    """Return True if the text contains Devanagari characters."""
    return bool(DEVANAGARI_RE.search(text))


def latin_to_devanagari(text: str) -> str:
    """
    Convert IAST / SLP1-style Latin transliteration to Devanagari.
    Falls back to HK (Harvard-Kyoto) scheme detection.
    """
    try:
        from indic_transliteration import sanscript
        from indic_transliteration.sanscript import transliterate

        # Try IAST first (most common for Sanskrit romanisation)
        result = transliterate(text, sanscript.IAST, sanscript.DEVANAGARI)
        return result
    except Exception as e:
        logger.warning(f"Transliteration error (IAST): {e}")
        try:
            from indic_transliteration import sanscript
            from indic_transliteration.sanscript import transliterate
            return transliterate(text, sanscript.HK, sanscript.DEVANAGARI)
        except Exception as e2:
            logger.error(f"Transliteration fallback error: {e2}")
            return text  # return as-is


def devanagari_to_latin(text: str) -> str:
    """Convert Devanagari to IAST Latin transliteration."""
    try:
        from indic_transliteration import sanscript
        from indic_transliteration.sanscript import transliterate
        return transliterate(text, sanscript.DEVANAGARI, sanscript.IAST)
    except Exception as e:
        logger.error(f"Devanagari→Latin error: {e}")
        return text


def normalize_query(query: str) -> Tuple[str, bool]:
    """
    Normalize query for retrieval.
    Returns (devanagari_query, was_latin).
    """
    query = query.strip()
    if is_devanagari(query):
        return query, False
    else:
        # Input is Latin transliteration
        deva = latin_to_devanagari(query)
        logger.info(f"Transliterated '{query}' → '{deva}'")
        return deva, True
