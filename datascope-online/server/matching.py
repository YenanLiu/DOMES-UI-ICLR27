# SPDX-License-Identifier: Apache-2.0
# Adapted for DataScope. See NOTICE for attribution.
import difflib
import re
from typing import Any

# Threshold for determining if two strings are equal using
# difflib.SequenceMatcher(...).ratio().
_MIN_DIFF_SIMILARITY = 0.9


def fuzzy_match(text1: str, text2: str, ignore_case: bool = True) -> bool:
    """Compares two strings.

    Args:
      text1: The first text.
      text2: The second text.
      ignore_case: Whether to ignore case during comparison.

    Returns:
      Whether the two strings are approximately equal.
    """
    if text1 is None or text2 is None:
        return False
    text1 = str(text1)
    text2 = str(text2)

    def text_similarity(text1: str, text2: str, ignore_case: bool) -> float:
        """Computes similiarity between two texts."""
        if ignore_case:
            text1 = text1.lower()
            text2 = text2.lower()

        return difflib.SequenceMatcher(None, text1, text2).ratio()

    return text_similarity(text1, text2, ignore_case=ignore_case) >= _MIN_DIFF_SIMILARITY


def rule_uses_loose_substring_match(rule: dict[str, Any]) -> bool:
    """Return True unless the rule explicitly opts out of loose matching.

    Loose matching strips markdown symbols (#, -, *), whitespace variants,
    and bullets so that minor formatting differences don't block substring
    checks.  Rules can disable this with ``loose_text_match: false``.
    """
    val = rule.get("loose_text_match")
    if val is None:
        return True
    return bool(val)


def loose_normalize_for_substring_match(text: str) -> str:
    """Normalize text for loose substring matching.

    Collapses whitespace and removes common markdown/list symbols so that
    ``# Header`` and ``Header`` both normalize to ``header``.
    """
    if not text:
        return ""
    # Remove leading markdown bullets and headers
    text = re.sub(r"[#\-\*•]+", " ", text)
    # Collapse all whitespace
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


def normalize_text_ignore_symbols(text: str) -> str:
    """Return only the alphanumeric characters of *text* (lowercase).

    Used for symbol-agnostic comparisons where punctuation and formatting
    differences should not affect the result.
    """
    if not text:
        return ""
    return re.sub(r"[^a-zA-Z0-9]", "", text).lower()
