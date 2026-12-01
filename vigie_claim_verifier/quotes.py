"""Check that a quote the model returns is really in the text it was given."""

from rapidfuzz import fuzz
from vigie_claims_extract.validate import normalise

QUOTE_RATIO = 90
MIN_FUZZY_LEN = 12


def quote_in(quote: str | None, text: str) -> bool:
    needle = normalise(quote or "").strip(" .,'\"")
    haystack = normalise(text)
    if not needle:
        return False
    if needle in haystack:
        return True
    return len(needle) >= MIN_FUZZY_LEN and fuzz.partial_ratio(needle, haystack) >= QUOTE_RATIO
