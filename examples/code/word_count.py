from collections import Counter


def word_count(text: str) -> Counter[str]:
    """Return a deterministic count of lowercase whitespace-delimited words."""
    return Counter(text.lower().split())
