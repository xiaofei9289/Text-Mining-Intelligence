from collections.abc import Callable

from sklearn.feature_extraction.text import CountVectorizer


TOKEN_PATTERN = r"(?u)\b\w+(?:[-'’]\w+)*\b"


def build_lexical_analyzer(
    lowercase: bool = True,
    token_pattern: str = TOKEN_PATTERN,
    stop_words: list[str] | None = None,
    strip_accents: str | None = None,
) -> Callable[[str], list[str]]:
    """Build a reusable lexical analyzer for text representation."""

    vectorizer = CountVectorizer(
        lowercase=lowercase,
        token_pattern=token_pattern,
        stop_words=stop_words,
        strip_accents=strip_accents,
        ngram_range=(1, 1),
    )

    return vectorizer.build_analyzer()
