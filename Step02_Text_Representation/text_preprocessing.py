from collections.abc import Callable
from sklearn.feature_extraction.text import CountVectorizer


TOKEN_PATTERN = r"(?u)\b\w+(?:[-'’]\w+)*\b"


def build_lexical_analyzer(
    lowercase: bool = True,
    token_pattern: str = TOKEN_PATTERN,
    stop_words: list[str] | None = None,
    strip_accents: str | None = None,
    ngram_range: tuple[int, int] = (1, 1),
) -> Callable[[str], list[str]]:
    """Build a lexical analyzer using scikit-learn."""
    return CountVectorizer(
        lowercase=lowercase,
        token_pattern=token_pattern,
        stop_words=stop_words,
        strip_accents=strip_accents,
        ngram_range=ngram_range,
    ).build_analyzer()
