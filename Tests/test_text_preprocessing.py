import json
from pathlib import Path

import pytest

from Step02_Text_Representation.text_preprocessing import (
    build_lexical_analyzer,
)


FIXTURES = Path(__file__).parent / "fixtures"


def test_basic_tokenization():
    analyzer = build_lexical_analyzer()

    assert analyzer("The food was delicious.") == [
        "the",
        "food",
        "was",
        "delicious",
    ]


def test_numbers_hyphens_and_contractions():
    analyzer = build_lexical_analyzer()

    assert analyzer("A 5-star meal isn't bad; COVID-19.") == [
        "a",
        "5-star",
        "meal",
        "isn't",
        "bad",
        "covid-19",
    ]


def test_unicode():
    analyzer = build_lexical_analyzer()

    assert analyzer("Café naïve") == [
        "café",
        "naïve",
    ]


def test_custom_configuration():
    analyzer = build_lexical_analyzer(
        lowercase=False,
        strip_accents="unicode",
        token_pattern=r"(?u)\b\w\w+\b",
    )

    assert analyzer("A Café") == ["Cafe"]


def test_custom_stop_words():
    analyzer = build_lexical_analyzer(
        stop_words=["the", "was"]
    )

    assert analyzer("The service was not good.") == [
        "service",
        "not",
        "good",
    ]


def test_independent_documents():
    analyzer = build_lexical_analyzer()

    documents = ["Good food.", "Excellent service."]

    assert [analyzer(text) for text in documents] == [
        ["good", "food"],
        ["excellent", "service"],
    ]


@pytest.mark.parametrize(
    "filename,text_field,keyword,expected_count",
    [
        ("yelp_reviews.jsonl", "text", "service", 3),
        (
            "research_abstracts.jsonl",
            "abstract",
            "transformer",
            2,
        ),
    ],
)
def test_cross_domain_preprocessing(
    filename,
    text_field,
    keyword,
    expected_count,
):
    analyzer = build_lexical_analyzer()

    fixture = FIXTURES / filename
    original_content = fixture.read_text(encoding="utf-8")

    documents = [
        json.loads(line)[text_field]
        for line in original_content.splitlines()
    ]

    tokens = [analyzer(text) for text in documents]

    assert len(documents) == 6
    assert all(tokens)

    assert sum(
        keyword in document_tokens
        for document_tokens in tokens
    ) == expected_count

    assert fixture.read_text(
        encoding="utf-8"
    ) == original_content
