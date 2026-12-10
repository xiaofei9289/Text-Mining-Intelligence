
from Common.document import Document


def test_create_document():
    document = Document(
        document_id="yelp:r001",
        text="The food was delicious.",
        source_id="yelp",
        metadata={"stars": 5},
    )

    assert document.document_id == "yelp:r001"
    assert document.text == "The food was delicious."
    assert document.source_id == "yelp"
    assert document.metadata == {"stars": 5}


def test_default_metadata():
    document = Document("d001", "Example text.", "example")

    assert document.metadata == {}


def test_independent_metadata():
    first = Document("d001", "First text.", "example")
    second = Document("d002", "Second text.", "example")

    first.metadata["rating"] = 5

    assert second.metadata == {}


def test_cross_domain_document():
    review = Document(
        "yelp:r001",
        "Good food.",
        "yelp",
        {"stars": 5},
    )

    paper = Document(
        "paper:p001",
        "Language model research.",
        "papers",
        {"year": 2026},
    )

    assert review.text == "Good food."
    assert paper.text == "Language model research."
    assert review.metadata["stars"] == 5
    assert paper.metadata["year"] == 2026

