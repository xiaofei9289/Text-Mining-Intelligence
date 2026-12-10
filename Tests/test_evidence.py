
from Common.document import Document
from Common.evidence import SourceEvidence


def test_create_source_evidence():
    document = Document(
        "yelp:r002",
        "The food was fresh but the service was slow.",
        "yelp",
    )

    evidence = SourceEvidence(
        document_id=document.document_id,
        source_id=document.source_id,
        start=23,
        end=43,
        quote="the service was slow",
    )

    assert evidence.document_id == document.document_id
    assert evidence.source_id == document.source_id
    assert document.text[evidence.start:evidence.end] == evidence.quote


def test_unicode_text_span():
    text = "食物很好，但服务很慢。"

    evidence = SourceEvidence(
        document_id="example:001",
        source_id="example",
        start=6,
        end=10,
        quote="服务很慢",
    )

    assert text[evidence.start:evidence.end] == evidence.quote
