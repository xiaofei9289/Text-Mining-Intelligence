from pathlib import Path

import polars as pl
import pytest

from Step01_Data_Processing.data_loader import standardize_corpus


@pytest.fixture(params=[
    pytest.param(("yelp_reviews.jsonl", "review_id", "text", "yelp"), id="yelp"),
    pytest.param(("research_abstracts.jsonl", "paper_id", "abstract", "papers"), id="research"),
])
def cross_domain_corpus(request, tmp_path):
    """Standardize both fixture domains and read back the Parquet corpus."""
    filename, id_field, text_field, source_id = request.param
    source = pl.scan_ndjson(Path(__file__).parent / "fixtures" / filename)
    corpus = standardize_corpus(
        source, id_field=id_field, text_field=text_field,
        source_id=source_id, metadata_fields=[],
    )
    path = tmp_path / "corpus.parquet"
    corpus.sink_parquet(path, engine="streaming")
    return source_id, pl.scan_parquet(path)
