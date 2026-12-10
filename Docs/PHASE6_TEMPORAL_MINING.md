# Phase 6 — Temporal Mining

## Scope

Calendar-window descriptive statistics, exact term mentions, previously reviewed
entity sentiment, and shared-space lexical/semantic centroid drift. No external
API calls, model training, automatic significance claims or unbounded streaming
performance claims. Generic terms do not require a Phase 4 vocabulary. When a
vocabulary or ranking manifest is provided, terms must be accepted in it.

## Public entry

```python
from Step04_Evaluation.temporal_evidence import run_temporal_mining

run_temporal_mining(
    "corpus.provenance.json", "new_temporal_run", code_commit,
    time_field="date", frequency="month", terms=["food", "service"],
    ranking_manifest_path="ranking/run_manifest.json",  # optional
    embedding_manifest_path="embedding_run.json",      # optional
    min_documents=2, min_valid_reviews=2,
)
```

All paths can be strings or Path objects. Output must not exist. A full commit
SHA is required. The embedding manifest must register the existing saved
embedding matrix and metadata (same directory) with the same corpus provenance;
use the existing `write_run_manifest` with method `embedding` and model parameters.
A Phase 3 `mapping_inputs` manifest can also be used. A single shared normalized
embedding representation covers the full corpus; no cross-model comparisons.
Optional `entity_manifest_path` accepts the Phase 4 discovery manifest. A Phase 5
ranking manifest links its Phase 4 source automatically. Recompute and check
retrieval requests against original documents before replaying saved responses;
no network calls. Reviewer correctness remains unverified.

## Window semantics

`month`, `quarter`, `year` support ISO `YYYY-MM-DD`, date objects and naive
calendar datetimes. Integer years are accepted only for yearly analysis. Ambiguous
or invalid dates and timezone-aware timestamps are rejected rather than dropped.
Explicit `start` / `end` are inclusive window labels (rounded to period start);
they must contain every scoped document. Missing windows are retained. Optional
`scope_field` and `scope_value` select one exact string metadata group before
binning; IDF is still fitted across the full corpus. Empty scope fails explicitly.

## Metrics

- TF: contiguous exact mentions, sharing Phase 4 token rules; DF: unique documents.
- Mention rate = DF / all documents in the bin. Zero mentions and no documents
  differ (0 versus null). Terms are explicit, not an exhaustive emerging-term scan.
- Adjacent change = current minus previous rate, only when both windows meet
  minimum document support; baseline = first supported period. Emerging means
  observed zero to positive in adjacent supported windows. No gap interpolation.
- Sentiment uses one saved label per term/document. Positive rate denominator is
  positive + negative + neutral + mixed; uncertain, error and not_reviewed remain
  separate. Coverage is valid / matched documents. Changes require sufficient
  valid labels in both adjacent windows; no significance inference.
- Lexical drift = 1 - cosine of mean TF-IDF document vectors. One global vocabulary
  and IDF fit, max_features default 5000. Empty lexical vocabulary fails explicitly.
- Semantic drift uses a single supplied shared normalized embedding matrix.
  Both drifts compare adjacent and first supported centroids; unsupported/zero
  centroids yield null distances. Corpus composition may drive changes.

## Output

`temporal_evidence.json`: period membership, deterministic original-text samples,
term spans, counts, rates, change labels, sentiment coverage, drift and limitations.
`tfidf/`: persisted shared feature matrix and metadata. `run_manifest.json` records
provenance, input manifests, parameters and output file hashes. Absolute paths
follow existing contracts; hash integrity is not a trusted signature. The scope
is bounded in memory (`max_documents`, `max_periods`, `max_features`).

## Acceptance

`python -m Tests.phase6_acceptance OUTPUT COMMIT` runs Yelp monthly and Research
yearly fixtures, including empty final windows, saved Phase 5 labels, synthetic
shared embeddings, numeric gold expectations, original span checks, generic terms,
report replay and artifact hashes. No real model/API evaluation is implied.
