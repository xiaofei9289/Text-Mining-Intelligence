# Phase 5 — Retrieval & Ranking

## Scope and reuse

A bounded, exact-target retrieval and descriptive ranking workflow. It consumes a
Phase 4 entity-discovery Run Manifest, verifies registered files and provenance,
checks the vocabulary against the stored review report, and independently
recomputes selected terms' document IDs, TF and DF on the same corpus. No new
third-party dependency. No model provider or network client is selected.

- Explicit reviewed terms and a string metadata grouping field are required.
- All objects in the corpus are retained, including those without mentions.
- Reuse Phase 4 exact token matching; no alias resolution, fuzzy matching or
  semantic expansion. All original mention offsets and bounded character
  windows are retained; windows can overlap or omit relevant context.
- A reviewer receives one request per term/document, not per mention. It returns
  one label (positive, negative, neutral, mixed, uncertain) plus evidence indices
  and reason. Bad responses/exceptions become error. Only registered snippets
  are available; output validation cannot establish semantic correctness.
- The caller declares model/provider/revision and owns privacy approval, API
  transport, retries, cost policy and external model configuration. No default
  network requests. Review request count is bounded before calling the adapter.

## Ranking definition

For each entity and object, retain the full document count, matched documents,
mention count, mention rate, six label counts, valid documents and their IDs.
Valid labels are positive/negative/neutral/mixed. Positive rate is positive
count divided by valid count; neutral and mixed remain in the denominator.
Uncertain and error are excluded from the denominator, but separately reported.
Review coverage = valid / matched. Mention rate = matched / all object documents.
No valid denominator is represented by null, not zero.

Eligibility requires min_valid_documents (default 2) and min_review_coverage
(default 0.5). The statuses no_mentions, no_valid_reviews, insufficient_support,
insufficient_coverage and ranked are distinct. Only ranked objects receive a
rank. Descending exact positive-rate fractions determine competition ranks
(1,1,3); object ID is solely a deterministic display tie breaker. No confidence
interval, smoothing or arbitrary combined score is implied. These are corpus
statistics, not estimates of population sentiment, sales or actual quality.

## Public interface

```python
run_entity_ranking(entity_manifest_path, output_dir, code_commit, reviewer,
                   reviewer_identity={"provider": "...", "model": "...", "revision": "..."},
                   group_field="business_id", terms=["food"],
                   task_description="Assess target-specific sentiment",
                   context_chars=100, max_documents=100_000,
                   max_review_requests=10_000, min_valid_documents=2,
                   min_review_coverage=0.5, reference_ranks=None)
```

The reviewer receives term, document_id, object_id, evidence (mention/context
SourceEvidence pairs), task_description and instructions. It returns exactly
term, document_id, label, evidence_indices, reason. Valid labels require at
least one supplied evidence index; uncertain may have none. Original text
is untrusted data. All requests and validated responses are retained; arbitrary
exception payloads are not. The reviewer identity is caller declared.

`evaluate_ranking` optionally compares Spearman rank correlation on exactly
the ranked object set against explicit reference ranks per term. It can also
compare a caller-supplied earlier run's ranks, but comparable data/parameters
must be established by the caller. Missing references, singleton and constant
ranks return null with a reason. It is not automatic stability estimation.

Outputs: ranking_evidence.json (requests, original spans, responses, statistics,
limitations), entity_rankings.json (rankings and evaluation), run_manifest.json
(registered outputs and source entity manifest). Input hashes are rechecked
before and during publication. Paths are absolute; no transactional rollback.

## Acceptance and limitations

`python -m Tests.phase5_acceptance OUTPUT CODE_COMMIT` builds Yelp and research
fixtures through the existing Phase 4 acceptance entry, then runs Phase 5 twice.
Checks fixed label counts/ranks, full original spans, manifest and report replay.
Both reviewers are test doubles; no real sentiment or LLM accuracy claim.
Large-scale memory, contextual ambiguity, independent gold references, privacy,
provider transport and real-model evaluation remain research-stage tasks.
