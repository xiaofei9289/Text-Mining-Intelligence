# Phase 7 — System Integration

## Scope

`Step05_Application.workflow.run_workflow` is a small synchronous application
entry point over the already implemented Phase 2–6 public contracts. No new
algorithms, model providers, dependencies, task framework, server or database.
Use `build_corpus` (Phase 1) first to create a validated Parquet corpus and
provenance, then select any nonempty subset of the five tasks. No automatic task
expansion: ranking needs new entity discovery or an existing entity manifest;
temporal uses existing or newly created entity/ranking artifacts only when opted in.
Topics and mapping can run independently. No default reviewer, no API calls unless
a caller supplies a reviewer, and no embedding model is selected automatically.

| Task key | Required task options | Optional dependency |
| --- | --- | --- |
| topics | ngrams, lda (including n_topics) | bertopic, top_words, sample_size, max_documents |
| mapping | group_field | existing run_mapping keyword arguments |
| entities | reviewer_identity, entity_types, task_description | existing run_entity_discovery options |
| ranking | reviewer_identity, group_field, terms, task_description | existing run_entity_ranking options |
| temporal | time_field, frequency, terms | use_embeddings, use_entities, use_ranking; existing run_temporal_mining options |

Shared BoW and embeddings are built once for topics/mapping. Semantic temporal
drift can reuse the same registered embeddings. Temporal TF-IDF is still fitted
once independently under its own Phase 6 settings (max_features etc.), not
silently replaced by a different representation. Both topic evaluations use
the same unfiltered lexical reference corpus with the same top_words. The
BERTopic top_words option is set by the outer topic config. Explicit ngrams
select both N-gram sizes for full statistics and terms for independent evidence.
The entity vocabulary and sentiment labels are reused by later tasks, not
independently reviewed again. Existing entity/ranking manifests must refer to
the exact same provenance record, not merely a matching number of documents.

## Python entry

```python
from Step05_Application.workflow import run_workflow, verify_workflow

manifest = run_workflow(
    provenance_path, output_dir, code_commit,
    tasks={"temporal": {"time_field": "date", "frequency": "month", "terms": ["food"]}},
)
report = verify_workflow(manifest)
```

Supply the actual metadata field, normalized terms, full source commit, validated
provenance path and new output directory. A complete five-task run additionally
passes explicit `embedding_options` (model_id, full revision and device etc.),
`entity_reviewer` and `sentiment_reviewer` callables, and the required task options
above. For an independent ranking use `entity_manifest_path`; for reuse of an
existing ranking use `ranking_manifest_path` and temporal `use_ranking=True`.
The reviewer contracts and all other per-task options are documented in the
previous phase docs. No provider is wired into this stage; callers must separately
arrange permitted model access, API budgets and privacy approvals.

## CLI

`python -m Step05_Application run config.json` reads JSON kwargs for `run_workflow`.
It can run workflows not requiring new reviewer calls, including temporal with
prior ranking artifacts. For new entity/sentiment review use the Python entry.
`python -m Step05_Application verify OUTPUT/workflow_manifest.json` independently
reopens the root manifest. For topics use the evaluation extra; for real embedding
and BERTopic also enable the embedding and topic extras. No automatic install.

## Outputs and failure semantics

The new output directory contains each stage's original files and run manifest,
shared representation artifacts and manifests, `workflow_report.json` (status
completed, stage and dependency index), and `workflow_manifest.json` (root hash
record). Root and stage completion do not assert semantic validity. The verifier
checks provenance, corpus identity, code identity of new stages, and recursively
checks registered standard manifest names and their artifacts. It does not infer
arbitrary JSON links, cryptographic authenticity, or semantic correctness. Absolute
paths remain unchanged; do not move artifacts and expect verification to work.
If a task fails, preserve partial artifacts; a fresh run uses a new directory.
No automatic retry, resume or transactional rollback. A run without a successfully
verified root manifest is not a completed workflow. Reviewer-level error outcomes
remain visible and do not imply successful semantic classifications.

## Local acceptance

`python -m Tests.phase7_acceptance OUTPUT COMMIT` runs all five actual production
entry points for both fixture domains with a single corpus per domain, actual
BoW, LDA, Gensim, TF-IDF, aggregation and statistics, deterministic embedding and
BERTopic doubles, and deterministic entity and sentiment reviewers. It checks
shared artifact identities, source quotes, known counts, and drift. New pytest
coverage checks dependency planning, independent task execution, failure without
publication, nested artifact tampering and prior ranking reuse. Phase 8 is real
cross-domain research validation, not part of local acceptance.
