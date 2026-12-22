# P8.01 — Core system audit and freeze gate

Audit base: `6eabfaf56b925939ce815305cb1de4fa80425b3f`, tree
`22093516622e7b1f2639f92cb3badbbb0dea1294`. This is a source review of
34 production Python files (3433 lines before the publication fix, including
blank lines and comments), not a new real-model experiment. Phase 7's recorded
baseline is 217 passed, one expected opt-in BERTopic skip. The candidate freeze
requires the full regression and the existing two-domain workflow acceptance
again. The proposed local annotated tag is `core-v0.1.0`.

## Architecture and reuse

| Layer | Reviewed implementation | Decision |
| --- | --- | --- |
| Common | Dataclasses, exact Unicode spans, JSON and SHA256 file records | Retain shared contracts |
| Data processing | Explicit JSONL schema, lazy selection, streaming Parquet sink and validation | Retain; measure full corpus preparation separately |
| Representation | CountVectorizer, TfidfTransformer, SentenceTransformer, SciPy and NumPy aggregation | Retain; bounded collection is not unlimited streaming |
| Topics | Native sklearn LDA, BERTopic with UMAP/HDBSCAN, Gensim coherence, independent N-gram recount | Retain; real backend and repeated experiments pending |
| Mapping | Common-space mean profiles, sklearn cosine and agglomerative clustering | Retain; quadratic pair reporting bounded by object count |
| Entities | Existing lexical counts and contiguous original-token matches, callable review | Retain; reviewer and language/domain quality pending |
| Ranking | Exact entity/document retrieval, callable target sentiment, explicit denominator and support rules | Retain; not population-level inference |
| Temporal | Calendar bins, shared-space centroids, previously reviewed labels | Retain; descriptive only |
| Application | Explicit task plan, one shared encoder, recursive file verification | Fix publication ordering; keep synchronous API/CLI |

No new dependency, general-purpose pipeline framework, service, cache, vector
index, algorithm, or broad refactor is warranted by this review. NumPy/SciPy
are imported directly but resolved transitively in the existing uv lock; retain
that exact lock for this freeze. Consider direct declarations in a separate
packaging change when the package contract is expanded, not during this freeze.

## Finding fixed by this candidate

`Step05_Application/workflow.py`: the final workflow report and manifest were
written before `verify_workflow` returned. A failure at that boundary could
leave a published manifest and a report claiming completion. The candidate
writes a pending manifest in the same directory, verifies it, then renames it
to the final name. On a Python exception (including KeyboardInterrupt), remove
only the pending manifest and root report; preserve stage artifacts. A new
integration test injects final verification failure and checks that no root
completion artifacts remain. The final manifest is the completion marker;
this is not a transactional filesystem guarantee or crash recovery (SIGKILL,
power failure or concurrent external modification are not covered).

## Required before real runs (Phase 8 gates, not freeze blockers)

- **Environment:** run the real embedding and opt-in BERTopic tests in the
  target Linux/GPU environment, with the actual locked packages and pinned model
  revision. Record `uv.lock` hash, full installed package versions, Python,
  GPU/driver/CUDA, precision, batch size, seed and source commit. The current
  manifest environment records only Python/Polars globally; stage diagnostics
  add some, not all, library versions. A caller-provided commit is not a Git
  attestation; the experiment launcher must verify the actual tracked tree.
- **Review APIs:** entity and sentiment backends are callables; neither is a
  production API client. `entity_review.py` sends entire sampled document text,
  while retrieval uses local context windows. Review text is untrusted input.
  Before sending any real corpus to a provider, establish licensing, privacy,
  minimal payload, prompt isolation, response schema, timeout, bounded cost and
  retry policy. Record actual prompt/provider/model settings without secrets.
  A structurally valid output is not evidence of semantic accuracy. An all-error
  reviewer can finish a workflow; require explicit quality/coverage gates before
  treating a run as a formal research result.
- **Corpus scope:** `collect_documents` defaults to 100,000 documents and rejects
  overflow rather than truncating. Use explicit, reproducible sample construction
  with source hashes, sampling policy, exclusions and metadata completeness;
  do not increase the limit blindly. JSONL/Parquet foundation is lazy, but
  models and several evidence modules collect bounded text and vectors in memory.
- **Portability:** manifests use absolute paths, and workflow verification requires
  exact provenance record identity. Keep a stable cloud directory layout; preserve
  source, Parquet, outputs, manifest paths and hashes. A relocated archive needs
  an explicit offline path mapping; do not silently rewrite the original manifests.
- **Quality:** predefine human-annotated evaluation samples, target entity types,
  reference rankings/labels and sampling policy before formal experiments. Do not
  interpret fixture tests or source quote equality as scientific validity.
  For standalone topic evaluation, the reference corpus count is not a content
  identity check; the integrated workflow registers its reference corpus record.
  Require explicit reference hashes for any externally supplied reference corpus.

## Defer until pilot data justifies changes

- `entity_candidates.py` collects candidate statistics before applying top-k and
  exact-span filtering; it retains all selected mentions. `exact_mentions` also
  constructs an analyzer per call. `topic_evidence.py` repeats N-gram scans for
  independent checks, and `workflow.py` rehashes raw/corpus files per distinct
  manifest. Measure cost before optimizing; do not remove independent checks.
- `build_objects` and `similarity_matrix` default to 200 objects; mapping stores
  all unordered pairs (19,900 at 200 objects). Keep the bound for category-level
  pilots; top-k/blockwise or ANN is a later research-driven change, not a default.
- Embedding holds all selected texts and a dense float32 array; 100,000 x 4096
  float32 elements alone would occupy 1.6384 GB, excluding temporaries/model.
  This is a sizing example, not a selected model or measured capacity.
- Entity discovery is bounded lexical candidate selection, not exhaustive NER;
  ranking uses one label per entity/document and descriptive positive fractions;
  temporal drift is document-centroid distance, not causal or word-sense proof.
  Evaluate selection bias, sample size, alias ambiguity, label quality,
  uncertainty and sensitivity at the experiment layer. Missing periods and
  zero-vector/insufficient-support cases are already explicit.
- A single root manifest is an integrity inventory, not a signature or proof
  of how results were computed. SHA256 detects differences relative to the
  recorded digest, not malicious rewriting of the entire chain.
- English-oriented tokenization is not a validated multilingual segmenter.
  Scope the first cross-domain comparison accordingly.

## Freeze and scope

Update the stale status sections in architecture and engineering standards.
README and .gitignore have pre-existing local edits: do not overwrite or stage
those files as part of this candidate. The tracked README still describes
Phase 0 and needs intentional reconciliation before public release. Preserve
other local files and the historical refactor branch. Freeze only the reviewed
commit after regression, dual-domain fixture acceptance, archive verification
and explicit local tag creation. No push, real model downloads, corpus run,
API calls, formal experiment or public release is authorized by this gate.
