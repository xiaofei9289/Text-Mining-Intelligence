# Phase 3 — Semantic Mapping

## Scope

Compare explicitly grouped objects using both document-level TF-IDF and pretrained
embeddings. Phase 2 topic models are not required. Use one string-valued group
field per document (`business_id`, `journal`, or another supplied metadata field).
No domain-specific identifiers are hardcoded in production. Missing/blank groups
and inconsistent document IDs are errors. Multi-label groups and large-scale
approximate search are outside this phase.

## Library-first implementation

- `build_tfidf`: sklearn `TfidfTransformer` applied to the existing BoW; shared
  smoothed IDF fitted on the entire document scope, L2-normalized rows, optional
  sublinear TF. Empty BoW rows are preserved. Save/load CSR, IDF, vocabulary and IDs.
- `build_objects`: Polars metadata selection; SciPy sparse membership matrix for
  equal-document-weight means of both representations. No averaging of unrelated
  feature spaces. Zero lexical or cancelled semantic means remain explicit.
- `similarity_matrix`: sklearn cosine similarity; undefined zero/near-zero
  profiles (norm <= 1e-12) have NaN matrix rows/columns, null JSON scores.
- `build_mapping`: directed top-k neighbors (no self, ties by object ID), optional
  sklearn average-linkage clustering on precomputed cosine distance. No default
  cluster count. Invalid cluster scope is reported as unavailable.
- `evaluate_mapping`: silhouette per method, Spearman across common off-diagonal
  object pairs, nearest-neighbor Jaccard and ARI on nontrivial common clusters.
  Separate `previous` mappings can measure repeat-run agreement; matching corpus,
  method and scope must be established by the caller. No automatic parameter search.
- `run_mapping`: one small public workflow that checks a registered input manifest,
  builds both representations, writes intermediate profiles and cosine matrices,
  emits object members, exact source quotes, shared lexical cosine contributions
  and method-specific mapping/evaluation. Reports are provisional.

## Example (after building a validated corpus with group metadata)

```python
from pathlib import Path
import polars as pl
from Common.run_manifest import write_run_manifest
from Step02_Text_Representation.bow_representation import build_bow, save_bow
from Step02_Text_Representation.embedding_representation import build_embeddings, save_embeddings
from Step04_Evaluation.mapping_evidence import run_mapping

# Supply actual model ID, full model revision and Git commit; use a new run directory.
root = Path("Outputs/mapping_run_001").resolve()
root.mkdir(parents=True, exist_ok=False)
corpus = pl.scan_parquet("Data/processed/corpus.parquet")
provenance = Path("Data/processed/corpus.provenance.json")
# model_id, revision, code_commit and group_field must be supplied by the caller.
bow_paths = save_bow(build_bow(corpus), root / "bow")
embedding_paths = save_embeddings(
    build_embeddings(corpus, model_id=model_id, revision=revision), root / "embeddings"
)
inputs = root / "mapping_inputs.json"
write_run_manifest(inputs, "mapping_inputs", {"group_field": group_field},
                   code_commit, provenance, bow_paths + embedding_paths)
paths = run_mapping(inputs, root / "mapping", code_commit, group_field,
                    top_k=5, n_clusters=None)
```

The example is a future real-model usage pattern, not an executed experiment.
Use a suitable hardware/model configuration. Both representations must cover the
same corpus, with a single common embedding model/revision and vocabulary. The
manifest and hashes establish artifact identities, not scientific correctness or
proof of the original model computation. Output paths are absolute under the
existing manifest contract. Failed partial outputs must not be accepted.

## Acceptance and limits

`uv run --locked --extra evaluation python -m pytest Tests/ -q -rs` and
`uv run --locked --extra evaluation python -m Tests.phase3_acceptance OUTPUT COMMIT`
exercise the numerical and fixture workflows. The phase delivery script runs these
before commit and reruns the fixture workflow with the committed identity. The
preflight report is candidate-only (base commit plus the recorded staged patch/tree).

Default limits: 100,000 documents, 200 objects. These are bounded local workflow
settings, not demonstrated production capacity. Dense object matrices and all
unordered object pairs are quadratic in the number of objects. Source quotes are
ID-ordered samples; they do not certify semantic relevance. Lexical term evidence
shows sampled source terms and lexical contribution, not an explanation of the
embedding model. The two scores are not calibrated onto a common scale. Real
embedding inference, real corpus processing, scalability and research validation
remain separate future cloud work.
