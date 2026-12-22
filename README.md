# Text Mining Intelligence

**From Raw Text to Actionable Knowledge**

Evidence-grounded text mining framework for turning unstructured text into
interpretable, traceable, verifiable, and reproducible findings.

## Status

The core framework is implemented. The repository contains the data-processing,
representation, mining, evaluation, and application modules, together with
automated tests and workflow verification.

Formal experiments were run on a private, license-restricted course corpus.
Raw reviews, embeddings, model inputs/outputs, ranking tables, and human-review
sheets are **not** published in this repository. Independent human quality
evaluation remains pending, so engineering completion is not a claim of
scientific accuracy.

## Implemented capabilities

- Data loading, validation, sampling, and Parquet corpus construction
- Lexical representations (Bag-of-Words, TF-IDF) and dense embeddings
- Topic discovery with N-gram statistics, LDA, and BERTopic
- Semantic mapping across grouped objects
- Entity candidate discovery with optional review
- Evidence retrieval and descriptive entity ranking
- Temporal mining of frequency, lexical, and semantic drift
- Evidence records, run manifests, and artifact verification

See [System Architecture](Docs/ARCHITECTURE.md) and the phase notes in `Docs/`.

## Architecture

1. Data Processing
2. Text Representation
3. Text Mining
4. Evaluation
5. Application

Evidence management is shared across all five steps.

## Setup

Python 3.12 and [uv](https://github.com/astral-sh/uv) are required.

```bash
uv sync --locked
uv run --locked python -m pytest Tests/ -q
```

Optional extras:

```bash
uv sync --locked --extra embedding --extra topic --extra evaluation
```

- `embedding`: dense sentence embeddings
- `topic`: BERTopic, UMAP, and HDBSCAN
- `evaluation`: Gensim topic-coherence metrics

## Workflow entry points

Python:

```python
from Step05_Application.workflow import run_workflow, verify_workflow
```

CLI, for workflows that do not require new reviewer calls:

```bash
uv run --locked python -m Step05_Application run config.json
uv run --locked python -m Step05_Application verify OUTPUT/workflow_manifest.json
```

Entity discovery and sentiment ranking require caller-supplied reviewer
functions. No external model provider is wired in by default.

## Data and privacy

This repository publishes source code, tests, and small synthetic fixtures only.
It does not include the private course corpus or formal experiment outputs.

Do not treat fixture tests, quote matching, or engineering pass rates as
evidence of semantic accuracy, ranking quality, or causal claims.

## Scope and limitations

The current scope covers descriptive analysis, exploratory knowledge discovery,
and evidence-grounded decision support.

Predictive modeling, RAG, agents, tool calling, and generative model training
are outside the current scope.

Text mining results alone do not establish causality or objective truth.
Independent human evaluation and cross-domain validation are still open.

## License

MIT. See [LICENSE](LICENSE).
