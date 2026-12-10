
# System Architecture

## 1. Architecture Objectives

The framework follows five engineering principles:

- Simple
- General
- Understandable
- Automated
- Evidence-grounded

The system is developed independently from scratch.
Reusable algorithms and existing libraries may be
selectively adopted.

## 2. Overall Architecture

The system consists of five functional steps.

```mermaid
flowchart TD
    A[Raw Data] --> B[Step 01 Data Processing]
    B --> C[Corpus]
    C --> D[Step 02 Text Representation]
    C --> E[Step 03 Text Mining]
    D --> E
    D --> F[Step 04 Evaluation]
    E --> F
    E --> G[Step 05 Application]
    F --> G
    G --> H[Evidence-grounded Knowledge]
    B -.-> V[Evidence Management]
    D -.-> V
    E -.-> V
    F -.-> V
    G -.-> V
    L[External LLM API] -.-> E
```

The five steps describe functional responsibilities,
not a mandatory sequential execution pipeline.

## 3. Module Responsibilities

### Step 01 - Data Processing

Input:
- Raw text
- Metadata
- Data configuration

Responsibilities:
- Data loading
- Field validation
- Text preprocessing
- Sampling
- Corpus construction

Output:
- Standardized corpus
- Data statistics
- Source references
- Corpus membership records

#### Data Processing Technology

- Processing engine: Polars
- Execution model: Lazy Execution
- Large-scale execution: Streaming
- Storage format: Parquet

Use native Polars expressions for data processing
instead of Python row-by-row operations.

The logical Document contract is retained.

Large-scale corpora use a columnar representation
with three required columns:

- document_id
- text
- source_id

Additional columns represent domain-specific metadata.

Use explicit source schemas.

Prefer lazy scans and streaming sinks for large
datasets. Materialize complete results only when
required.

Performance claims must be supported by benchmarks.

### Step 02 - Text Representation

Input:
- Corpus
- Representation configuration

Responsibilities:
- N-gram representation
- Bag of Words
- TF-IDF
- Pretrained embeddings

Output:
- Vocabulary statistics
- Sparse feature matrices
- Dense embeddings
- Representation provenance

Additional methods are introduced only when required.

### Step 03 - Text Mining

Input:
- Corpus
- Text representations where required
- Metadata
- Analysis configuration

Modules:
- Topic Discovery
- Semantic Mapping
- Entity Discovery
- Retrieval and Ranking
- Temporal Mining

Output:
- Structured analysis results
- Evidence records
- Candidate claims
- Diagnostic records

External LLM APIs may assist entity validation
and evidence-constrained semantic interpretation.

Numerical computation remains the responsibility
of deterministic programs or explicitly configured
statistical algorithms.

### Step 04 - Evaluation

Responsibilities:
- Data quality evaluation
- Representation evaluation
- Downstream task evaluation
- Evidence validation
- Error analysis
- Efficiency measurement where required

Output:
- Evaluation metrics
- Validation records
- Method comparisons
- Limitations

### Step 05 - Application

Responsibilities:
- Domain adaptation
- Task orchestration
- Configuration management
- Visualization
- Evidence-grounded reporting

Yelp is the first planned application.

Core analytical modules must remain independent
of domain-specific business logic.

## 4. Task Dependencies

```mermaid
flowchart TD
    C[Corpus and Optional Representations] --> T1[Topic Discovery]
    C --> T2[Semantic Mapping]
    C --> T3[Entity Discovery]
    C --> T4[Retrieval and Ranking]
    C --> T5[Temporal Mining]
    T1 -.-> T3
    T2 -.-> T3
    T3 --> V[Validated Entity Vocabulary]
    X[External Validated Vocabulary] --> V
    V --> T4
    V --> T5
    T4 -.-> T5
```

Topic Discovery, Semantic Mapping, and Entity
Discovery can run independently.

Retrieval and Ranking requires a suitable validated
entity vocabulary.

Only the entity-specific branch of Temporal Mining
requires an entity vocabulary.

General lexical trends and semantic drift can run
independently of entity discovery.

## 5. Evidence Management

Evidence Management is a cross-cutting mechanism,
not an additional architecture layer.

Evidence categories:
- Source Evidence
- Statistical Evidence
- Semantic Evidence
- Validation Evidence

Important findings must contain:
- Claim
- Result
- Evidence
- Validation
- Explanation
- Limitations
- Provenance

Evidence references must resolve to specific data,
results, methods, and execution records.

## 6. Evidence Validation

Validation includes:
- Schema and reference integrity
- Source grounding
- Computational verification
- Semantic support
- Quality and scope assessment

Publication states:
- validated
- provisional
- withheld

A validated claim satisfies a defined publication
protocol. It does not imply universal truth.

Unsupported conclusions must not be published
as validated findings.

## 7. Dependency Rules

- Application may orchestrate all core modules.
- Text Mining may use Data Processing and
  Text Representation.
- Evaluation may inspect results and invoke
  algorithms under evaluation.
- Core modules must not depend on Application.
- Core algorithms must not depend on Evaluation.
- Shared evidence utilities must not depend on
  domain-specific modules.
- External LLM access must remain bounded.

Circular dependencies must be avoided.

## 8. Development Strategy

Development follows incremental vertical slices.

Each task includes:
- Required data processing
- Required representation methods
- Mining algorithms
- Automated tests
- Evaluation
- Evidence-grounded outputs

Directories, interfaces, and dependencies are
introduced only when required.

The framework does not require migration of the
original course notebooks.

## 9. Architecture Boundaries

The initial architecture excludes:
- Predictive modeling
- RAG
- Autonomous agents
- Tool calling
- Generative language model training
- Mandatory web services
- Mandatory vector databases

## 10. Architecture Status

Version: 0.1.0

Status: Phase 0–7 implemented and accepted on bounded fixtures.

The five-step architecture is implemented. See
[Phase 7](PHASE7_SYSTEM_INTEGRATION.md) and
[Core audit](CORE_SYSTEM_AUDIT.md) for limits and the freeze gate.
Real-model, scale and research validation remain Phase 8 work.
