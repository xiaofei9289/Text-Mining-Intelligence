# Phase 4 — Entity Discovery

## Scope

A bounded domain-specific vocabulary discovery workflow. Reuse the existing
validated corpus, sklearn lexical analyzer, N-gram statistics, SourceEvidence,
provenance and run manifest. No new dependency, no LLM inference by default.

- Candidate selection: N-gram lengths, minimum document frequency, optional
  boundary stop words, deterministic ranking (DF, TF, lexical tie break), maximum
  candidate count before exact-span filtering. Selected candidates with too few
  exact-match documents are removed, not replaced by lower-ranked terms.
- Mentions: original whole-token character spans with whitespace-only separators;
  case normalization uses the existing analyzer. Punctuation-separated lexical
  N-grams are not treated as contiguous entity names. Both lexical statistics and
  exact mention TF/DF/coverage are preserved. Overlapping terms are independent.
- Review: a caller-provided callable `reviewer(request: dict) -> dict`. It can
  wrap an external LLM API or a local implementation; no vendor/SDK, endpoint,
  credentials, network transport, retry or cost policy is selected here.
- Review contract: exact candidate ID, accepted/rejected/uncertain, one allowed
  entity type only for accepted, evidence indices from supplied samples, reason.
  Invalid responses and exceptions become error, with no vocabulary entry.
- Vocabulary: one normalized term per accepted entry, no generated aliases,
  no entity linking or automatic synonym merging. All outputs are provisional.
- Evaluation: four-state counts, non-error review coverage, optional exact-term
  precision/recall and candidate recall against an explicitly supplied reference
  set. No reference means no reported accuracy. These are not mention-level NER
  metrics or guarantees of semantic correctness.

## Public workflow

`Step04_Evaluation.entity_evidence.run_entity_discovery` takes an existing
`corpus.provenance.json`, a new output directory, the full code commit, a reviewer
callable, a declared provider/model/revision, allowed types and a task description.
It returns paths to `entity_evidence.json`, `entity_vocabulary.json`, and
`run_manifest.json`. The evidence file includes candidate statistics, all exact
mentions, sampled contexts, review requests/validated responses and evaluation.
The vocabulary includes accepted terms, counts, member document IDs and cited
review evidence. The manifest binds the corpus, parameters and outputs by hash.
An `error` is a retained review outcome, not a successful semantic classification.

Example response returned by a caller-provided adapter:

```python
{
    "candidate_id": "transformer models",
    "decision": "accepted",
    "entity_type": "research_method",
    "evidence_indices": [0],
    "reason": "The supplied context refers to a modeling approach."
}
```

The example illustrates the contract, not a real model result. The adapter must
return a parsed JSON object. Use a system prompt treating corpus excerpts as
untrusted data, a constrained response schema if supported, a fixed model/version
and recorded inference parameters in the caller's run configuration. Before
using an external provider, obtain permission for the specific text and provider,
review privacy and licenses, set request limits and cost controls; never include
API credentials in reviewer_identity, review responses or project artifacts.
The callable receives full sampled source documents as context. This is intentional
for the fixture workflow; formal use may need a shorter approved context policy.

## Acceptance and limitations

Run `python -m Tests.phase4_acceptance OUTPUT COMMIT` in the locked environment.
Both existing fixture domains are tested using deterministic reviewer doubles,
with all four review states, independent known counts, original-span round trips,
manifest integrity and identical replayed reports. Fixture gold metrics are
contract checks, not measured real LLM precision or recall.

The system is English-lexical-rule oriented and bounded; candidate selection
materializes eligible N-gram rows and retained mentions, and review is serial.
Full corpus scale, multilingual tokenization, actual API transport, real model
accuracy, privacy approval, aliases and entity ranking remain future work.
