"""Publish a bounded entity discovery run using the existing provenance contract."""
from pathlib import Path
import re
import json

from Common.artifact_io import read_json, write_json
from Common.evidence import SourceEvidence
from Common.evidence_manager import validate_source_evidence
from Common.provenance import verify_provenance
from Common.run_manifest import file_record, write_run_manifest
from Step01_Data_Processing.data_validator import validate_corpus
from Step03_Text_Mining.entity_candidates import extract_candidates
from Step03_Text_Mining.entity_review import review_candidates, build_vocabulary, evaluate_entities


def run_entity_discovery(provenance_path, output_dir, code_commit, reviewer, *, reviewer_identity,
                         entity_types, task_description, n_values=(1, 2, 3), min_df=1,
                         max_candidates=200, sample_size=3, max_documents=100_000, stop_words=(), gold_terms=None):
    import polars as pl
    if not re.fullmatch(r'[0-9a-f]{40}', code_commit):
        raise ValueError('Full code commit required')
    if not isinstance(reviewer_identity, dict) or not all(isinstance(reviewer_identity.get(k), str) and reviewer_identity[k].strip() for k in ('provider', 'model', 'revision')):
        raise ValueError('Reviewer provider, model and revision required')
    # Only declared non-secret identity fields are persisted.
    reviewer_identity = {k: reviewer_identity[k] for k in ('provider', 'model', 'revision')}
    path, output = Path(provenance_path).resolve(), Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(output)
    identity = file_record(path)
    provenance = read_json(path)
    if not provenance['validation']['passed'] or not verify_provenance(provenance):
        raise ValueError('Invalid provenance or hash mismatch')
    corpus = pl.scan_parquet(provenance['corpus']['path'])
    if validate_corpus(corpus) != provenance['validation']:
        raise ValueError('Corpus validation mismatch')
    n_values, stop_words = tuple(sorted(set(n_values))), tuple(sorted(set(stop_words)))
    scope = extract_candidates(corpus, n_values=n_values, min_df=min_df, max_candidates=max_candidates,
                               sample_size=sample_size, max_documents=max_documents, stop_words=stop_words)
    candidates = scope['candidates']
    contexts = dict(corpus.select('document_id', 'text').collect(engine='streaming').iter_rows())
    reviews = review_candidates(candidates, contexts, reviewer, entity_types=entity_types, task_description=task_description)
    vocabulary = build_vocabulary(candidates, reviews)
    evaluation = evaluate_entities(candidates, reviews, gold_terms)
    for c in candidates:
        for sample in c['samples']:
            if not validate_source_evidence(SourceEvidence(**sample), corpus):
                raise ValueError('Invalid original source evidence')
    parameters = {'n_values': list(n_values), 'min_df': min_df, 'max_candidates': max_candidates,
                  'sample_size': sample_size, 'max_documents': max_documents, 'stop_words': list(stop_words),
                  'entity_types': entity_types, 'task_description': task_description, 'reviewer_identity': reviewer_identity,
                  'gold_terms': sorted(gold_terms) if gold_terms is not None else None}
    report = {'status': 'provisional', 'corpus': provenance['corpus'], 'provenance': identity, 'parameters': parameters,
              'candidate_scope': scope, 'reviews': reviews, 'evaluation': evaluation,
              'limitations': ['Lexical candidate selection is bounded before exact-span filtering; not exhaustive entity detection.',
                              'Exact mentions require whole tokens separated by whitespace; lexical counts may cross punctuation.',
                              'Review samples are deterministic; acceptance is a model judgment, not semantic ground truth.',
                              'Provider identity is caller-declared; no live API or independent gold validation implied.',
                              'One normalized term per entry; aliases, polysemy and overlapping entities are not resolved.']}
    vocab = {'status': 'provisional', 'corpus': provenance['corpus'], 'entity_types': entity_types, 'entities': vocabulary}
    json.dumps(report, ensure_ascii=False, allow_nan=False)
    if file_record(path) != identity or not verify_provenance(provenance):
        raise ValueError('Input changed before publication')
    output.mkdir(parents=True, exist_ok=False)
    report_path, vocab_path, manifest_path = (output / n for n in ('entity_evidence.json', 'entity_vocabulary.json', 'run_manifest.json'))
    write_json(report_path, report)
    write_json(vocab_path, vocab)
    if file_record(path) != identity or not verify_provenance(provenance):
        raise ValueError('Input changed during publication; output not accepted')
    write_run_manifest(manifest_path, 'entity_discovery', parameters, code_commit, path, [report_path, vocab_path])
    return [report_path, vocab_path, manifest_path]
