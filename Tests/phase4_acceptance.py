"""Cross-domain fixture acceptance; reviewer is deliberately a test double."""
import argparse
import json
from pathlib import Path

import polars as pl

from Common.artifact_io import read_json, write_json
from Common.evidence import SourceEvidence
from Common.evidence_manager import validate_source_evidence
from Common.run_manifest import file_record
from Step01_Data_Processing.corpus_builder import build_corpus
from Step04_Evaluation.entity_evidence import run_entity_discovery
from Tests.phase2_acceptance import FIXTURES, CASES, verify_run


def run_case(case, output, commit):
    domain, filename, id_field, text_field, metadata, _, _ = case
    output.mkdir()
    source = output / filename
    source.write_bytes((FIXTURES / filename).read_bytes())
    path = output / 'corpus.parquet'
    provenance = build_corpus(source, path, {id_field: pl.String, text_field: pl.String, **metadata},
                              id_field, text_field, domain, list(metadata))
    corpus = pl.scan_parquet(path)
    gold = {'food':4, 'service':3} if domain == 'yelp' else {'transformer models':2, 'embeddings':2}
    uncertain = 'prices' if domain == 'yelp' else 'text'
    error = 'restaurant' if domain == 'yelp' else 'documents'
    kind = 'review_aspect' if domain == 'yelp' else 'research_method'
    def reviewer(req):
        term = req['term']
        if term == error:
            raise RuntimeError('fixture simulated failure')
        status = 'accepted' if term in gold else 'uncertain' if term == uncertain else 'rejected'
        return {'candidate_id':req['candidate_id'], 'decision':status,
                'entity_type':kind if status == 'accepted' else None,
                'evidence_indices':[0] if status == 'accepted' else [], 'reason':'deterministic fixture only'}
    kwargs = dict(reviewer_identity={'provider':'test_double','model':'fixture','revision':'v1'},
                  entity_types=[kind], task_description='Fixture-specific test vocabulary only',
                  n_values=(1,2), max_candidates=200, gold_terms=set(gold))
    for name in ('entities','replay'):
        run_entity_discovery(path.with_suffix('.provenance.json'), output/name, commit, reviewer, **kwargs)
        verify_run(output/name/'run_manifest.json', commit, provenance, 'entity_discovery')
    report = read_json(output/'entities/entity_evidence.json')
    vocab = read_json(output/'entities/entity_vocabulary.json')
    assert report == read_json(output/'replay/entity_evidence.json')
    assert vocab == read_json(output/'replay/entity_vocabulary.json')
    assert {v['term']:v['term_frequency'] for v in vocab['entities']} == gold
    assert {v['term']:v['document_frequency'] for v in vocab['entities']} == gold
    assert all(report['evaluation']['decisions'][s] > 0 for s in ('accepted','rejected','uncertain','error'))
    assert report['evaluation']['gold_comparison']['precision'] == report['evaluation']['gold_comparison']['recall'] == 1
    raw = {f'{domain}:{r[id_field]}':r[text_field] for r in map(json.loads, source.read_text().splitlines())}
    count = 0
    for c in report['candidate_scope']['candidates']:
        assert c['term_frequency'] == len(c['mentions'])
        assert c['document_frequency'] == len(set(m['document_id'] for m in c['mentions']))
        for m in c['mentions']:
            assert raw[m['document_id']][m['start']:m['end']] == m['quote']
            assert validate_source_evidence(SourceEvidence(**m), corpus)
            count += 1
    print(f'P4_{domain.upper()}_END_TO_END_PASS', flush=True)
    return {'domain':domain, 'document_count':len(raw), 'candidate_count':report['evaluation']['candidate_count'],
            'decisions':report['evaluation']['decisions'], 'verified_mentions':count,
            'entity_run':file_record(output/'entities/run_manifest.json')}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('code_commit')
    args = parser.parse_args()
    if not __debug__:
        raise ValueError('Assertions required')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    domains = [run_case(case, output/case[0], args.code_commit) for case in CASES]
    write_json(output/'phase4_acceptance.json', {'status':'passed','scope':'local_fixture_acceptance',
               'code_commit':args.code_commit,'reviewer_backend':'test_double','formal_research_run':False,'domains':domains})
    print('P4_FIXTURE_ACCEPTANCE_PASS', flush=True)


if __name__ == '__main__':
    main()
