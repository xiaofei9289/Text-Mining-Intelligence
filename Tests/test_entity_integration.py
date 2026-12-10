import json

import polars as pl
import pytest

from Step03_Text_Mining.entity_candidates import extract_candidates
from Step04_Evaluation.entity_evidence import run_entity_discovery
from Step01_Data_Processing.corpus_builder import build_corpus
from Common.artifact_io import read_json


def test_candidates_exact_and_lexical_counts():
    corpus = pl.DataFrame({'document_id':['s:1','s:2'], 'source_id':['s','s'],
                           'text':['Food service. Food, service.', 'FOOD SERVICE.']}).lazy()
    result = extract_candidates(corpus, n_values=(2,), min_df=2, max_candidates=10)
    c = next(c for c in result['candidates'] if c['term'] == 'food service')
    assert (c['term_frequency'], c['document_frequency']) == (2, 2)
    assert c['lexical_statistics']['term_frequency'] == 3
    assert [m['quote'] for m in c['mentions']] == ['Food service', 'FOOD SERVICE']
    with pytest.raises(ValueError, match='max_documents'):
        extract_candidates(corpus, max_documents=1)


def test_cross_domain_candidates(cross_domain_corpus):
    domain, corpus = cross_domain_corpus
    result = extract_candidates(corpus, n_values=(1,2), max_candidates=200)
    c = next(c for c in result['candidates'] if c['term'] == ('food' if domain == 'yelp' else 'transformer models'))
    assert (c['term_frequency'], c['document_frequency']) == ((4,4) if domain == 'yelp' else (2,2))


def test_provenance_rejection_and_no_overwrite(tmp_path):
    raw = tmp_path/'raw.jsonl'
    raw.write_text(json.dumps({'id':'1','text':'Food service.'})+'\n')
    corpus = tmp_path/'corpus.parquet'
    build_corpus(raw, corpus, {'id':pl.String,'text':pl.String}, 'id','text','s',[])
    provenance = corpus.with_suffix('.provenance.json')
    output = tmp_path/'out'
    kw = dict(reviewer_identity={'provider':'fixture','model':'test','revision':'1'}, entity_types=['item'], task_description='Find items')
    def reviewer(req):
        return {'candidate_id':req['candidate_id'],'decision':'accepted','entity_type':'item','evidence_indices':[0],'reason':'fixture'}
    run_entity_discovery(provenance, output, '0'*40, reviewer, **kw)
    assert read_json(output/'entity_vocabulary.json')['entities']
    with pytest.raises(FileExistsError):
        run_entity_discovery(provenance, output, '0'*40, reviewer, **kw)
    raw.write_text('changed')
    with pytest.raises(ValueError, match='hash mismatch'):
        run_entity_discovery(provenance, tmp_path/'bad', '0'*40, reviewer, **kw)
    assert not (tmp_path/'bad').exists()
