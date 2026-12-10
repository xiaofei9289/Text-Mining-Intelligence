"""All five production task workflows, one corpus and shared representation build."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl
from Common.artifact_io import read_json, write_json
from Common.run_manifest import file_record
from Step01_Data_Processing.corpus_builder import build_corpus
from Step02_Text_Representation import embedding_representation as emb
from Step02_Text_Representation import bow_representation as bow
from Step03_Text_Mining import bertopic_modeling as bt
from Step05_Application.workflow import run_workflow, verify_workflow
from Tests.phase2_acceptance import CASES, FIXTURES
from Tests.phase5_acceptance import fixture_sentiment


def prepare_corpus(case, root):
    domain, filename, id_field, text_field, metadata, _, _ = case
    root.mkdir(parents=True, exist_ok=False)
    source = root/filename
    source.write_bytes((FIXTURES/filename).read_bytes())
    build_corpus(source, root/'corpus.parquet', {id_field:pl.String, text_field:pl.String, **metadata},
                 id_field, text_field, domain, list(metadata))
    return root/'corpus.provenance.json'


def run_case(case, root, commit):
    domain, filename, _, text_field, _, expected, keywords = case
    provenance = prepare_corpus(case, root)
    raw = [json.loads(line) for line in (root/filename).read_text().splitlines()]
    # One shared encoder and one shared set of vectors for all tasks.
    vectors = dict(zip([r[text_field] for r in raw], [[1,0],[1,0],[0,1],[0,1],[-1,0],[-1,0]], strict=True))
    labels = dict(zip(vectors, [0,0,1,0,1,-1], strict=True))
    class Encoder:
        def get_sentence_embedding_dimension(self): return 2
        def encode(self, texts, **kwargs): return np.asarray([vectors[t] for t in texts],dtype=np.float32)
    def fit_topics(texts, matrix, *args):
        np.testing.assert_array_equal(matrix, np.asarray([vectors[t] for t in texts],dtype=np.float32))
        assigned = [labels[t] for t in texts]
        return assigned, [0 if t == -1 else .8 for t in assigned], {i:[(a,.6),(b,.4)] for i,(a,b) in enumerate(keywords)}, {'actual_method':'test_double'}
    gold = ['food','service'] if domain == 'yelp' else ['transformer models','embeddings']
    kind = 'review_aspect' if domain == 'yelp' else 'research_method'
    identity = {'provider':'test_double','model':'fixture','revision':'v1'}
    group = 'business_id' if domain == 'yelp' else 'journal'
    def review(req):
        accepted = req['term'] in gold
        return {'candidate_id':req['candidate_id'], 'decision':'accepted' if accepted else 'rejected',
                'entity_type':kind if accepted else None,'evidence_indices':[0] if accepted else [],'reason':'fixture only'}
    tasks = {'topics':{'ngrams':[*expected,'zzabsentfixtureterm'],'lda':{'n_topics':2,'max_iter':5},
                       'bertopic':{'n_neighbors':2,'n_components':2,'min_cluster_size':2,'min_samples':1},'top_words':2},
             'mapping':{'group_field':group,'top_k':1},
             'entities':{'reviewer_identity':identity,'entity_types':[kind],'task_description':'fixture only','n_values':(1,2)},
             'ranking':{'reviewer_identity':identity,'group_field':group,'terms':gold,'task_description':'fixture only','min_valid_documents':1},
             'temporal':{'time_field':'date' if domain=='yelp' else 'year','frequency':'month' if domain=='yelp' else 'year',
                         'terms':gold,'use_embeddings':True,'use_ranking':True,'use_entities':True,'min_documents':2,'min_valid_reviews':1,
                         'end':'2025-04-01' if domain=='yelp' else 2026}}
    out = root/'workflow'
    with patch.object(emb,'_load_encoder',return_value=(Encoder(),{'actual_method':'test_double'})) as encoder, \
         patch.object(bt,'_fit_model',side_effect=fit_topics) as topic_backend, \
         patch.object(bow,'build_bow',wraps=bow.build_bow) as bow_calls:
        manifest = run_workflow(provenance,out,commit,tasks,embedding_options={'model_id':'fixture-only','revision':'0'*40,'device':'cpu','dtype':'float32'},
                                entity_reviewer=review,sentiment_reviewer=fixture_sentiment)
        assert encoder.call_count == topic_backend.call_count == 1
        # One shared BoW for topics/mapping and one separately parameterized temporal BoW.
        assert bow_calls.call_count == 2
    report = verify_workflow(manifest)
    assert report['tasks'] == ['topics','mapping','entities','ranking','temporal']
    topic = read_json(out/'topics/topic_evidence.json')
    for row in topic['ngram_evidence']:
        stats = row['statistics']; term = stats['ngram']
        assert (stats['term_frequency'],stats['document_frequency']) == expected.get(term,(0,0))
    vocab = read_json(out/'entities/entity_vocabulary.json')
    assert {e['term'] for e in vocab['entities']} == set(gold)
    ranking = read_json(out/'ranking/ranking_evidence.json')
    assert len(ranking['reviews']) == (7 if domain=='yelp' else 4)
    temporal = read_json(out/'temporal/temporal_evidence.json')
    assert [len(x) for x in temporal['periods'].values()] == [2,2,2,0]
    np.testing.assert_allclose([r['baseline_distance'] for r in temporal['semantic_drift'][:3]],[0,1,2],atol=1e-6)
    assert temporal['inputs']['ranking'] == report['stages']['ranking']
    assert temporal['inputs']['embeddings'] == report['intermediate']['embedding']
    mapping_inputs = read_json(out/'mapping_inputs.json')
    for name in ('lda','bertopic'):
        r = read_json(out/f'{name}_run.json')
        expected_names = {'bow_matrix.npz','bow_metadata.json'} if name=='lda' else {'embedding_matrix.npy','embedding_metadata.json'}
        assert [a for a in r['artifacts'] if Path(a['path']).name in expected_names] == [a for a in mapping_inputs['artifacts'] if Path(a['path']).name in expected_names]
    # Validate all original quotes present in the five reports, using raw source text.
    raw_by_id = {f'{domain}:{r[case[2]]}':r[text_field] for r in raw}
    def check_quotes(node):
        if isinstance(node,dict):
            count = 0
            if {'document_id','source_id','start','end','quote'} <= node.keys():
                assert node['source_id'] == domain and raw_by_id[node['document_id']][node['start']:node['end']] == node['quote']
                count += 1
            return count + sum(check_quotes(v) for v in node.values())
        return sum(check_quotes(v) for v in node) if isinstance(node,list) else 0
    quotes = sum(check_quotes(read_json(out/task/name)) for task,name in [('topics','topic_evidence.json'),('mapping','mapping_evidence.json'),
                    ('entities','entity_evidence.json'),('ranking','ranking_evidence.json'),('temporal','temporal_evidence.json')])
    assert quotes > 0
    print(f'P7_{domain.upper()}_END_TO_END_PASS',flush=True)
    return {'domain':domain,'document_count':6,'tasks':report['tasks'],'verified_quotes':quotes,'workflow_manifest':file_record(manifest)}


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('output',type=Path); parser.add_argument('code_commit'); args=parser.parse_args()
    if not __debug__: raise ValueError('Assertions required')
    out=args.output.resolve(); out.mkdir(parents=True,exist_ok=False)
    domains=[run_case(c,out/c[0],args.code_commit) for c in CASES]
    write_json(out/'phase7_acceptance.json',{'status':'passed','scope':'local_fixture_acceptance','code_commit':args.code_commit,
        'embedding_backend':'test_double','bertopic_backend':'test_double','reviewer_backend':'test_double','formal_research_run':False,'domains':domains})
    print('P7_FIXTURE_ACCEPTANCE_PASS',flush=True)


if __name__=='__main__': main()
