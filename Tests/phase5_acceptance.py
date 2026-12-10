"""Phase 5 fixture run with deterministic entity and sentiment test doubles."""
import argparse
import json
from pathlib import Path

import polars as pl
from Common.artifact_io import read_json, write_json
from Common.run_manifest import file_record
from Common.evidence import SourceEvidence
from Common.evidence_manager import validate_source_evidence
from Step04_Evaluation.ranking_evidence import run_entity_ranking
from Tests.phase2_acceptance import CASES, verify_run
from Tests.phase4_acceptance import run_case as run_entities


def fixture_sentiment(req):
    term, doc = req['term'], req['document_id'].split(':')[-1]
    # Deterministic labels for this small fixture only, not actual sentiment inference.
    labels = {('food','r001'):'positive',('food','r002'):'positive',('food','r004'):'negative',('food','r005'):'positive',
              ('service','r001'):'positive',('service','r002'):'negative',('service','r004'):'negative',
              ('transformer models','p001'):'positive',('transformer models','p005'):'neutral',
              ('embeddings','p002'):'neutral',('embeddings','p004'):'uncertain'}
    return {'term':term,'document_id':req['document_id'],'label':labels[term,doc],
            'evidence_indices':[0],'reason':'deterministic fixture label only'}


def run_case(case, output, commit):
    domain, filename, id_field, text_field, metadata, _, _ = case
    run_entities(case, output, commit)
    path = output/'corpus.parquet'
    provenance = read_json(path.with_suffix('.provenance.json'))
    entity_run = output/'entities/run_manifest.json'
    terms = ['food','service'] if domain=='yelp' else ['transformer models','embeddings']
    kwargs = dict(reviewer_identity={'provider':'test_double','model':'fixture','revision':'v1'},
                  group_field='business_id' if domain=='yelp' else 'journal', terms=terms,
                  task_description='Fixture target sentiment only', min_valid_documents=1, min_review_coverage=.5)
    for name in ('ranking','ranking_replay'):
        run_entity_ranking(entity_run,output/name,commit,fixture_sentiment,**kwargs)
        verify_run(output/name/'run_manifest.json',commit,provenance,'entity_ranking')
    report = read_json(output/'ranking/ranking_evidence.json')
    ranking = read_json(output/'ranking/entity_rankings.json')
    assert report == read_json(output/'ranking_replay/ranking_evidence.json')
    assert ranking == read_json(output/'ranking_replay/entity_rankings.json')
    assert ranking['rankings']==report['rankings']
    expected = {'food':{'b001':(2,2,1.0,1),'b002':(1,1,0.0,3),'b003':(1,1,1.0,1)},
                'service':{'b001':(2,2,.5,1),'b002':(1,1,0.0,2),'b003':(0,0,None,None)}} if domain=='yelp' else {
                'transformer models':{'Journal A':(2,2,.5,1),'Journal B':(0,0,None,None)},
                'embeddings':{'Journal A':(0,0,None,None),'Journal B':(2,1,0.0,1)}}
    for entry in report['rankings']:
        assert {r['object_id']:(r['matched_documents'],r['valid_documents'],r['positive_rate'],r['rank']) for r in entry['objects']}==expected[entry['term']]
    corpus = pl.scan_parquet(path)
    raw = {f'{domain}:{r[id_field]}':r[text_field] for r in map(json.loads,(output/filename).read_text().splitlines())}
    count=0
    for record in report['reviews']:
        for pair in record['request']['evidence']:
            for e in pair.values():
                assert raw[e['document_id']][e['start']:e['end']]==e['quote']
                assert validate_source_evidence(SourceEvidence(**e),corpus)
                count+=1
    assert len(report['reviews'])==(7 if domain=='yelp' else 4)
    print(f'P5_{domain.upper()}_END_TO_END_PASS',flush=True)
    return {'domain':domain,'document_count':len(raw),'review_count':len(report['reviews']),'verified_spans':count,
            'ranking_run':file_record(output/'ranking/run_manifest.json')}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('code_commit')
    args=parser.parse_args()
    if not __debug__: raise ValueError('Assertions required')
    output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=False)
    domains=[run_case(case,output/case[0],args.code_commit) for case in CASES]
    write_json(output/'phase5_acceptance.json',{'status':'passed','scope':'local_fixture_acceptance',
               'code_commit':args.code_commit,'reviewer_backend':'test_double','formal_research_run':False,'domains':domains})
    print('P5_FIXTURE_ACCEPTANCE_PASS',flush=True)


if __name__=='__main__':
    main()
