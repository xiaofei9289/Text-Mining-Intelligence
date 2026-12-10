"""Local fixture acceptance with saved Phase 5 labels and synthetic shared embeddings."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from Common.artifact_io import read_json, write_json
from Common.run_manifest import file_record, write_run_manifest
from Common.evidence import SourceEvidence
from Common.evidence_manager import validate_source_evidence
from Step02_Text_Representation.embedding_representation import EmbeddingRepresentation, save_embeddings
from Step04_Evaluation.temporal_evidence import run_temporal_mining
from Tests.phase2_acceptance import CASES, verify_run
from Tests.phase5_acceptance import run_case as run_ranking


def prepare(case,output,commit):
    run_ranking(case,output,commit)
    domain=case[0]
    provenance_path=output/'corpus.provenance.json'
    corpus=pl.scan_parquet(output/'corpus.parquet')
    ids=sorted(corpus.select('document_id').collect()['document_id'].to_list())
    # Two equal vectors per observed window; reversed identity order exercises alignment.
    matrix=np.array([[1,0],[1,0],[0,1],[0,1],[-1,0],[-1,0]],dtype=np.float32)
    emb=EmbeddingRepresentation(matrix[::-1].copy(),ids[::-1],{'model_id':'fixture-only','revision':'0'*40},
                                {'actual_method':'test_double','document_count':6,'embedding_dimension':2})
    files=save_embeddings(emb,output/'embeddings')
    manifest=output/'embedding_run.json'
    write_run_manifest(manifest,'embedding',emb.parameters,commit,provenance_path,files)
    kwargs=dict(time_field='date' if domain=='yelp' else 'year',frequency='month' if domain=='yelp' else 'year',
                terms=['food','service'] if domain=='yelp' else ['transformer models','embeddings'],
                ranking_manifest_path=output/'ranking/run_manifest.json',embedding_manifest_path=manifest,
                min_documents=2,min_valid_reviews=1,end='2025-04-01' if domain=='yelp' else 2026)
    return provenance_path,corpus,kwargs


def run_case(case,output,commit):
    path,corpus,kwargs=prepare(case,output,commit)
    for name in ('temporal','temporal_replay'):
        run_temporal_mining(path,output/name,commit,**kwargs)
        verify_run(output/name/'run_manifest.json',commit,read_json(path),'temporal_mining')
    result=read_json(output/'temporal/temporal_evidence.json')
    assert result==read_json(output/'temporal_replay/temporal_evidence.json')
    assert [len(x) for x in result['periods'].values()]==[2,2,2,0]
    expected={'food':([2,1,1,0],[1,0,1,None]),'service':([2,1,0,0],[.5,0,None,None])} if case[0]=='yelp' else {
        'transformer models':([1,0,1,0],[1,None,0,None]),'embeddings':([1,1,0,0],[0,None,None,None])}
    for term,(dfs,rates) in expected.items():
        series=[r for r in result['trends'] if r['term']==term]
        assert [r['document_frequency'] for r in series]==dfs
        assert [r['positive_rate'] for r in series]==rates
        assert [r['mention_rate'] for r in series]==[d/2 for d in dfs[:3]]+[None]
    drift=result['semantic_drift']
    np.testing.assert_allclose([r['baseline_distance'] for r in drift[:3]],[0,1,2],atol=1e-6)
    assert drift[-1]['reason']=='no_documents' and drift[-1]['adjacent_distance'] is None
    count=0
    for e in [e for r in result['trends'] for e in r['mentions']]+[e for es in result['period_samples'].values() for e in es]:
        assert validate_source_evidence(SourceEvidence(**e),corpus)
        count+=1
    # Independent general term branch without entity, ranking or embedding manifests.
    run_temporal_mining(path,output/'generic',commit,time_field=kwargs['time_field'],frequency=kwargs['frequency'],terms=['text','absent'])
    generic=read_json(output/'generic/temporal_evidence.json')
    assert generic['inputs']=={} and generic['semantic_drift'] is None
    assert all(r['term_frequency']==0 for r in generic['trends'] if r['term']=='absent')
    print(f'P6_{case[0].upper()}_END_TO_END_PASS',flush=True)
    return {'domain':case[0],'document_count':6,'period_count':4,'verified_spans':count,'temporal_run':file_record(output/'temporal/run_manifest.json')}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('code_commit')
    args=parser.parse_args()
    if not __debug__: raise ValueError('Assertions required')
    output=args.output.resolve(); output.mkdir(parents=True,exist_ok=False)
    domains=[run_case(c,output/c[0],args.code_commit) for c in CASES]
    write_json(output/'phase6_acceptance.json',{'status':'passed','scope':'local_fixture_acceptance','code_commit':args.code_commit,
               'embedding_backend':'test_double','reviewer_backend':'test_double','formal_research_run':False,'domains':domains})
    print('P6_FIXTURE_ACCEPTANCE_PASS',flush=True)


if __name__=='__main__': main()
