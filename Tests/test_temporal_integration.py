import pytest
from pathlib import Path
from Common.artifact_io import read_json, write_json
from Common.run_manifest import file_record
from Tests.phase2_acceptance import CASES
from Tests.phase6_acceptance import prepare
from Step04_Evaluation.temporal_evidence import run_temporal_mining


@pytest.fixture
def inputs(tmp_path):
    return prepare(CASES[0],tmp_path/'fixture','0'*40)


def test_publication_and_scope(inputs,tmp_path):
    path,_,kwargs=inputs
    kwargs.update(scope_field='business_id',scope_value='b001',min_documents=1)
    out=tmp_path/'scoped'
    paths=run_temporal_mining(path,out,'0'*40,**kwargs)
    r=read_json(paths[0]); assert len(r['periods']['2025-01-01'])==2
    assert all(not docs for p,docs in r['periods'].items() if p!='2025-01-01')
    with pytest.raises(FileExistsError): run_temporal_mining(path,out,'0'*40,**kwargs)


def test_tamper_ranking(inputs,tmp_path):
    path,_,kwargs=inputs
    manifest=kwargs['ranking_manifest_path']; report=manifest.parent/'ranking_evidence.json'
    data=read_json(report); data['reviews'][0]['request']['document_id']='fake'; write_json(report,data)
    with pytest.raises(ValueError,match='hash mismatch'): run_temporal_mining(path,tmp_path/'bad','0'*40,**kwargs)
    run=read_json(manifest); run['artifacts']=[file_record(report) if r['path']==str(report) else r for r in run['artifacts']]; write_json(manifest,run)
    with pytest.raises(ValueError,match='identity or evidence'): run_temporal_mining(path,tmp_path/'bad','0'*40,**kwargs)
    assert not (tmp_path/'bad').exists()


def test_embedding_identity(inputs,tmp_path):
    path,_,kwargs=inputs
    manifest=kwargs['embedding_manifest_path']; run=read_json(manifest)
    meta=next(Path(r['path']) for r in run['artifacts'] if Path(r['path']).name=='embedding_metadata.json')
    data=read_json(meta); data['document_ids'][0]='fake'; write_json(meta,data)
    run['artifacts']=[file_record(meta) if r['path']==str(meta) else r for r in run['artifacts']]; write_json(manifest,run)
    with pytest.raises(ValueError,match='Embedding document identity'): run_temporal_mining(path,tmp_path/'bad','0'*40,**kwargs)
