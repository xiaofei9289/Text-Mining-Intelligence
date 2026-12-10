"""Check actual application entry and root manifest across existing task outputs."""
import json
from pathlib import Path
import pytest
from Common.artifact_io import read_json
from Step05_Application.workflow import run_workflow, verify_workflow
from Tests.phase7_acceptance import prepare_corpus
from Tests.phase2_acceptance import CASES
from Tests.phase5_acceptance import run_case as prepare_ranking
from Step04_Evaluation import temporal_evidence

COMMIT = '0'*40
TASKS = {'temporal': {'time_field':'date','frequency':'month','terms':['food','absent']}}


@pytest.fixture
def corpus_path(tmp_path):
    return prepare_corpus(CASES[0], tmp_path/'corpus')


def test_independent_temporal_and_no_overwrite(corpus_path,tmp_path):
    out = tmp_path/'workflow'
    manifest = run_workflow(corpus_path,out,COMMIT,TASKS)
    report = verify_workflow(manifest)
    assert report['tasks'] == ['temporal'] and report['inputs'] == report['intermediate'] == {}
    assert list(report['stages']) == ['temporal']
    data = read_json(out/'temporal/temporal_evidence.json')
    assert data['semantic_drift'] is None and not data['inputs']
    assert [r['document_frequency'] for r in data['trends'] if r['term']=='food'] == [2,1,1]
    with pytest.raises(FileExistsError): run_workflow(corpus_path,out,COMMIT,TASKS)


def test_nested_artifact_tamper(corpus_path,tmp_path):
    out = tmp_path/'workflow'
    manifest = run_workflow(corpus_path,out,COMMIT,TASKS)
    target = out/'temporal/tfidf/tfidf_metadata.json'
    target.write_text(target.read_text()+'\n')
    with pytest.raises(ValueError,match='Artifact hash mismatch'): verify_workflow(manifest)


def test_failed_task_no_completed_manifest(corpus_path,tmp_path,monkeypatch):
    def fail(*args,**kwargs): raise RuntimeError('fixture failure')
    monkeypatch.setattr(temporal_evidence,'run_temporal_mining',fail)
    out = tmp_path/'failed'
    with pytest.raises(RuntimeError,match='fixture failure'): run_workflow(corpus_path,out,COMMIT,TASKS)
    assert out.exists() and not (out/'workflow_manifest.json').exists()
    assert not (out/'workflow_report.json').exists()


def test_existing_ranking_reuse(tmp_path):
    root = tmp_path/'previous'
    prepare_ranking(CASES[0],root,COMMIT)
    rank = root/'ranking/run_manifest.json'
    tasks = {'temporal': {'time_field':'date','frequency':'month','terms':['food'],'use_ranking':True,'min_valid_reviews':1}}
    manifest = run_workflow(root/'corpus.provenance.json',tmp_path/'workflow',COMMIT,tasks,ranking_manifest_path=rank)
    report = verify_workflow(manifest)
    assert report['tasks'] == ['temporal'] and Path(report['inputs']['ranking']['path']) == rank
    result = read_json(manifest.parent/'temporal/temporal_evidence.json')
    assert [r['positive_rate'] for r in result['trends']] == [1,0,1]
    # The prior entity vocabulary is transitively linked, even when not directly supplied.
    vocab = root/'entities/entity_vocabulary.json'
    vocab.write_text(vocab.read_text()+'\n')
    with pytest.raises(ValueError,match='Artifact hash mismatch'): verify_workflow(manifest)


def test_final_verification_failure_no_completion(corpus_path,tmp_path,monkeypatch):
    from Step05_Application import workflow
    out = tmp_path/'failed_publication'
    def fail(path):
        assert Path(path).is_file()
        assert not (out/'workflow_manifest.json').exists()
        raise RuntimeError('final verification failure')
    monkeypatch.setattr(workflow,'verify_workflow',fail)
    with pytest.raises(RuntimeError,match='final verification failure'):
        run_workflow(corpus_path,out,COMMIT,TASKS)
    assert (out/'temporal/run_manifest.json').exists()
    assert not (out/'workflow_manifest.json').exists()
    assert not (out/'workflow_manifest.pending.json').exists()
    assert not (out/'workflow_report.json').exists()
