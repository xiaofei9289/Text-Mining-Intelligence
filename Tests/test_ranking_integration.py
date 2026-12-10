import pytest
from Common.artifact_io import read_json, write_json
from Common.run_manifest import file_record
from Step04_Evaluation.ranking_evidence import run_entity_ranking
from Tests.phase2_acceptance import CASES
from Tests.phase4_acceptance import run_case
from Tests.phase5_acceptance import fixture_sentiment


@pytest.fixture
def ranking_input(tmp_path):
    root=tmp_path/'fixture'
    run_case(CASES[0],root,'0'*40)
    return root/'entities/run_manifest.json'


def invoke(path,out,**changes):
    kwargs=dict(reviewer_identity={'provider':'test_double','model':'fixture','revision':'v1'},
                group_field='business_id',terms=['food'],task_description='fixture',min_valid_documents=1)
    kwargs.update(changes)
    return run_entity_ranking(path,out,'0'*40,fixture_sentiment,**kwargs)


def test_publish_and_no_overwrite(ranking_input,tmp_path):
    out=tmp_path/'rank'
    paths=invoke(ranking_input,out)
    assert len(paths)==3 and read_json(paths[0])['rankings'][0]['ranked_object_ids']==['b001','b003','b002']
    with pytest.raises(FileExistsError): invoke(ranking_input,out)


@pytest.mark.parametrize('changes,pattern',[({'terms':['not approved']},'Unknown'),({'group_field':'stars'},'metadata'),
                                          ({'max_review_requests':1},'max_review_requests')])
def test_reject_scope_before_review(ranking_input,tmp_path,changes,pattern):
    with pytest.raises(ValueError,match=pattern): invoke(ranking_input,tmp_path/'bad',**changes)
    assert not (tmp_path/'bad').exists()


def test_tampered_vocab(ranking_input,tmp_path):
    vocab=ranking_input.parent/'entity_vocabulary.json'
    data=read_json(vocab)
    data['entities'][0]['term_frequency']+=1
    write_json(vocab,data)
    with pytest.raises(ValueError,match='hash mismatch'): invoke(ranking_input,tmp_path/'bad')
    run=read_json(ranking_input)
    run['artifacts']=[file_record(vocab) if r['path']==str(vocab) else r for r in run['artifacts']]
    write_json(ranking_input,run)
    with pytest.raises(ValueError,match='Vocabulary/report'): invoke(ranking_input,tmp_path/'bad')
