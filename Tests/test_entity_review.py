import pytest

from Step03_Text_Mining.entity_candidates import exact_mentions
from Step03_Text_Mining.entity_review import review_candidates, build_vocabulary, evaluate_entities


def test_exact_original_spans():
    text = 'Food service; FOOD\tSERVICE. Food, service. seafood service. food-service. café.'
    hits = exact_mentions(text, {'food service', 'food-service', 'café', 'food'}, (1, 2))
    assert [text[a:b] for t, a, b in hits if t == 'food service'] == ['Food service', 'FOOD\tSERVICE']
    assert [text[a:b] for t, a, b in hits if t == 'food'] == ['Food', 'FOOD', 'Food']
    assert [text[a:b] for t, a, b in hits if t == 'food-service'] == ['food-service']
    assert [text[a:b] for t, a, b in hits if t == 'café'] == ['café']


def candidate(term='food'):
    return {'candidate_id': term, 'term': term, 'term_frequency': 1, 'document_frequency': 1,
            'document_ids': ['d1'], 'samples': [{'document_id': 'd1', 'source_id': 's', 'start': 0, 'end': 4, 'quote': 'Food'}]}


def answer(request, **changes):
    return dict({'candidate_id': request['candidate_id'], 'decision': 'accepted', 'entity_type': 'item',
                 'evidence_indices': [0], 'reason': 'fixture'}, **changes)


def review(callback):
    return review_candidates([candidate()], {'d1': 'Food is fresh.'}, callback,
                             entity_types=['item'], task_description='Find items')


def test_review_and_gold():
    result = review(answer)
    assert result[0]['decision'] == 'accepted'
    assert build_vocabulary([candidate()], result)[0]['review_evidence'][0]['quote'] == 'Food'
    evaluation = evaluate_entities([candidate()], result, {'food', 'other'})
    assert evaluation['gold_comparison']['precision'] == 1
    assert evaluation['gold_comparison']['recall'] == .5
    assert evaluate_entities([candidate()], result)['gold_comparison'] is None


@pytest.mark.parametrize('changes', [{'candidate_id':'other'}, {'entity_type':'invented'}, {'evidence_indices':[]},
                                     {'evidence_indices':[1]}, {'evidence_indices':[True]}, {'reason':''},
                                     {'new_entity':'invented'}, {'decision':'error'}])
def test_invalid_response_is_error(changes):
    result = review(lambda req: answer(req, **changes))
    assert result[0]['decision'] == 'error'
    assert build_vocabulary([candidate()], result) == []


@pytest.mark.parametrize('decision', ['rejected', 'uncertain'])
def test_nonaccepted(decision):
    result = review(lambda req: answer(req, decision=decision, entity_type=None, evidence_indices=[]))
    assert result[0]['decision'] == decision
    assert not build_vocabulary([candidate()], result)


def test_reviewer_failure_and_mutation():
    def broken(req):
        req['candidate_id'] = 'other'
        raise RuntimeError('secret')
    result = review(broken)
    assert result[0]['request']['candidate_id'] == 'food'
    assert result[0]['error_type'] == 'RuntimeError' and 'secret' not in str(result)
