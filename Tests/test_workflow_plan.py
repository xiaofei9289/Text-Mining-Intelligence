"""Dependency checks run without model libraries or Polars."""
import pytest
from Step05_Application.workflow import plan_tasks, run_workflow


def test_all_tasks_topological_order():
    tasks = {'temporal': {'use_embeddings': True, 'use_ranking': True, 'use_entities': True},
             'ranking': {}, 'entities': {}, 'mapping': {}, 'topics': {}}
    assert plan_tasks(tasks, embedding=True, entity_reviewer=True, sentiment_reviewer=True) == ['topics','mapping','entities','ranking','temporal']


def test_independent_temporal():
    assert plan_tasks({'temporal': {}}) == ['temporal']
    assert plan_tasks({'temporal': {'use_ranking': True}}, ranking_input=True) == ['temporal']
    assert plan_tasks({'ranking': {}}, entity_input=True, sentiment_reviewer=True) == ['ranking']


@pytest.mark.parametrize('tasks,kwargs,reason', [
    ({}, {}, 'Select'),
    ({'unknown': {}}, {}, 'Select'),
    ({'topics': {}}, {}, 'Embedding'),
    ({'entities': {}}, {}, 'Entity reviewer'),
    ({'ranking': {}}, {'entity_input': True}, 'Sentiment reviewer'),
    ({'ranking': {}}, {'sentiment_reviewer': True}, 'Entity discovery'),
    ({'temporal': {'use_ranking': True}}, {}, 'Ranking or'),
    ({'temporal': {'use_embeddings': 'yes'}}, {}, 'boolean'),
    ({'temporal': {'embedding_manifest_path':'bad'}}, {}, 'flags'),
])
def test_invalid_plans(tasks, kwargs, reason):
    with pytest.raises(ValueError, match=reason):
        plan_tasks(tasks, **kwargs)


def test_invalid_commit_no_output(tmp_path):
    output = tmp_path/'run'
    with pytest.raises(ValueError, match='Full code commit'):
        run_workflow('missing', output, 'bad', {'temporal':{}})
    assert not output.exists()
