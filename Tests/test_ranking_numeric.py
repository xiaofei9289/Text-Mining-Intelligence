import pytest
from Step03_Text_Mining.entity_retrieval import retrieve_entities
from Step03_Text_Mining.entity_ranking import review_sentiment, rank_objects, evaluate_ranking


def rows():
    return [{'document_id':str(i),'source_id':'s','text':text,'group':group} for i,(text,group) in enumerate([
        ('Food food was good. Service poor.','a'), ('Food was cold.','a'), ('Food was great.','b'),
        ('Food was fine.','b'), ('Food, service only.','c'), ('No mention.','d'), ('Food good.','e')])]


def answer(req, **changes):
    return dict({'term':req['term'],'document_id':req['document_id'],'label':'positive',
                 'evidence_indices':[0],'reason':'fixture'}, **changes)


def test_retrieval_counts_and_original_spans():
    counts, hits = retrieve_entities(rows(), ['food','food service'], 'group', context_chars=2)
    assert counts == {'a':2,'b':2,'c':1,'d':1,'e':1}
    assert len(hits) == 6 and all(h['term']=='food' for h in hits)
    assert len(hits[0]['evidence']) == 2
    for hit in hits:
        text = rows()[int(hit['document_id'])]['text']
        for pair in hit['evidence']:
            for e in pair.values():
                assert text[e['start']:e['end']] == e['quote']


@pytest.mark.parametrize('changes',[{'term':'other'},{'document_id':'wrong'},{'label':'invented'},
    {'evidence_indices':[]},{'evidence_indices':[True]},{'evidence_indices':[10]},{'reason':''},{'extra':'x'}])
def test_reviewer_rejects_invalid_response(changes):
    _, hits = retrieve_entities(rows()[:1], ['food'], 'group')
    reviewed = review_sentiment(hits, lambda r:answer(r,**changes),task_description='fixture')
    assert reviewed[0]['label']=='error' and reviewed[0]['response'] is None


def test_reviewer_mutation_and_failure():
    _, hits = retrieve_entities(rows()[:1], ['food'], 'group')
    def fail(r):
        r['evidence'].clear()
        raise RuntimeError('secret')
    record = review_sentiment(hits,fail,task_description='fixture')[0]
    assert record['label']=='error' and len(record['request']['evidence'])==2 and 'secret' not in str(record)


def test_rank_counts_ties_and_exclusions():
    counts, hits = retrieve_entities(rows(), ['food'], 'group')
    labels = {'0':'positive','1':'negative','2':'positive','3':'mixed','4':'uncertain','6':'positive'}
    records = review_sentiment(hits,lambda r:answer(r,label=labels[r['document_id']]),task_description='fixture')
    ranking = rank_objects(['food'], counts, records)
    objects = {r['object_id']:r for r in ranking[0]['objects']}
    assert objects['a']['mention_count']==3 and objects['a']['valid_documents']==2
    assert objects['a']['positive_rate']==objects['b']['positive_rate']==0.5
    assert objects['a']['rank']==objects['b']['rank']==1
    assert objects['c']['status']=='no_valid_reviews' and objects['c']['positive_rate'] is None
    assert objects['d']['status']=='no_mentions' and objects['d']['review_coverage'] is None
    assert objects['e']['status']=='insufficient_support' and objects['e']['rank'] is None
    assert evaluate_ranking(ranking,{'food':{'a':1,'b':2}})[0]['reason']=='insufficient_or_constant_ranks'
    with pytest.raises(ValueError, match='Duplicate'):
        rank_objects(['food'], counts, records+records[:1])


def test_coverage_and_reference():
    counts,hits = retrieve_entities(rows(),['food'],'group')
    labels={'0':'positive','1':'uncertain','2':'negative','3':'neutral','4':'error','6':'positive'}
    def reviewer(r):
        label=labels[r['document_id']]
        if label=='error': raise RuntimeError()
        return answer(r,label=label)
    records=review_sentiment(hits,reviewer,task_description='fixture')
    ranked=rank_objects(['food'],counts,records,min_valid_documents=1,min_review_coverage=.75)
    assert ranked[0]['objects'][0]['status']=='insufficient_coverage'
    assert ranked[0]['ranked_object_ids']==['e','b']
    assert evaluate_ranking(ranked,{'food':{'e':1,'b':2}})[0]['spearman']==pytest.approx(1)
    assert evaluate_ranking(ranked,{'food':{'e':2,'b':1}})[0]['spearman']==pytest.approx(-1)
    assert evaluate_ranking(ranked)[0]['reason']=='reference_not_provided'
    with pytest.raises(ValueError,match='exactly'):
        evaluate_ranking(ranked,{'food':{'e':1}})
