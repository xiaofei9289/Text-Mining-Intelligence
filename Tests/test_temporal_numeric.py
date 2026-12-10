"""Independent fixed numeric and calendar contracts, without model inference."""
import numpy as np
import pytest
from scipy.sparse import csr_matrix
from Step03_Text_Mining.temporal_analysis import period_start, partition_documents, frequency_trends, centroid_drift


def rows():
    return [dict(document_id='a',source_id='x',text='food food',date='2025-01-02'),
            dict(document_id='b',source_id='x',text='service',date='2025-01-20'),
            dict(document_id='c',source_id='x',text='food',date='2025-03-01'),
            dict(document_id='d',source_id='x',text='food, service',date='2025-04-01')]


@pytest.mark.parametrize('value,freq,expected', [('2024-02-29','month','2024-02-01'),('2025-12-31','quarter','2025-10-01'),(2024,'year','2024-01-01')])
def test_calendar(value,freq,expected):
    assert period_start(value,freq).isoformat()==expected


@pytest.mark.parametrize('value', [None,'2025-02-30','2025','2025-01-01T00:00:00Z'])
def test_invalid_dates(value):
    with pytest.raises(ValueError): period_start(value,'month')


def test_empty_period_and_limits():
    p=partition_documents(rows(),'date','month',start='2024-12-01',end='2025-05-01')
    assert list(p.values())==[[],['a','b'],[],['c'],['d'],[]]
    with pytest.raises(ValueError,match='max_periods'): partition_documents(rows(),'date','month',max_periods=2)
    with pytest.raises(ValueError,match='contain'): partition_documents(rows(),'date','month',start='2025-02-01')


def test_frequency_and_sentiment():
    data=rows(); periods=partition_documents(data,'date','month')
    report=frequency_trends(data,periods,['food','food service','absent'],reviews={('food','a'):'positive',('food','c'):'uncertain',('food','d'):'negative'},min_documents=1,min_valid_reviews=1)
    food=[r for r in report if r['term']=='food']
    assert [(r['term_frequency'],r['document_frequency'],r['mention_rate']) for r in food]==[(2,1,.5),(0,0,None),(1,1,1),(1,1,1)]
    assert [r['positive_rate'] for r in food]==[1,None,None,0]
    assert [r['adjacent_delta'] for r in food]==[None,None,None,0]
    assert food[2]['baseline_delta']==.5 and food[2]['labels']['uncertain']==1
    assert food[3]['positive_rate_delta'] is None
    assert all(r['term_frequency']==0 for r in report if r['term']=='food service')
    assert all(r['mention_rate']==0 for r in report if r['term']=='absent' and r['document_count'])
    assert frequency_trends(data,periods,['food'],min_documents=2)[-1]['status']=='insufficient_support'


def test_emerging_and_unknown_reviews():
    data=rows(); periods=partition_documents(data,'date','month')
    assert frequency_trends(data,periods,['service'],min_documents=1)[-1]['change']=='emerging'
    with pytest.raises(ValueError,match='sentiment identity'): frequency_trends(data,periods,['food'],reviews={('food','b'):'positive'})


@pytest.mark.parametrize('sparse',[False,True])
def test_drift(sparse):
    data=np.array([[0,1],[1,0],[-1,0]],dtype=float)
    m=csr_matrix(data) if sparse else data
    periods={'p1':['b'],'p2':[],'p3':['a'],'p4':['c']}
    result=centroid_drift(m,['a','b','c'],periods,min_documents=1)
    assert result[0]['baseline_distance']==pytest.approx(0)
    assert result[1]['reason']=='no_documents' and result[2]['adjacent_distance'] is None
    assert result[2]['baseline_distance']==pytest.approx(1)
    assert result[3]['baseline_distance']==pytest.approx(2)
    assert result[3]['adjacent_distance']==pytest.approx(1)


def test_cancelled_centroid_and_identity():
    m=np.array([[1,0],[-1,0]])
    assert centroid_drift(m,['a','b'],{'p':['a','b']})[0]['reason']=='zero_or_invalid_centroid'
    with pytest.raises(ValueError,match='identity'): centroid_drift(m,['a','b'],{'p':['a','unknown']})
