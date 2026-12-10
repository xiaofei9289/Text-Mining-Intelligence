"""Calendar windows, exact mention trends and shared-space centroid comparisons."""
from collections import Counter, defaultdict
from datetime import date, datetime
import re

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from Step02_Text_Representation.text_preprocessing import build_lexical_analyzer
from Step03_Text_Mining.entity_retrieval import retrieve_entities
from Step03_Text_Mining.entity_ranking import LABELS


def period_start(value, frequency):
    if frequency not in ('month', 'quarter', 'year'):
        raise ValueError('Unsupported frequency')
    if type(value) is int and frequency == 'year':
        value = date(value, 1, 1)
    elif isinstance(value, str) and re.fullmatch(r'\d{4}-\d{2}-\d{2}', value):
        value = date.fromisoformat(value)
    elif isinstance(value, datetime):
        if value.tzinfo is not None:
            raise ValueError('Timezone-aware timestamps require explicit normalization')
        value = value.date()
    if not isinstance(value, date):
        raise ValueError('Expected calendar date or integer year for yearly analysis')
    month = 1 if frequency == 'year' else ((value.month-1)//3*3+1 if frequency == 'quarter' else value.month)
    return date(value.year, month, 1)


def partition_documents(rows, time_field, frequency, *, start=None, end=None, max_periods=200):
    """Return inclusive calendar bins, including empty bins; never silently drop rows."""
    if not rows or type(max_periods) is not int or max_periods < 1:
        raise ValueError('Nonempty corpus and positive max_periods required')
    by_period = defaultdict(list)
    seen = set()
    for row in sorted(rows, key=lambda r: r['document_id']):
        doc = row['document_id']
        if doc in seen:
            raise ValueError('Duplicate document identity')
        seen.add(doc)
        p = period_start(row[time_field], frequency)
        by_period[p].append(doc)
    low = period_start(start, frequency) if start is not None else min(by_period)
    high = period_start(end, frequency) if end is not None else max(by_period)
    if low > min(by_period) or high < max(by_period) or high < low:
        raise ValueError('Requested windows must contain all scoped documents')
    step = {'month':1, 'quarter':3, 'year':12}[frequency]
    result = {}
    for i in range(max_periods):
        month = low.year*12 + low.month-1 + i*step
        p = date(month//12, month%12+1, 1)
        result[p.isoformat()] = by_period[p]
        if p == high:
            return result
    raise ValueError('max_periods exceeded')


def frequency_trends(rows, periods, terms, *, reviews=None, min_documents=2, min_valid_reviews=2):
    """One document contributes once to DF and once per entity to sentiment."""
    analyzer = build_lexical_analyzer()
    if (not terms or len(set(terms)) != len(terms) or any(not t or ' '.join(analyzer(t)) != t for t in terms)
            or min(min_documents, min_valid_reviews) < 1):
        raise ValueError('Unique normalized terms and positive support thresholds required')
    membership = {doc:p for p, docs in periods.items() for doc in docs}
    if len(membership) != len(rows) or set(membership) != {r['document_id'] for r in rows}:
        raise ValueError('Period membership mismatch')
    _, hits = retrieve_entities([{**r, '_period':membership[r['document_id']]} for r in rows], terms, '_period', context_chars=0)
    grouped = defaultdict(list)
    for hit in hits:
        grouped[hit['term'],hit['object_id']].append(hit)
    labels = {} if reviews is None else reviews
    if set(labels)-{(h['term'],h['document_id']) for h in hits} or any(v not in LABELS for v in labels.values()):
        raise ValueError('Invalid sentiment identity or label')
    output = []
    for term in sorted(terms):
        previous = None
        first = None
        for period, docs in periods.items():
            matches = grouped[term,period]
            n, df = len(docs), len(matches)
            rate = df/n if n else None
            supported = n >= min_documents
            baseline = previous if previous is not None and previous['supported'] and supported else None
            delta = rate-baseline['mention_rate'] if baseline is not None else None
            if first is None and supported:
                first = (period, rate)
            counts = Counter(labels.get((term,h['document_id']), 'not_reviewed') for h in matches)
            valid = sum(counts[l] for l in LABELS[:4])
            positive = counts['positive']/valid if valid else None
            sentiment_supported = valid >= min_valid_reviews
            sentiment_delta = (positive-previous['positive_rate'] if previous and sentiment_supported and previous['sentiment_supported'] else None)
            status = 'no_documents' if not n else 'insufficient_support' if not supported else 'observed'
            row = {'term':term,'period':period,'document_count':n,'document_frequency':df,
                   'term_frequency':sum(len(h['evidence']) for h in matches),'mention_rate':rate,'status':status,'supported':supported,
                   'adjacent_delta':delta,'baseline_period':first[0] if first else None,
                   'baseline_delta':rate-first[1] if supported and first else None,
                   'change':'not_comparable' if delta is None else 'emerging' if baseline['mention_rate']==0 and rate>0 else 'increasing' if delta>0 else 'declining' if delta<0 else 'unchanged',
                   'labels':{l:counts[l] for l in (*LABELS,'not_reviewed')},'valid_reviews':valid,
                   'review_coverage':valid/df if df else None,'positive_rate':positive,
                   'sentiment_supported':sentiment_supported,'positive_rate_delta':sentiment_delta,
                   'document_ids':[h['document_id'] for h in matches],
                   'mentions':[e['mention'] for h in matches for e in h['evidence']]}
            output.append(row)
            previous = row
    return output


def centroid_drift(matrix, document_ids, periods, *, min_documents=2):
    """Compare average document vectors in one common space, without bridging gaps."""
    from scipy.sparse import issparse
    ids = {doc:i for i,doc in enumerate(document_ids)}
    members = [doc for docs in periods.values() for doc in docs]
    if (matrix.ndim != 2 or matrix.shape[0] != len(document_ids) or not matrix.shape[1] or len(ids)!=len(document_ids)
            or len(set(members))!=len(members) or not set(members)<=set(ids) or min_documents<1
            or not np.isfinite(matrix.data if issparse(matrix) else matrix).all()):
        raise ValueError('Invalid shared-space representation or document identity')
    previous, baseline = None, None
    result = []
    def distance(a,b):
        return float(1-np.clip(cosine_similarity(a,b)[0,0],-1,1)) if a is not None and b is not None else None
    for period, docs in periods.items():
        center = None
        reason = 'no_documents' if not docs else 'insufficient_support' if len(docs)<min_documents else None
        if reason is None:
            center = np.asarray(matrix[[ids[d] for d in docs]].mean(axis=0)).reshape(1,-1)
            if not np.isfinite(center).all() or np.linalg.norm(center) <= 1e-12:
                center, reason = None, 'zero_or_invalid_centroid'
        if baseline is None and center is not None:
            baseline = (period, center)
        result.append({'period':period,'document_count':len(docs),'reason':reason,
                       'adjacent_distance':distance(previous,center),'baseline_period':baseline[0] if baseline else None,
                       'baseline_distance':distance(baseline[1],center) if baseline else None})
        previous = center
    return result
