"""Retrieve reviewed terms and bounded original-text context, once per document/term."""
from collections import defaultdict
from dataclasses import asdict

from Common.document import Document
from Step03_Text_Mining.entity_candidates import exact_mentions


def retrieve_entities(rows, terms, group_field, *, context_chars=100):
    from Common.evidence import SourceEvidence
    if not terms or len(set(terms)) != len(terms) or context_chars < 0:
        raise ValueError('Unique terms and nonnegative context size required')
    counts, hits = defaultdict(int), []
    terms = set(terms)
    lengths = tuple(sorted({len(t.split()) for t in terms}))
    for row in sorted(rows, key=lambda r: r['document_id']):
        obj = row[group_field]
        if not isinstance(obj, str) or not obj.strip():
            raise ValueError('Missing or invalid object identity')
        counts[obj] += 1
        doc = Document(row['document_id'], row['text'], row['source_id'])
        by_term = defaultdict(list)
        for term, start, end in exact_mentions(doc.text, terms, lengths):
            # Same original Python Unicode offsets as Phase 4.
            left, right = max(0, start-context_chars), min(len(doc.text), end+context_chars)
            mention = asdict(SourceEvidence(doc.document_id, doc.source_id, start, end, doc.text[start:end]))
            context = asdict(SourceEvidence(doc.document_id, doc.source_id, left, right, doc.text[left:right]))
            by_term[term].append({'mention':mention, 'context':context})
        for term, evidence in sorted(by_term.items()):
            hits.append({'term':term, 'document_id':doc.document_id, 'object_id':obj, 'evidence':evidence})
    return dict(sorted(counts.items())), hits
