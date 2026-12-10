"""N-gram candidate selection and exact, original-text mention spans."""
import re
from collections import defaultdict

from Step02_Text_Representation.text_preprocessing import TOKEN_PATTERN, build_lexical_analyzer


def exact_mentions(text: str, terms: set[str], n_values: tuple[int, ...]) -> list[tuple[str, int, int]]:
    """Match whole lexical tokens separated only by whitespace, not punctuation."""
    tokens = list(re.finditer(TOKEN_PATTERN, text))
    analyzer = build_lexical_analyzer()
    matches = []
    for i in range(len(tokens)):
        for n in n_values:
            window = tokens[i:i + n]
            if len(window) != n:
                continue
            if any(not text[a.end():b.start()].isspace() for a, b in zip(window, window[1:])):
                continue
            start, end = window[0].start(), window[-1].end()
            normalized = analyzer(text[start:end])
            term = " ".join(normalized)
            if len(normalized) == n and term in terms:
                matches.append((term, start, end))
    return matches


def extract_candidates(corpus, *, n_values=(1, 2, 3), min_df=1, max_candidates=200,
                       sample_size=3, max_documents=100_000, stop_words=()):
    """Rank native lexical N-grams; retain only verified contiguous surface mentions."""
    import polars as pl
    from dataclasses import asdict
    from Common.document import Document
    from Common.evidence_manager import create_source_evidence
    from Step01_Data_Processing.data_validator import validate_corpus
    from Step03_Text_Mining.ngram_analysis import analyze_ngrams

    n_values = tuple(sorted(set(n_values)))
    if not n_values or min(n_values) < 1 or min(min_df, max_candidates, sample_size, max_documents) < 1:
        raise ValueError("Positive candidate limits and n-gram sizes required")
    validation = validate_corpus(corpus)
    if not validation['passed'] or validation['document_count'] > max_documents:
        raise ValueError("Invalid corpus or max_documents exceeded")
    blocked = set(stop_words)
    ranked = []
    for n in n_values:
        stats = analyze_ngrams(corpus, n).filter(pl.col('document_frequency') >= min_df).collect(engine='streaming')
        ranked.extend(row for row in stats.to_dicts()
                      if row['ngram'].split()[0] not in blocked and row['ngram'].split()[-1] not in blocked)
    ranked.sort(key=lambda r: (-r['document_frequency'], -r['term_frequency'], r['ngram']))
    selected = ranked[:max_candidates]
    terms = {row['ngram'] for row in selected}
    mentions = defaultdict(list)
    docs = corpus.select('document_id', 'source_id', 'text').sort('document_id').collect(engine='streaming')
    for row in docs.iter_rows(named=True):
        doc = Document(**row)
        for term, start, end in exact_mentions(doc.text, terms, n_values):
            mentions[term].append(asdict(create_source_evidence(doc, start, end)))
    candidates = []
    for row in selected:
        term = row['ngram']
        occurrences = mentions[term]
        ids = sorted({m['document_id'] for m in occurrences})
        if len(ids) < min_df:
            continue
        # At most one sample per document, with the complete original document as context.
        sampled = []
        seen = set()
        for m in occurrences:
            if m['document_id'] not in seen:
                sampled.append(m)
                seen.add(m['document_id'])
            if len(sampled) == sample_size:
                break
        candidates.append({'candidate_id': term, 'term': term, 'lexical_statistics': row,
                           'term_frequency': len(occurrences), 'document_frequency': len(ids),
                           'document_coverage': len(ids) / validation['document_count'],
                           'document_ids': ids, 'mentions': occurrences, 'samples': sampled})
    return {'document_count': validation['document_count'], 'eligible_lexical_count': len(ranked),
            'selected_lexical_count': len(selected), 'candidates': candidates}
