"""Publish traceable retrieval and ranking using a Phase 4 vocabulary manifest."""
import json
import re
from pathlib import Path

from Common.artifact_io import read_json, write_json
from Common.provenance import verify_provenance
from Common.run_manifest import file_record, write_run_manifest
from Step01_Data_Processing.data_validator import validate_corpus
from Step03_Text_Mining.entity_retrieval import retrieve_entities
from Step03_Text_Mining.entity_ranking import review_sentiment, rank_objects, evaluate_ranking


def run_entity_ranking(entity_manifest_path, output_dir, code_commit, reviewer, *, reviewer_identity,
                       group_field, terms, task_description, context_chars=100, max_documents=100_000,
                       max_review_requests=10_000, min_valid_documents=2, min_review_coverage=0.5,
                       reference_ranks=None):
    import polars as pl
    if not re.fullmatch(r'[0-9a-f]{40}', code_commit):
        raise ValueError('Full code commit required')
    if not all(isinstance(reviewer_identity.get(k), str) and reviewer_identity[k].strip() for k in ('provider','model','revision')):
        raise ValueError('Reviewer provider, model and revision required')
    reviewer_identity = {k:reviewer_identity[k] for k in ('provider','model','revision')}
    if not terms or len(set(terms)) != len(terms) or min(max_documents,max_review_requests) < 1:
        raise ValueError('Explicit unique terms and positive limits required')
    # Validate ranking settings before invoking external review.
    rank_objects(terms, {}, [], min_valid_documents=min_valid_documents, min_review_coverage=min_review_coverage)
    path, output = Path(entity_manifest_path).resolve(), Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(output)
    identity = file_record(path)
    run = read_json(path)
    if run['method'] != 'entity_discovery':
        raise ValueError('Expected entity discovery manifest')
    records = [run['provenance'], *run['artifacts']]
    artifacts = {Path(r['path']).name:r for r in run['artifacts']}
    if len(artifacts) != len(run['artifacts']) or not {'entity_vocabulary.json','entity_evidence.json'} <= set(artifacts):
        raise ValueError('Missing or duplicate entity artifacts')
    provenance_path = Path(run['provenance']['path'])
    provenance = read_json(provenance_path)
    def verify_inputs():
        if file_record(path) != identity or any(file_record(r['path']) != r for r in records) or not verify_provenance(provenance):
            raise ValueError('Input hash mismatch')
    verify_inputs()
    if run['corpus_sha256'] != provenance['corpus']['sha256'] or not provenance['validation']['passed']:
        raise ValueError('Invalid corpus identity')
    vocab = read_json(Path(artifacts['entity_vocabulary.json']['path']))
    entity_report = read_json(Path(artifacts['entity_evidence.json']['path']))
    from Step03_Text_Mining.entity_review import build_vocabulary
    if (vocab['corpus'] != provenance['corpus'] or entity_report['corpus'] != provenance['corpus'] or
        entity_report['provenance'] != run['provenance'] or
        vocab['entities'] != build_vocabulary(entity_report['candidate_scope']['candidates'],entity_report['reviews'])):
        raise ValueError('Vocabulary/report identity mismatch')
    entries = {v['term']:v for v in vocab['entities']}
    if len(entries) != len(vocab['entities']) or not set(terms) <= set(entries):
        raise ValueError('Unknown or duplicate vocabulary term')
    corpus = pl.scan_parquet(provenance['corpus']['path'])
    validation = validate_corpus(corpus)
    if validation != provenance['validation'] or validation['document_count'] > max_documents:
        raise ValueError('Invalid corpus or max_documents exceeded')
    if group_field in ('document_id','source_id','text') or corpus.collect_schema().get(group_field) != pl.String:
        raise ValueError('Object grouping requires a string metadata field')
    rows = corpus.select('document_id','source_id','text',group_field).collect(engine='streaming').to_dicts()
    terms = sorted(terms)
    object_counts, hits = retrieve_entities(rows, terms, group_field, context_chars=context_chars)
    if len(hits) > max_review_requests:
        raise ValueError('max_review_requests exceeded')
    for term in terms:
        matches = [h for h in hits if h['term']==term]
        ids = sorted(h['document_id'] for h in matches)
        if ids != entries[term]['document_ids'] or len(ids) != entries[term]['document_frequency'] or sum(len(h['evidence']) for h in matches) != entries[term]['term_frequency']:
            raise ValueError('Vocabulary mention statistics mismatch')
    verify_inputs()
    reviews = review_sentiment(hits, reviewer, task_description=task_description)
    ranking = rank_objects(terms, object_counts, reviews, min_valid_documents=min_valid_documents, min_review_coverage=min_review_coverage)
    evaluation = evaluate_ranking(ranking, reference_ranks)
    parameters = {'terms':terms,'group_field':group_field,'task_description':task_description,'reviewer_identity':reviewer_identity,
                  'context_chars':context_chars,'max_documents':max_documents,'max_review_requests':max_review_requests,
                  'min_valid_documents':min_valid_documents,'min_review_coverage':min_review_coverage,'reference_ranks':reference_ranks,
                  'score':'positive / (positive + negative + neutral + mixed), one label per term/document'}
    report = {'status':'provisional','corpus':provenance['corpus'],'input_entity_run':identity,'parameters':parameters,
              'object_document_counts':object_counts,'reviews':reviews,'rankings':ranking,'evaluation':evaluation,
              'limitations':['Exact reviewed terms only; aliases and ambiguous senses are not resolved.',
                             'Context windows may omit relevant meaning; reviewer labels are not verified semantic truth.',
                             'Mixed and neutral labels remain in the valid denominator; uncertain/error are excluded and reported.',
                             'Descriptive positive rate with minimum support/coverage, not a population estimate or sales/quality rank.',
                             'Absolute paths and full evidence are retained; no large-scale performance or live API validation implied.']}
    json.dumps(report,ensure_ascii=False,allow_nan=False)
    verify_inputs()
    output.mkdir(parents=True,exist_ok=False)
    report_path, ranking_path, manifest_path = (output/n for n in ('ranking_evidence.json','entity_rankings.json','run_manifest.json'))
    write_json(report_path,report)
    write_json(ranking_path,{'status':'provisional','rankings':ranking,'parameters':parameters,'evaluation':evaluation})
    verify_inputs()
    write_run_manifest(manifest_path,'entity_ranking',parameters,code_commit,provenance_path,[report_path,ranking_path,path])
    return [report_path,ranking_path,manifest_path]
