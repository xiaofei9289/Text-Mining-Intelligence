"""Publish time trends and drift with verified input artifacts; no model calls."""
import json
import re
from pathlib import Path

from Common.artifact_io import read_json, write_json
from Common.provenance import verify_provenance
from Common.run_manifest import file_record, write_run_manifest
from Step03_Text_Mining.temporal_analysis import partition_documents, frequency_trends, centroid_drift
from Step03_Text_Mining.entity_retrieval import retrieve_entities
from Step03_Text_Mining.entity_ranking import review_sentiment


def run_temporal_mining(provenance_path, output_dir, code_commit, *, time_field, frequency, terms,
                        start=None, end=None, scope_field=None, scope_value=None, entity_manifest_path=None,
                        ranking_manifest_path=None, embedding_manifest_path=None, min_documents=2,
                        min_valid_reviews=2, max_documents=100_000, max_periods=200, max_features=5000):
    import polars as pl
    from Step01_Data_Processing.data_validator import validate_corpus
    from Step02_Text_Representation.bow_representation import build_bow
    from Step02_Text_Representation.tfidf_representation import build_tfidf, save_tfidf
    if not re.fullmatch(r'[0-9a-f]{40}',code_commit):
        raise ValueError('Full code commit required')
    if any(type(v) is not int or v<1 for v in (min_documents,min_valid_reviews,max_documents,max_periods,max_features)):
        raise ValueError('Positive integer thresholds required')
    path, output = Path(provenance_path).resolve(), Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(output)
    provenance = read_json(path)
    identity = file_record(path)
    inputs, records = {}, [identity]
    def verify_inputs():
        if not provenance['validation']['passed'] or not verify_provenance(provenance) or any(file_record(r['path'])!=r for r in records):
            raise ValueError('Input hash mismatch or invalid provenance')
    def load_run(name, manifest_path, method, required):
        p = Path(manifest_path).resolve()
        r = read_json(p)
        if r['method'] not in method or r['provenance']!=identity or r['corpus_sha256']!=provenance['corpus']['sha256']:
            raise ValueError('Manifest corpus or method mismatch')
        artifacts = {Path(a['path']).name:a for a in r['artifacts']}
        if len(artifacts)!=len(r['artifacts']) or not set(required)<=set(artifacts):
            raise ValueError('Missing or duplicate manifest artifacts')
        inputs[name] = file_record(p)
        records.extend([inputs[name],*r['artifacts']])
        verify_inputs()
        return r, {k:Path(a['path']) for k,a in artifacts.items()}
    verify_inputs()
    corpus = pl.scan_parquet(provenance['corpus']['path'])
    validation = validate_corpus(corpus)
    if validation!=provenance['validation'] or validation['document_count']>max_documents:
        raise ValueError('Invalid corpus or max_documents exceeded')
    schema = corpus.collect_schema()
    if time_field in ('document_id','source_id','text') or time_field not in schema:
        raise ValueError('Explicit time metadata field required')
    if (scope_field is None)!=(scope_value is None) or (scope_field is not None and (scope_field in ('document_id','source_id','text') or schema.get(scope_field)!=pl.String or not isinstance(scope_value,str))):
        raise ValueError('Scope requires a string metadata field and value')
    columns = list(dict.fromkeys(['document_id','source_id','text',time_field]+([scope_field] if scope_field else [])))
    rows = corpus.select(columns).collect(engine='streaming').to_dicts()
    selected = [r for r in rows if scope_field is None or r[scope_field]==scope_value]
    periods = partition_documents(selected,time_field,frequency,start=start,end=end,max_periods=max_periods)
    terms = sorted(terms)
    selected_ids = {s['document_id'] for s in selected}
    labels = None
    if ranking_manifest_path is not None:
        run, artifacts = load_run('ranking',ranking_manifest_path,('entity_ranking',),('ranking_evidence.json','entity_rankings.json','run_manifest.json'))
        report = read_json(artifacts['ranking_evidence.json'])
        if (report['corpus']!=provenance['corpus'] or report['parameters']!=run['parameters'] or
                report['input_entity_run']!=file_record(artifacts['run_manifest.json'])):
            raise ValueError('Ranking report identity mismatch')
        if entity_manifest_path is not None and Path(entity_manifest_path).resolve()!=artifacts['run_manifest.json'].resolve():
            raise ValueError('Ranking entity manifest mismatch')
        entity_manifest_path = artifacts['run_manifest.json']
        p = report['parameters']
        group = p['group_field']
        if schema.get(group)!=pl.String:
            raise ValueError('Invalid ranking group metadata')
        group_rows = corpus.select('document_id','source_id','text',group).collect(engine='streaming').to_dicts()
        counts, hits = retrieve_entities(group_rows,p['terms'],group,context_chars=p['context_chars'])
        saved = report['reviews']
        if len(saved)!=len(hits) or counts!=report['object_document_counts']:
            raise ValueError('Ranking review scope mismatch')
        labels = {}
        for h,r in zip(hits,saved):
            replay = review_sentiment([h],lambda req:r['response'],task_description=p['task_description'])[0]
            if replay['request']!=r['request'] or replay['label']!=r['label'] or (r['label']!='error' and replay['response']!=r['response']) or (r['label']=='error' and r['response'] is not None):
                raise ValueError('Ranking review identity or evidence mismatch')
            if h['term'] in terms and h['document_id'] in selected_ids:
                labels[h['term'],h['document_id']] = r['label']
    if entity_manifest_path is not None:
        from Step03_Text_Mining.entity_review import build_vocabulary
        run, artifacts = load_run('entities',entity_manifest_path,('entity_discovery',),('entity_vocabulary.json','entity_evidence.json'))
        vocab, report = read_json(artifacts['entity_vocabulary.json']),read_json(artifacts['entity_evidence.json'])
        if (vocab['corpus']!=provenance['corpus'] or report['corpus']!=provenance['corpus'] or report['provenance']!=identity or
                vocab['entities']!=build_vocabulary(report['candidate_scope']['candidates'],report['reviews'])):
            raise ValueError('Vocabulary/report identity mismatch')
        entries = {v['term']:v for v in vocab['entities']}
        if len(entries)!=len(vocab['entities']) or not set(terms)<=set(entries):
            raise ValueError('Unknown or duplicate vocabulary term')
        _, hits = retrieve_entities([{**r,'_all':'all'} for r in rows],terms,'_all',context_chars=0)
        for t in terms:
            hs = [h for h in hits if h['term']==t]
            if sorted(h['document_id'] for h in hs)!=entries[t]['document_ids'] or len(hs)!=entries[t]['document_frequency'] or sum(len(h['evidence']) for h in hs)!=entries[t]['term_frequency']:
                raise ValueError('Vocabulary mention statistics mismatch')
    trends = frequency_trends(selected,periods,terms,reviews=labels,min_documents=min_documents,min_valid_reviews=min_valid_reviews)
    # Fit IDF once on the entire input corpus, not independently per period.
    tfidf = build_tfidf(build_bow(corpus,max_features=max_features,max_documents=max_documents))
    lexical = centroid_drift(tfidf.matrix,tfidf.document_ids,periods,min_documents=min_documents)
    semantic, embedding_parameters = None, None
    if embedding_manifest_path is not None:
        import numpy as np
        from Step02_Text_Representation.embedding_representation import load_embeddings
        run, artifacts = load_run('embeddings',embedding_manifest_path,('embedding','embeddings','representation','mapping_inputs'),('embedding_matrix.npy','embedding_metadata.json'))
        if artifacts['embedding_matrix.npy'].parent!=artifacts['embedding_metadata.json'].parent:
            raise ValueError('Embedding artifacts must share directory')
        emb = load_embeddings(artifacts['embedding_matrix.npy'].parent)
        if set(emb.document_ids)!={r['document_id'] for r in rows} or len(emb.document_ids)!=len(rows):
            raise ValueError('Embedding document identity mismatch')
        if not np.allclose(np.linalg.norm(emb.matrix,axis=1),1,rtol=1e-5,atol=1e-5):
            raise ValueError('Expected normalized document embeddings')
        if not re.fullmatch(r'[0-9a-f]{40}',emb.parameters.get('revision','')) or not emb.parameters.get('model_id'):
            raise ValueError('Embedding model identity required')
        semantic = centroid_drift(emb.matrix,emb.document_ids,periods,min_documents=min_documents)
        embedding_parameters = emb.parameters
    parameters = {'time_field':time_field,'frequency':frequency,'terms':terms,'start':next(iter(periods)), 'end':next(reversed(periods)),
                  'scope_field':scope_field,'scope_value':scope_value,'min_documents':min_documents,'min_valid_reviews':min_valid_reviews,
                  'max_documents':max_documents,'max_periods':max_periods,'max_features':max_features,'tfidf':tfidf.parameters,
                  'embedding':embedding_parameters,'sentiment_reused':labels is not None}
    from Common.evidence import SourceEvidence
    from dataclasses import asdict
    by_id = {r['document_id']:r for r in selected}
    samples = {p:[asdict(SourceEvidence(d,by_id[d]['source_id'],0,len(by_id[d]['text']),by_id[d]['text'])) for d in docs[:3]] for p,docs in periods.items()}
    result = {'status':'provisional','corpus':provenance['corpus'],'inputs':inputs,'parameters':parameters,'periods':periods,'period_samples':samples,
              'trends':trends,'lexical_drift':lexical,'semantic_drift':semantic,
              'limitations':['Calendar bins include empty periods; no interpolation or inference across gaps.',
                             'Exact contiguous term matches, not exhaustive emerging-term discovery or sense disambiguation.',
                             'Sentiment labels are reused, not independently verified. Unreviewed, uncertain and error are excluded from valid denominator.',
                             'Drift is cosine distance between document centroids in a common space, not proof of word meaning change.',
                             'Descriptive changes only; no statistical significance or causal conclusions. Bounded in-memory analysis.']}
    json.dumps(result,ensure_ascii=False,allow_nan=False)
    verify_inputs()
    output.mkdir(parents=True,exist_ok=False)
    features = save_tfidf(tfidf,output/'tfidf')
    report_path, manifest_path = output/'temporal_evidence.json',output/'run_manifest.json'
    write_json(report_path,result)
    verify_inputs()
    write_run_manifest(manifest_path,'temporal_mining',parameters,code_commit,path,[report_path,*features,*[r['path'] for r in inputs.values()]])
    return [report_path,manifest_path,*features]
