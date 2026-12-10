"""Small application entry point; algorithms and artifact contracts stay in their phases."""
from pathlib import Path
import re

TASKS = ('topics', 'mapping', 'entities', 'ranking', 'temporal')
METHODS = dict(zip(TASKS, ('topic_evidence_integration', 'semantic_mapping', 'entity_discovery',
                          'entity_ranking', 'temporal_mining')))


def plan_tasks(tasks, *, embedding=False, entity_reviewer=False, sentiment_reviewer=False,
               entity_input=False, ranking_input=False):
    """Check dependencies before output creation or model invocation; no implicit tasks."""
    if not isinstance(tasks, dict) or not tasks or set(tasks)-set(TASKS) or any(not isinstance(v, dict) for v in tasks.values()):
        raise ValueError('Select nonempty task configurations from TASKS')
    temporal = tasks.get('temporal', {})
    flags = ('use_embeddings', 'use_entities', 'use_ranking')
    if any(type(temporal.get(k, False)) is not bool for k in flags):
        raise ValueError('Temporal dependency flags must be boolean')
    if entity_input and not ('ranking' in tasks or temporal.get('use_entities')):
        raise ValueError('Unused entity manifest')
    if ranking_input and not temporal.get('use_ranking'):
        raise ValueError('Unused ranking manifest')
    if ('entities' in tasks and entity_input) or ('ranking' in tasks and ranking_input):
        raise ValueError('Cannot supply both new and existing stage results')
    if (('topics' in tasks or 'mapping' in tasks or temporal.get('use_embeddings')) and not embedding):
        raise ValueError('Embedding options required for selected tasks')
    if 'entities' in tasks and not entity_reviewer:
        raise ValueError('Entity reviewer required')
    if 'ranking' in tasks and not sentiment_reviewer:
        raise ValueError('Sentiment reviewer required')
    if ('ranking' in tasks or temporal.get('use_entities')) and not ('entities' in tasks or entity_input):
        raise ValueError('Entity discovery or existing entity manifest required')
    if temporal.get('use_ranking') and not ('ranking' in tasks or ranking_input):
        raise ValueError('Ranking or existing ranking manifest required')
    if set(temporal) & {'entity_manifest_path','ranking_manifest_path','embedding_manifest_path'}:
        raise ValueError('Set temporal dependency flags instead of overriding manifest paths')
    return [t for t in TASKS if t in tasks]


def verify_manifest_tree(path, *, provenance_record, corpus_sha256, seen=None, active=None):
    """Verify standard registered manifests recursively, not the scientific validity of their contents."""
    from Common.artifact_io import read_json
    from Common.run_manifest import file_record
    from Common.provenance import verify_provenance
    path = Path(path).resolve()
    seen = {} if seen is None else seen
    active = set() if active is None else active
    if path in active:
        raise ValueError('Manifest cycle')
    record = file_record(path)
    if path in seen:
        if seen[path] != record:
            raise ValueError('Manifest changed during verification')
        return read_json(path)
    run = read_json(path)
    if run['provenance'] != provenance_record or run['corpus_sha256'] != corpus_sha256:
        raise ValueError('Manifest corpus identity mismatch')
    provenance_path = Path(provenance_record['path'])
    provenance = read_json(provenance_path)
    if (file_record(provenance_path) != provenance_record or not provenance['validation']['passed']
            or provenance['corpus']['sha256'] != corpus_sha256 or not verify_provenance(provenance)):
        raise ValueError('Provenance hash mismatch')
    active.add(path)
    for item in run['artifacts']:
        artifact = Path(item['path'])
        if file_record(artifact) != item:
            raise ValueError(f'Artifact hash mismatch: {artifact}')
        # These are the manifest filenames registered by existing production stages.
        if artifact.name in ('run_manifest.json', 'mapping_inputs.json', 'workflow_manifest.json') or artifact.name.endswith('_run.json'):
            verify_manifest_tree(artifact, provenance_record=provenance_record, corpus_sha256=corpus_sha256,
                                 seen=seen, active=active)
    active.remove(path)
    seen[path] = record
    return run


def verify_workflow(path):
    """Reopen the published workflow; require every indexed stage and dependency to verify."""
    from Common.artifact_io import read_json
    from Common.run_manifest import file_record
    path = Path(path).resolve()
    root = read_json(path)
    if root['method'] != 'text_mining_workflow':
        raise ValueError('Expected workflow manifest')
    registered = root['artifacts']
    reports = [Path(r['path']) for r in registered if Path(r['path']).name == 'workflow_report.json']
    if len(reports) != 1:
        raise ValueError('Exactly one workflow report required')
    seen = {}
    verify_manifest_tree(path, provenance_record=root['provenance'], corpus_sha256=root['corpus_sha256'], seen=seen)
    report = read_json(reports[0])
    if (report['status'] != 'completed' or report['code_commit'] != root['code_commit'] or
            report['provenance'] != root['provenance'] or report['tasks'] != root['parameters']['tasks'] or
            set(report['stages']) != set(report['tasks'])):
        raise ValueError('Workflow report identity mismatch')
    for record in [*report['inputs'].values(), *report['intermediate'].values()]:
        if record not in registered:
            raise ValueError('Unregistered dependency')
        verify_manifest_tree(record['path'], provenance_record=root['provenance'], corpus_sha256=root['corpus_sha256'], seen=seen)
    for task, record in report['stages'].items():
        if record not in registered:
            raise ValueError('Unregistered stage')
        run = verify_manifest_tree(record['path'], provenance_record=root['provenance'], corpus_sha256=root['corpus_sha256'], seen=seen)
        if run['method'] != METHODS[task] or run['code_commit'] != root['code_commit'] or file_record(record['path']) != record:
            raise ValueError('Stage method or commit mismatch')
    return report


def run_workflow(provenance_path, output_dir, code_commit, tasks, *, bow_options=None, embedding_options=None,
                 entity_reviewer=None, sentiment_reviewer=None, entity_manifest_path=None, ranking_manifest_path=None):
    """Run selected tasks on one validated corpus; publish a root manifest only after success."""
    if not re.fullmatch(r'[0-9a-f]{40}', code_commit):
        raise ValueError('Full code commit required')
    if embedding_options is not None and (not isinstance(embedding_options, dict) or not embedding_options.get('model_id') or
                                          not re.fullmatch(r'[0-9a-f]{40}', embedding_options.get('revision', ''))):
        raise ValueError('Explicit embedding model ID and full revision required')
    order = plan_tasks(tasks, embedding=embedding_options is not None, entity_reviewer=callable(entity_reviewer),
                       sentiment_reviewer=callable(sentiment_reviewer), entity_input=entity_manifest_path is not None,
                       ranking_input=ranking_manifest_path is not None)
    from Common.artifact_io import read_json, write_json
    from Common.run_manifest import file_record, write_run_manifest
    from Common.provenance import verify_provenance
    from Step01_Data_Processing.data_validator import validate_corpus
    import polars as pl
    path, output = Path(provenance_path).resolve(), Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(output)
    provenance = read_json(path)
    identity = file_record(path)
    corpus_hash = provenance['corpus']['sha256']
    if not provenance['validation']['passed'] or not verify_provenance(provenance):
        raise ValueError('Invalid corpus provenance')
    corpus = pl.scan_parquet(provenance['corpus']['path'])
    if validate_corpus(corpus) != provenance['validation']:
        raise ValueError('Corpus validation mismatch')
    inputs, stages, intermediate = {}, {}, {}
    for name, value, method in [('entities', entity_manifest_path, METHODS['entities']), ('ranking', ranking_manifest_path, METHODS['ranking'])]:
        if value is not None:
            run = verify_manifest_tree(value, provenance_record=identity, corpus_sha256=corpus_hash)
            if run['method'] != method:
                raise ValueError('Existing stage method mismatch')
            inputs[name] = file_record(value)
    output.mkdir(parents=True, exist_ok=False)
    def register(name, method, parameters, files):
        dest = output/f'{name}_run.json'
        write_run_manifest(dest, method, parameters, code_commit, path, files)
        intermediate[name] = file_record(dest)
        return dest
    bow = embeddings = None
    bow_paths = embedding_paths = []
    embedding_run = None
    if 'topics' in order or 'mapping' in order:
        from Step02_Text_Representation.bow_representation import build_bow, save_bow
        bow = build_bow(corpus, **(bow_options or {}))
        bow_paths = save_bow(bow, output/'bow')
        register('bow', 'bow', bow.parameters, bow_paths)
    if 'topics' in order or 'mapping' in order or tasks.get('temporal', {}).get('use_embeddings'):
        from Step02_Text_Representation.embedding_representation import build_embeddings, save_embeddings
        embeddings = build_embeddings(corpus, **embedding_options)
        embedding_paths = save_embeddings(embeddings, output/'embeddings')
        embedding_run = register('embedding', 'embedding', embeddings.parameters, embedding_paths)
    if 'topics' in order:
        from Step03_Text_Mining.ngram_analysis import analyze_ngrams
        from Step03_Text_Mining.lda_topic_modeling import fit_lda, save_lda
        from Step03_Text_Mining.bertopic_modeling import fit_bertopic, save_bertopic
        from Step04_Evaluation.topic_evaluation import evaluate_topics, save_evaluation
        from Step04_Evaluation.topic_evidence import build_topic_evidence, save_topic_evidence
        cfg = dict(tasks['topics'])
        terms = cfg.pop('ngrams')
        lda_options, bt_options = cfg.pop('lda'), dict(cfg.pop('bertopic', {}))
        top_words = cfg.get('top_words', 10)
        bt_options['top_words'] = top_words
        ngram_paths = []
        for n in sorted({len(t.split()) for t in terms}):
            target = output/f'ngram_{n}.parquet'
            analyze_ngrams(corpus, n).sink_parquet(target)
            ngram_paths.append(target)
        register('ngram', 'ngram', {'n': sorted({len(t.split()) for t in terms})}, ngram_paths)
        lda, bt = fit_lda(bow, **lda_options), fit_bertopic(corpus, embeddings, **bt_options)
        runs = []
        for method, result, files, vectors in (
            ('lda', lda, bow_paths+save_lda(lda, output/'lda'), None),
            ('bertopic', bt, embedding_paths+save_bertopic(bt, output/'bertopic'), embeddings)):
            evaluation = evaluate_topics(result, corpus, embeddings=vectors, top_words=top_words,
                                         max_documents=cfg.get('max_documents',100_000))
            files += save_evaluation(evaluation, output/f'{method}_evaluation')
            runs.append(register(method, method, {**result.parameters, 'evaluation_reference':provenance['corpus']}, files))
        report = build_topic_evidence(*runs, terms, **cfg)
        save_topic_evidence(report, output/'topics', code_commit)
        stages['topics'] = file_record(output/'topics/run_manifest.json')
    if 'mapping' in order:
        from Step04_Evaluation.mapping_evidence import run_mapping
        mapping_input = output/'mapping_inputs.json'
        write_run_manifest(mapping_input, 'mapping_inputs', {}, code_commit, path, bow_paths+embedding_paths)
        intermediate['mapping_inputs'] = file_record(mapping_input)
        run_mapping(mapping_input, output/'mapping', code_commit, **tasks['mapping'])
        stages['mapping'] = file_record(output/'mapping/run_manifest.json')
    if 'entities' in order:
        from Step04_Evaluation.entity_evidence import run_entity_discovery
        run_entity_discovery(path, output/'entities', code_commit, entity_reviewer, **tasks['entities'])
        stages['entities'] = file_record(output/'entities/run_manifest.json')
    entity_run = (stages.get('entities') or inputs.get('entities') or {}).get('path')
    if 'ranking' in order:
        from Step04_Evaluation.ranking_evidence import run_entity_ranking
        run_entity_ranking(entity_run, output/'ranking', code_commit, sentiment_reviewer, **tasks['ranking'])
        stages['ranking'] = file_record(output/'ranking/run_manifest.json')
    ranking_run = (stages.get('ranking') or inputs.get('ranking') or {}).get('path')
    if 'temporal' in order:
        from Step04_Evaluation.temporal_evidence import run_temporal_mining
        cfg = dict(tasks['temporal'])
        er = entity_run if cfg.pop('use_entities', False) else None
        rr = ranking_run if cfg.pop('use_ranking', False) else None
        em = embedding_run if cfg.pop('use_embeddings', False) else None
        run_temporal_mining(path, output/'temporal', code_commit, entity_manifest_path=er,
                            ranking_manifest_path=rr, embedding_manifest_path=em, **cfg)
        stages['temporal'] = file_record(output/'temporal/run_manifest.json')
    records = [*intermediate.values(), *inputs.values(), *stages.values()]
    seen = {}
    for r in records:
        if file_record(r['path']) != r:
            raise ValueError('Stage manifest changed')
        verify_manifest_tree(r['path'], provenance_record=identity, corpus_sha256=corpus_hash, seen=seen)
    report = {'status':'completed', 'evidence_status':'provisional', 'code_commit':code_commit,
              'provenance':identity, 'tasks':order, 'inputs':inputs, 'intermediate':intermediate, 'stages':stages,
              'limitations':['Completion means selected workflows executed, not scientific validation.',
                             'Model and reviewer quality, privacy, and costs are caller responsibilities.']}
    report_path, manifest_path = output/'workflow_report.json', output/'workflow_manifest.json'
    pending = output/'workflow_manifest.pending.json'
    # The final manifest is the completion marker: publish only after verification.
    try:
        write_json(report_path, report)
        write_run_manifest(pending, 'text_mining_workflow', {'tasks':order}, code_commit, path,
                           [report_path, *dict.fromkeys(r['path'] for r in records)])
        verify_workflow(pending)
        pending.replace(manifest_path)
    except BaseException:
        pending.unlink(missing_ok=True)
        report_path.unlink(missing_ok=True)
        raise
    return manifest_path
