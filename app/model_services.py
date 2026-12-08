"""Catálogo, evaluación cruzada y servicios de inferencia de Proyecto QA."""
from __future__ import annotations

import csv
import hashlib
import json
import re
import threading
import time
import uuid
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from almacenamiento import app_path, evaluation_folder, model_folder, request_folder
from model_provenance import question_fingerprint, score_scale, sha256_file, write_json
from model_training import (NUMERIC_FEATURES, TEXT_FEATURES, _feature_table, _records,
                            _target_value, model_metrics)


LOCK = threading.RLock()
SAFE_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,199}\Z')
VECTOR_ROLES = {'question': 'question_embedding_id', 'answer': 'answer_embedding_id',
                'context_centroid': 'context_centroid_embedding_id',
                'paragraph_nearest_question': 'paragraph_nearest_question',
                'paragraph_nearest_answer': 'paragraph_nearest_answer'}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def model_root(results):
    return app_path(results, 'modelos')


def model_info(results, model_id):
    if not SAFE_ID.fullmatch(model_id):
        raise ValueError('Identificador de modelo inválido.')
    root = model_folder(results, model_id)
    path = root / f'{model_id}.json'
    if not path.is_file() or not path.with_suffix('.joblib').is_file():
        raise ValueError('Modelo guardado no encontrado.')
    metadata = read_json(path)
    if metadata.get('model_id') != model_id:
        raise ValueError('El manifiesto no coincide con el identificador del modelo.')
    status_file = root / f'{model_id}.status.json'
    status = read_json(status_file) if status_file.is_file() else {'state': 'trained', 'history': []}
    return metadata, status


def sample_sha256(rows):
    values = sorted((str(answer_id), float(actual)) for answer_id, actual in rows)
    return hashlib.sha256(json.dumps(values, separators=(',', ':')).encode('utf-8')).hexdigest()


def evaluation_report(path, metadata):
    report = read_json(path)
    if metadata['task'] != 'regression' or report.get('evaluation_sample_sha256'):
        return report
    # Registros creados antes de guardar la huella de la muestra.
    predictions = path.with_suffix('.csv')
    if predictions.is_file() and sha256_file(predictions) == report.get('predictions_sha256'):
        with predictions.open(encoding='utf-8-sig', newline='') as stream:
            report['evaluation_sample_sha256'] = sample_sha256(
                (row['answer_id'], row['actual']) for row in csv.DictReader(stream))
    return report


def list_models(results, published_only=False):
    records = []
    root = model_root(results)
    packages = {path.stem: path for path in root.glob('*.joblib')}
    packages.update((path.stem, path) for path in root.glob('*/*.joblib') if path.parent.name == path.stem)
    for path in sorted(packages.values()):
        if not path.with_suffix('.json').is_file():
            continue
        metadata, status = model_info(results, path.stem)
        if published_only:
            if status['state'] == 'published':
                records.append({key: metadata.get(key) for key in ('model_id', 'model_version', 'model',
                                'task', 'target', 'score_scale')} | {'required_fields': required_fields(metadata)})
            continue
        evaluated = [evaluation_report(item, metadata) for item in evaluation_folder(results, path.stem).glob('*.json')]
        records.append({**metadata, 'state': status['state'], 'history': status['history'],
                        'evaluations': sorted(evaluated, key=lambda item: item['created_at_unix'], reverse=True),
                        'required_fields': required_fields(metadata),
                        'legacy': not bool(metadata.get('view_sha256'))})
    return sorted(records, key=lambda entry: entry.get('created_at_unix', 0), reverse=True) if not published_only else records


def verified_model(results, metadata):
    model_id = metadata['model_id']
    root = model_folder(results, model_id)
    if not metadata.get('artifact_sha256') or not metadata.get('partitions_sha256'):
        raise ValueError('Este modelo histórico no tiene una partición verificable. Reentrena para evaluarlo o publicarlo.')
    path = root / f'{model_id}.joblib'
    partitions = root / f'{model_id}_particiones.json'
    if sha256_file(path) != metadata['artifact_sha256'] or sha256_file(partitions) != metadata['partitions_sha256']:
        raise ValueError('La huella del modelo o de sus particiones no coincide con el manifiesto.')
    return path, read_json(partitions)


def vector_reference(refs, role):
    value = refs.get(VECTOR_ROLES[role])
    return value.get('embedding_id') if isinstance(value, dict) else value


def vector_columns(features):
    columns = {}
    for key in features:
        if key.startswith('embedding_'):
            role, slot = key.removeprefix('embedding_').rsplit('_', 1)
            columns[key] = (role, int(slot))
    return columns


def materialize_vectors(frame, columns, vector_rows):
    data = {}
    for column, (role, index) in columns.items():
        data[column] = [vectors[role][index] if vectors.get(role) is not None else np.nan for vectors in vector_rows]
    return frame.join(pd.DataFrame(data, index=frame.index))


def evaluation_frame(results, rows, metadata):
    features = metadata['features']
    columns = vector_columns(features)
    frame, actual, ids, refs, _, _, _ = _feature_table(rows, [key for key in features if key not in columns], metadata['target'])
    if columns:
        from vector_store import ChromaVectorStore

        roles = {role for role, _ in columns.values()}
        row_ids = [{role: vector_reference(ref, role) for role in roles} for ref in refs]
        requested = {value for row in row_ids for value in row.values() if value}
        if not requested:
            raise ValueError('La evaluación no contiene referencias a vectores para este modelo.')
        store = ChromaVectorStore(app_path(results, 'chroma_db'), metadata['embedding_model'], metadata['embedding_dimensions'])
        try:
            vectors = store.get_many(list(requested))
        finally:
            store.close()
        if requested.difference(vectors) or any(len(value) != metadata['embedding_dimensions'] for value in vectors.values()):
            raise ValueError('Faltan vectores referenciados o sus dimensiones no coinciden.')
        frame = materialize_vectors(frame, columns, [{role: vectors.get(value) for role, value in row.items()} for row in row_ids])
    return frame[features], actual, ids


def set_state(root, model_id, status, state):
    event = {'state': state, 'at_unix': int(time.time())}
    write_json(root / f'{model_id}.status.json', {**event, 'history': [*status['history'], event]})


def evaluate_model(results, model_id, dataset):
    if not SAFE_ID.fullmatch(dataset):
        raise ValueError('Nombre de base inválido.')
    metadata, _ = model_info(results, model_id)
    model_path, partitions = verified_model(results, metadata)
    path = results / dataset / 'vista_respuestas.jsonl'
    if not path.is_file():
        raise ValueError('La evaluación requiere una vista con características ya preparadas.')
    digest = sha256_file(path)
    if dataset == metadata['dataset'] or digest == metadata['view_sha256']:
        raise ValueError('Selecciona una versión distinta de los datos usados para entrenar.')
    target, task = metadata['target'], metadata['task']
    known_questions = set(partitions['source_questions'])
    known_labels = metadata.get('target_labels')
    expected_embeddings = (metadata.get('embedding_model'), metadata.get('embedding_dimensions'))
    requires_embeddings = uses_embeddings(metadata)
    if requires_embeddings and not all(expected_embeddings):
        raise ValueError('El modelo se entrenó con una configuración de embeddings sin identificar o mezclada.')
    if target == 'score' and not metadata.get('score_scale'):
        raise ValueError('El conjunto de entrenamiento necesita una escala de calificación declarada y única.')
    missing, overlap = 0, 0
    excluded = []
    eligible = []
    for record_number, row in enumerate(_records(path), 1):
        answer_id = (row.get('ids') or {}).get('answer_id', '')
        actual = _target_value(row, target)
        if actual is None:
            missing += 1
            excluded.append((record_number, answer_id, 'missing_target'))
            continue
        if question_fingerprint(row) in known_questions:
            overlap += 1
            excluded.append((record_number, answer_id, 'question_overlap'))
            continue
        if target == 'score' and score_scale(row) != metadata['score_scale']:
            raise ValueError('Las escalas de calificación no son compatibles o falta declarar alguna escala.')
        if known_labels is not None and actual not in known_labels:
            raise ValueError(f'La vista contiene una clase ausente en el entrenamiento: {actual}.')
        if requires_embeddings and (row.get('embedding_model'), row.get('embedding_dimensions')) != expected_embeddings:
            raise ValueError('La vista usa un modelo de embeddings o dimensión diferente.')
        eligible.append(row)
    if sha256_file(path) != digest:
        raise ValueError('La vista de evaluación cambió durante la lectura.')
    if len(eligible) < 2:
        raise ValueError(f'Solo quedan {len(eligible)} registros independientes. Se excluyeron {overlap} por pregunta repetida y {missing} sin objetivo.')
    pipeline = joblib.load(model_path)['pipeline']
    ids, actuals, predictions = [], [], []
    for index in range(0, len(eligible), 256):
        frame, actual, batch_ids = evaluation_frame(results, eligible[index:index + 256], metadata)
        predictions.extend(pipeline.predict(frame).tolist())
        actuals.extend(actual.tolist())
        ids.extend(batch_ids)
    if any(not answer_id for answer_id in ids) or len(set(ids)) != len(ids):
        raise ValueError('Cada respuesta evaluada debe tener un ID único.')
    evaluation_id = uuid.uuid4().hex
    root = model_folder(results, model_id)
    folder = evaluation_folder(results, model_id)
    folder.mkdir(parents=True, exist_ok=True)
    csv_file = folder / f'{evaluation_id}.csv'
    with csv_file.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.writer(stream)
        writer.writerow(['answer_id', 'actual', 'predicted', 'absolute_error' if task == 'regression' else 'correct'])
        writer.writerows((key, y, p, abs(y - p) if task == 'regression' else y == p)
                         for key, y, p in zip(ids, actuals, predictions))
    exclusions_file = folder / f'{evaluation_id}_excluidas.csv'
    with exclusions_file.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.writer(stream)
        writer.writerow(['source_record_number', 'answer_id', 'reason'])
        writer.writerows(excluded)
    report = {'evaluation_id': evaluation_id, 'model_id': model_id, 'model_version': metadata['model_version'],
              'dataset': dataset, 'view_sha256': digest, 'target': target, 'score_scale': metadata.get('score_scale'),
              'records': len(ids), 'excluded_question_overlap': overlap, 'excluded_without_target': missing,
              'metrics': model_metrics(task, actuals, predictions, known_labels),
              'baseline': model_metrics(task, actuals, np.repeat(metadata['baseline']['value'], len(ids)), known_labels),
              'predictions_sha256': sha256_file(csv_file), 'exclusions_sha256': sha256_file(exclusions_file),
              'created_at_unix': int(time.time())}
    if task == 'regression':
        report['evaluation_sample_sha256'] = sample_sha256(zip(ids, actuals))
    write_json(folder / f'{evaluation_id}.json', report)
    with LOCK:
        _, status = model_info(results, model_id)
        if status['state'] == 'trained':
            set_state(root, model_id, status, 'evaluated')
    return report


def uses_embeddings(metadata):
    return any(key in NUMERIC_FEATURES or key.startswith('embedding_') or 'paragraph_nearest' in key
               for key in metadata['features'])


def required_fields(metadata):
    fields = ['question']
    features = metadata['features']
    answer_signals = ('question_answer', 'answer_context', 'nearest_answer', 'answer_nearest',
                      'candidate_answer', 'embedding_answer_')
    if any(any(signal in key for signal in answer_signals) for key in features):
        fields.append('answer')
    if metadata.get('context_observed'):
        fields.append('context')
    return fields


def change_state(results, model_id, state):
    transitions = {'evaluated': {'approved'}, 'approved': {'published'}, 'published': {'retired'}, 'retired': {'approved'}}
    with LOCK:
        metadata, status = model_info(results, model_id)
        if state not in transitions.get(status['state'], set()):
            raise ValueError('Completa una evaluación independiente y sigue el orden: aprobar, publicar o retirar.')
        verified_model(results, metadata)
        if state == 'published' and uses_embeddings(metadata) and not (metadata.get('embedding_model') and metadata.get('embedding_dimensions')):
            raise ValueError('El modelo necesita una configuración verificable de embeddings para publicarse.')
        set_state(model_folder(results, model_id), model_id, status, state)
    return {'model_id': model_id, 'model_version': metadata['model_version'], 'state': state}


def input_text(payload, field, limit):
    value = payload.get(field, '')
    if not isinstance(value, str) or len(value) > limit:
        raise ValueError(f'{field} debe ser texto de hasta {limit} caracteres.')
    return value.strip()


def inference_frame(results, metadata, question, answer, context, api_key_file):
    from preparar_vistas import cosine, cosine_features, load_api_key, request_embeddings
    from vector_store import ChromaVectorStore
    from workflow_import import norm

    features = metadata['features']
    values = {TEXT_FEATURES[0]: question, TEXT_FEATURES[1]: answer}
    signals, passages, vectors = {}, {}, {}
    if uses_embeddings(metadata):
        paragraphs = norm.paras(context)
        if len(paragraphs) > 32:
            raise ValueError('El contexto debe contener como máximo 32 párrafos procesables.')
        unique = list(dict.fromkeys(text for text in [question, answer, *paragraphs] if text))
        dimension = metadata['embedding_dimensions']
        store = ChromaVectorStore(app_path(results, 'chroma_db'), metadata['embedding_model'], dimension)
        try:
            ids = {text: store.text_id(text) for text in unique}
            cached = store.get_many(list(ids.values()))
        finally:
            store.close()
        missing = [text for text in unique if ids[text] not in cached]
        by_text = {text: cached.get(ids[text]) for text in unique}
        if missing:
            fresh = request_embeddings(load_api_key(api_key_file), metadata['embedding_model'], dimension, missing, retries=1)
            by_text.update(zip(missing, fresh))
        if any(vector is None or len(vector) != dimension or not np.isfinite(vector).all() for vector in by_text.values()):
            raise ValueError('Los embeddings de la solicitud son inválidos o tienen otra dimensión.')
        vectors = {'question': by_text.get(question), 'answer': by_text.get(answer)}
        if paragraphs:
            vectors['context_centroid'] = np.mean([by_text[paragraph] for paragraph in paragraphs], axis=0).tolist()
            for role in ('question', 'answer'):
                if vectors[role] is not None:
                    index = max(range(len(paragraphs)), key=lambda i: cosine(vectors[role], by_text[paragraphs[i]]))
                    name = f'paragraph_nearest_{role}'
                    passages[name] = {'paragraph_index': index, 'text': paragraphs[index]}
                    vectors[name] = by_text[paragraphs[index]]
        signals = cosine_features(vectors['question'], vectors['answer'], vectors.get('context_centroid'),
                                  vectors.get('paragraph_nearest_question'), vectors.get('paragraph_nearest_answer'))
        values.update({f'cosine_similarities.{key}': value if value is not None else np.nan for key, value in signals.items()})
    for key in TEXT_FEATURES[2:]:
        values[key] = (passages.get(key.split('.')[1]) or {}).get('text', '')
    columns = vector_columns(features)
    frame = materialize_vectors(pd.DataFrame([values]), columns, [vectors])
    evidence = {'cosine_similarities': {key: value for key, value in signals.items()
                                         if f'cosine_similarities.{key}' in features},
                'passages': passages,
                'note': 'Señales observadas. La similitud no indica por sí sola la causa ni la corrección de la calificación.'}
    return frame[features], evidence


def predict(results, payload, api_key_file=None, *, trial=False):
    model_id = str(payload.get('model_id') or '')
    metadata, status = model_info(results, model_id)
    if trial and (status['state'] == 'retired' or not metadata.get('model_version')):
        raise ValueError('Selecciona un modelo versionado y vigente para probar una pregunta nueva.')
    if trial and payload.get('model_version') != metadata['model_version']:
        raise ValueError('La versión seleccionada no coincide con el modelo guardado.')
    if not trial and (status['state'] != 'published' or payload.get('model_version') != metadata.get('model_version')):
        raise ValueError('Selecciona una versión publicada que figure en el catálogo.')
    from workflow_import import norm

    fields = required_fields(metadata)
    texts = {name: norm.clean(input_text(payload, name, 24000 if name == 'context' else 6000)) or ''
             for name in fields}
    for name in fields:
        if not texts[name]:
            raise ValueError(f'El modelo requiere un valor para {name}.')
    model_path, partitions = verified_model(results, metadata)
    if trial and question_fingerprint({'texts': {'question': texts['question']}}) in partitions['source_questions']:
        raise ValueError('La pregunta ya aparece en la fuente de entrenamiento. Escribe una pregunta nueva.')
    if uses_embeddings(metadata) and not (metadata.get('embedding_model') and metadata.get('embedding_dimensions')):
        raise ValueError('El modelo no tiene una configuración única de embeddings para calcular las características.')
    frame, evidence = inference_frame(results, metadata, texts['question'], texts.get('answer', ''),
                                      texts.get('context', ''), api_key_file)
    prediction = joblib.load(model_path)['pipeline'].predict(frame)[0].item()
    request_id = uuid.uuid4().hex
    response = {'request_id': request_id, 'model_id': model_id, 'model_version': metadata['model_version'],
                'target': metadata['target'], 'prediction': prediction, 'score_scale': metadata.get('score_scale'),
                'evidence': evidence, 'mode': 'trial' if trial else 'published'}
    folder = request_folder(results)
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / f'{request_id}.json', {key: value for key, value in response.items() if key != 'evidence'} |
               {'created_at_unix': int(time.time()), 'training_view_sha256': metadata['view_sha256']})
    return response


def sentiment(text, language):
    vocabulary = {
        'es': (
            {'excelente', 'bien', 'bueno', 'buena', 'util', 'claro', 'clara', 'facil', 'entendi', 'gracias',
             'genial', 'encanto', 'feliz', 'agradable', 'satisfecho', 'interesante', 'aprendi', 'mejoro'},
            {'malo', 'mala', 'dificil', 'confuso', 'confusa', 'frustrante', 'decepcionante', 'pesimo', 'terrible',
             'molesto', 'aburrido', 'odio', 'complicado', 'perdido', 'inutil', 'problema'},
            {'no', 'nunca', 'ni', 'sin', 'tampoco'}),
        'en': (
            {'great', 'excellent', 'good', 'helpful', 'clear', 'easy', 'happy', 'thanks', 'love', 'enjoyed',
             'interesting', 'understood', 'useful', 'improved'},
            {'bad', 'hard', 'difficult', 'confusing', 'frustrating', 'disappointing', 'terrible', 'boring', 'hate',
             'useless', 'problem', 'lost', 'upset'},
            {'not', 'never', 'neither', 'without', 'no'}),
    }
    if language not in vocabulary or not text.strip():
        raise ValueError('Envía texto no vacío e indica el idioma: es o en.')
    import unicodedata

    clean = ''.join(char for char in unicodedata.normalize('NFKD', text.casefold()) if not unicodedata.combining(char))
    clean = re.sub(r"n['’]t\b", ' not', clean)
    positive, negative, negations = vocabulary[language]
    score, negation_window, evidence = 0, 0, []
    for token in re.findall(r'[^\W\d_]+|[.!?,;:]', clean):
        if token in negations:
            negation_window = 3
            continue
        if token in '.,!?;:' or token in {'pero', 'aunque', 'but', 'however'}:
            negation_window = 0
            continue
        polarity = int(token in positive) - int(token in negative)
        if polarity:
            value = -polarity if negation_window else polarity
            score += value
            evidence.append({'term': token, 'polarity': value})
        negation_window = max(0, negation_window - 1)
    return {'label': 'positive' if score > 0 else 'negative' if score < 0 else 'neutral',
            'language': language, 'signals': evidence, 'score': score, 'service_version': 'lexicon-1',
            'note': 'Reglas léxicas. Empates, textos mixtos y textos sin señales pueden compartir la etiqueta neutral.'}
