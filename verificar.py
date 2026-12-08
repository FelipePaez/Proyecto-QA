"""Pruebas aisladas: python verificar.py. No modifica datasets existentes."""
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / 'app'), str(ROOT / 'normalizador')]
import normalizar_datasets as norm
from workflow_import import inspect_file, read_file_page
from model_training import train_model, NUMERIC_FEATURES, archive_model
from almacenamiento import evaluation_folder, request_folder
from organizar_datos import move_files, plan_moves, validate_plan


def verify_storage(root):
    root = root.resolve()
    old = {name: root / 'anterior' / name for name in ('originales', 'normalizados', 'trabajo', 'preparados')}
    destination = root / 'datos_centrales'
    source = old['originales'] / 'base.csv'
    model = old['preparados'] / 'modelos_entrenados' / 'modelo-1.joblib'
    evaluation = old['preparados'] / 'modelos_entrenados' / 'evaluaciones' / 'modelo-1' / 'prueba.json'
    for item in (source, model, evaluation):
        item.parent.mkdir(parents=True, exist_ok=True)
        item.write_text(item.name, encoding='utf-8')
    moves = list(plan_moves(destination, old))
    validate_plan(moves, destination, old)
    assert source.exists() and not destination.exists()
    conflict = destination / 'originales' / source.name
    conflict.parent.mkdir(parents=True)
    conflict.write_text('existente', encoding='utf-8')
    try:
        validate_plan(moves, destination, old)
    except ValueError:
        assert source.read_text(encoding='utf-8') == 'base.csv'
        assert conflict.read_text(encoding='utf-8') == 'existente'
    else:
        raise AssertionError('El traslado aceptó sobrescribir un original')
    conflict.unlink()
    move_files(moves)
    assert (destination / 'modelos' / 'modelo-1' / 'evaluaciones' / 'prueba.json').is_file()
    assert (destination / 'modelos' / 'modelo-1' / 'modelo-1.joblib').is_file()
    assert (destination / 'originales' / 'base.csv').read_text(encoding='utf-8') == 'base.csv'
    print('Almacenamiento: vista previa, control de colisiones y traslado OK', flush=True)

def verify_normalization(root):
    from workflow_import import write_normalized

    source = root / 'controlled.jsonl'
    row = {'id': 'id-1', 'q': '<p>¿Cuánto es <strong>1</strong>?</p>', 'a': '1 &lt; 2',
           'c': '<p>A &amp; B</p><p>C<br>D</p><script>oculto</script>', 's': '4,5'}
    rows = [row, row, {**row, 'id': 'id-2', 's': None, 'c': None},
            {'q': '<p>&nbsp;</p>', 'a': 'texto'}, {'q': 'Q', 'a': ' '},
            {'q': 'Q', 'a': None, 'u': True}, ['malformado']]
    config = {'dataset': 'controlled', 'fields': {'question_text': 'q', 'answer_text': 'a',
              'context_text': 'c', 'score': 's', 'is_unanswerable': 'u'}, 'keys': {'source_id': 'id'}}
    norm.write_jsonl(source, rows)
    result, contexts, audit = norm.normalize_custom(source, config)
    assert audit['ready_for_normalization'] and len(result) == 3
    assert audit['counts']['duplicates_removed'] == 1
    assert audit['counts']['malformed_rows'] == audit['counts']['missing_question'] == 1
    assert audit['counts']['missing_answer'] == 1
    assert result[0]['score'] == 4.5 and result[0]['score_id']
    assert result[0]['answer_text'] == '1 < 2'
    assert norm.paras(result[0]['context_text']) == ['A & B', 'C\nD']
    assert result[1]['score'] is None and result[1]['context_text'] is None
    assert result[2]['is_unanswerable'] and result[2]['answer_text'] is None
    assert norm.validate(result, contexts)['score_ids_match_scores']
    export = root / 'export'
    assert write_normalized(source, config, export) == 3
    version = json.loads((export / 'manifest.json').read_text(encoding='utf-8'))['dataset_version']
    assert version['sources'][source.name] == norm.file_sha256(source)
    assert all(norm.file_sha256(export / item['file']) == item['sha256'] for item in version['exports'].values())
    assert write_normalized(source, config, export) == 3
    assert json.loads((export / 'manifest.json').read_text(encoding='utf-8'))['dataset_version'] == version

    norm.write_jsonl(source, [{**row, 's': 'NaN'}, {**row, 'a': ['texto', '<p> </p>']}])
    _, _, blocked = norm.normalize_custom(source, config)
    assert blocked['blocking_errors'] and not blocked['ready_for_normalization']
    assert blocked['counts']['invalid_score'] == blocked['counts']['invalid_answer_items'] == 1
    source.write_text('{"q": "válida"}\n{inválida}\n', encoding='utf-8')
    try:
        norm.normalize_custom(source, config)
    except ValueError as exc:
        assert 'JSONL inválido en línea 2' in str(exc)
    else:
        raise AssertionError('Se aceptó un JSONL corrupto')
    print('Normalización: HTML, duplicados, nulos, corrupción, IDs y versionado OK', flush=True)


def main():
    for folder in ('app', 'normalizador'):
        for path in (ROOT / folder).glob('*.py'):
            compile(path.read_text(encoding='utf-8-sig'), str(path), 'exec')
    with tempfile.TemporaryDirectory(prefix='qa_check_') as temporary:
        root = Path(temporary)
        verify_storage(root)
        for separator in (',', ';'):
            source = root / 'input.csv'
            source.write_text(f'question{separator}answer\n"Pregunta, con coma"{separator}"Respuesta; con punto y coma"\n', encoding='utf-8-sig')
            assert inspect_file(source)['fields'] == ['question', 'answer']
            assert read_file_page(source)[0]['answer'] == 'Respuesta; con punto y coma'
            assert list(norm.read_custom_rows(source, {}))[0][0]['question'] == 'Pregunta, con coma'
        print('CSV: vista previa, paginación y lector de normalización OK', flush=True)
        verify_normalization(root)
        prediction_body = verify_model_services(root)
        dataset = root / 'prueba'
        dataset.mkdir()
        rows = [{'ids': {'answer_id': f'a{i}'},
                 'targets': {'score': i % 5, 'is_unanswerable': bool(i % 2)},
                 'cosine_similarities': {key.split('.')[-1]: (i % 5) / 5 for key in NUMERIC_FEATURES}}
                for i in range(60)]
        (dataset / 'vista_respuestas.jsonl').write_text('\n'.join(json.dumps(row) for row in rows), encoding='utf-8')
        for task, target, model in [('regression', 'score', 'ridge'), ('classification', 'is_unanswerable', 'logistic_regression')]:
            result = train_model(root, 'prueba', {'task': task, 'target': target, 'model': model, 'features': 'similarities', 'optimize': True})
            assert result['train_records'] + result['test_records'] == 60
            assert archive_model(root, result['model_id']).is_file()
            if task == 'regression':
                assert result['metrics']['pearson'] > .99
            else:
                classes = result['metrics']['per_class']
                assert len(classes) == 2 and sum(row['support'] for row in classes) == result['test_records']
            print(task, result['metrics'], flush=True)
        for command in ('servir', 'normalizar', 'buscar', 'embeddings'):
            result = subprocess.run([sys.executable, str(ROOT / 'qa.py'), command, '--help'], capture_output=True, timeout=60)
            assert result.returncode == 0, result.stderr
        token = 'token-de-prueba-local'
        origin = 'https://cliente.qa.test'
        process = subprocess.Popen([sys.executable, str(ROOT / 'qa.py'), 'servir', '--port', '18768',
                                    '--results-dir', str(root), '--normalized-dir', str(root), '--service-origin', origin],
                                   env={**os.environ, 'QA_SERVICE_TOKEN': token})
        try:
            for attempt in range(30):
                try:
                    with urllib.request.urlopen('http://127.0.0.1:18768/', timeout=2) as response:
                        assert b'mlModels' in response.read()
                    break
                except OSError:
                    time.sleep(1)
            else:
                raise AssertionError('El servidor no arrancó')
            print('Arranque desde terminal y respuesta HTTP OK', flush=True)
            with urllib.request.urlopen('http://127.0.0.1:18768/api/storage', timeout=10) as response:
                places = {item['label']: Path(item['path']) for item in json.load(response)['folders']}
                assert places['Datos preparados'] == root.resolve()
                assert places['Modelos y evaluaciones'] == root.resolve() / 'modelos_entrenados'
            verify_service_http(origin, token, prediction_body)
        finally:
            subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'], capture_output=True) if sys.platform == 'win32' else process.terminate()
    print('Verificación completada', flush=True)

def verify_model_services(root):
    from model_services import change_state, evaluate_model, list_models, predict, sentiment

    def make_view(name, first, count):
        destination = root / name
        destination.mkdir()
        rows = []
        for index in range(first, first + count):
            rows.append({'ids': {'answer_id': f'{name}-{index}'},
                         'texts': {'question': f'Pregunta de práctica {index // 2}',
                                   'candidate_answer': 'Respuesta suficiente' if index % 2 else 'Respuesta incompleta'},
                         'targets': {'score': 4.0 if index % 2 else 1.0, 'score_scale': '0..5'}})
        norm.write_jsonl(destination / 'vista_respuestas.jsonl', rows)

    make_view('ajuste', 0, 40)
    make_view('evaluacion', 38, 22)
    make_view('copia', 0, 40)
    model = train_model(root, 'ajuste', {'task': 'regression', 'target': 'score', 'model': 'ridge', 'features': 'text'})
    model_id = model['model_id']
    assert list_models(root, published_only=True) == []
    body = {'model_id': model_id, 'model_version': model['model_version'], 'question': 'Pregunta nueva',
            'answer': 'Respuesta suficiente'}
    trial = predict(root, body, trial=True)
    assert trial['mode'] == 'trial' and trial['prediction'] > 2.5
    assert list_models(root)[0]['state'] == 'trained' and list_models(root)[0]['evaluations'] == []
    try:
        predict(root, {**body, 'question': 'PREGUNTA de práctica 0?'}, trial=True)
    except ValueError as exc:
        assert 'ya aparece' in str(exc)
    else:
        raise AssertionError('La prueba independiente aceptó una pregunta usada en la fuente de entrenamiento')
    try:
        evaluate_model(root, model_id, 'copia')
    except ValueError as exc:
        assert 'independientes' in str(exc)
    else:
        raise AssertionError('Se aceptó la copia de la base de ajuste como evaluación independiente')
    report = evaluate_model(root, model_id, 'evaluacion')
    assert report['records'] == 20 and report['excluded_question_overlap'] == 2
    excluded = evaluation_folder(root, model_id) / (report['evaluation_id'] + '_excluidas.csv')
    assert excluded.read_text(encoding='utf-8-sig').splitlines()[1:] == [
        '1,evaluacion-38,question_overlap', '2,evaluacion-39,question_overlap']
    assert report['evaluation_sample_sha256'] == list_models(root)[0]['evaluations'][0]['evaluation_sample_sha256']
    assert report['metrics']['mae'] < report['baseline']['mae']
    assert list_models(root)[0]['state'] == 'evaluated'
    change_state(root, model_id, 'approved')
    change_state(root, model_id, 'published')
    assert list_models(root, published_only=True)[0]['model_id'] == model_id
    result = predict(root, body)
    assert result['model_version'] == model['model_version'] and result['prediction'] > 2.5
    log_file = request_folder(root) / (result['request_id'] + '.json')
    assert json.loads(log_file.read_text(encoding='utf-8'))['training_view_sha256'] == model['view_sha256']
    change_state(root, model_id, 'retired')
    assert list_models(root, published_only=True) == []
    try:
        predict(root, body)
    except ValueError as exc:
        assert 'publicada' in str(exc)
    else:
        raise AssertionError('El servicio aceptó un modelo retirado')
    assert sentiment('La explicación no fue clara.', 'es')['label'] == 'negative'
    assert sentiment('The example was helpful.', 'en')['label'] == 'positive'
    assert sentiment('La clase comienza a las ocho.', 'es')['label'] == 'neutral'
    print('Servicios PLN: evaluación independiente, publicación, inferencia, trazabilidad y retiro OK', flush=True)
    change_state(root, model_id, 'approved')
    change_state(root, model_id, 'published')
    return body


def verify_service_http(origin, token, prediction_body):
    import urllib.error

    base = 'http://127.0.0.1:18768/api/v1/'
    preflight = urllib.request.Request(base + 'predict', method='OPTIONS', headers={
        'Origin': origin, 'Access-Control-Request-Method': 'POST',
        'Access-Control-Request-Headers': 'authorization, content-type'})
    with urllib.request.urlopen(preflight, timeout=30) as response:
        assert response.status == 204 and response.headers['Access-Control-Allow-Origin'] == origin
    try:
        urllib.request.urlopen(base + 'models', timeout=30)
    except urllib.error.HTTPError as exc:
        assert exc.code == 401
    else:
        raise AssertionError('El servicio aceptó una solicitud sin el token configurado')

    def call(route, payload=None):
        request = urllib.request.Request(base + route, headers={
            'Origin': origin, 'Authorization': f'Bearer {token}', 'Content-Type': 'application/json'},
            data=json.dumps(payload).encode() if payload is not None else None)
        with urllib.request.urlopen(request, timeout=60) as response:
            assert response.headers['Access-Control-Allow-Origin'] == origin
            return json.load(response)

    assert call('models')['models'][0]['model_id'] == prediction_body['model_id']
    assert call('predict', prediction_body)['request_id']
    assert call('sentiment', {'text': 'La guía fue útil.', 'language': 'es'})['label'] == 'positive'
    trial = urllib.request.Request('http://127.0.0.1:18768/api/models/trial',
                                   headers={'Content-Type': 'application/json'}, data=json.dumps(prediction_body).encode())
    with urllib.request.urlopen(trial, timeout=30) as response:
        assert json.load(response)['mode'] == 'trial'
    print('API HTTP: catálogo, predicción, sentimientos, token y CORS OK', flush=True)


if __name__ == '__main__':
    main()
