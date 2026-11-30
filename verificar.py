"""Pruebas aisladas: python verificar.py. No modifica datasets existentes."""
import io
import json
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
        for separator in (',', ';'):
            source = root / 'input.csv'
            source.write_text(f'question{separator}answer\n"Pregunta, con coma"{separator}"Respuesta; con punto y coma"\n', encoding='utf-8-sig')
            assert inspect_file(source)['fields'] == ['question', 'answer']
            assert read_file_page(source)[0]['answer'] == 'Respuesta; con punto y coma'
            assert list(norm.read_custom_rows(source, {}))[0][0]['question'] == 'Pregunta, con coma'
        print('CSV: vista previa, paginación y lector de normalización OK', flush=True)
        verify_normalization(root)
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
            print(task, result['metrics'], flush=True)
        for command in ('servir', 'normalizar', 'buscar', 'embeddings'):
            result = subprocess.run([sys.executable, str(ROOT / 'qa.py'), command, '--help'], capture_output=True, timeout=60)
            assert result.returncode == 0, result.stderr
        process = subprocess.Popen([sys.executable, str(ROOT / 'qa.py'), 'servir', '--port', '18768', '--results-dir', str(root), '--normalized-dir', str(root)])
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
        finally:
            subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'], capture_output=True) if sys.platform == 'win32' else process.terminate()
    print('Verificación completada', flush=True)

if __name__ == '__main__':
    main()
