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
