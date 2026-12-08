"""Trazabilidad de vistas, particiones y artefactos de entrenamiento."""
import hashlib
import json
import re
import tempfile
import unicodedata
from pathlib import Path


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, item):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(item, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def question_fingerprint(row):
    texts = row.get('texts') or {}
    ids = row.get('ids') or {}
    question = unicodedata.normalize('NFKC', str(texts.get('question') or '')).casefold()
    question = ' '.join(re.findall(r'\w+', question))
    if not question:
        question = str(ids.get('question_id') or ids.get('answer_id') or '')
    if not question:
        raise ValueError('Se necesita el texto o el identificador de la pregunta para verificar el solapamiento.')
    return hashlib.sha256(question.encode('utf-8')).hexdigest()


def score_scale(row):
    scale = str((row.get('targets') or {}).get('score_scale') or '').strip()
    # Las dos versiones Mohler expresan notas de 0 a 5, con distinta agregación.
    if scale in {'0..5', '0..5 (promedio normalizado)'}:
        return 'numeric:0..5'
    return scale or None
