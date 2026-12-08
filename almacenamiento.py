"""Rutas de datos compartidas por la terminal, la interfaz y los scripts."""
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parent
LEGACY = {
    'originales': ROOT / 'normalizador' / 'originales',
    'normalizados': ROOT / 'normalizador' / 'resultados',
    'trabajo': ROOT / 'normalizador' / 'trabajo',
    'preparados': ROOT / 'app' / 'resultados',
}
APP_FOLDERS = {'chroma_db': 'chroma_db', 'modelos': 'modelos_entrenados',
               'cargas': 'importaciones', 'exportaciones': 'exportaciones'}


def data_root():
    value = os.environ.get('QA_DATA_DIR')
    return Path(value).expanduser().resolve() if value else ROOT / 'datos'


def data_path(name):
    current = data_root() / name
    if current.exists() or os.environ.get('QA_DATA_DIR'):
        return current
    legacy = LEGACY.get(name)
    if legacy and legacy.is_dir() and any(item.name != '.gitkeep' for item in legacy.iterdir()):
        return legacy
    return current


def app_path(results, name):
    results = Path(results)
    # Directorios personalizados y pruebas conservan el esquema de --results-dir.
    if results.resolve() == (data_root() / 'preparados').resolve():
        return data_root() / name
    return results / APP_FOLDERS[name]


def relocated_source(path):
    path = Path(path)
    for section in ('originales', 'trabajo', 'preparados'):
        try:
            relative = path.relative_to(LEGACY[section])
        except ValueError:
            continue
        if section == 'preparados' and relative.parts and relative.parts[0] == 'importaciones':
            return app_path(data_path('preparados'), 'cargas').joinpath(*relative.parts[1:])
        return data_path(section) / relative
    return path


def model_folder(results, model_id, *, writing=False):
    root = app_path(results, 'modelos')
    folder = root / model_id
    if not writing and not folder.exists() and (root / f'{model_id}.joblib').is_file():
        return root
    return folder


def evaluation_folder(results, model_id):
    root = app_path(results, 'modelos')
    folder = model_folder(results, model_id)
    return root / 'evaluaciones' / model_id if folder == root else folder / 'evaluaciones'


def request_folder(results):
    if Path(results).resolve() == (data_root() / 'preparados').resolve():
        return data_root() / 'solicitudes'
    return app_path(results, 'modelos') / 'solicitudes'
