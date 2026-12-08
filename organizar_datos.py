"""Mueve los datos locales al directorio central, conservando los archivos originales."""
import argparse
from pathlib import Path

from almacenamiento import APP_FOLDERS, LEGACY, data_root


def children(directory):
    return sorted(directory.iterdir()) if directory.is_dir() else []


def plan_moves(destination, old):
    for item in children(old['originales']):
        if item.name != '.gitkeep':
            yield item, destination / 'originales' / item.name
    for section in ('normalizados', 'trabajo'):
        if old[section].exists():
            yield old[section], destination / section
    app_root = old['preparados']
    app_targets = {legacy: name for name, legacy in APP_FOLDERS.items()}
    models = app_root / APP_FOLDERS['modelos']
    for item in children(app_root):
        if item == models:
            continue
        if item.name in app_targets:
            target = destination / app_targets[item.name]
        elif item.name in {'embeddings.sqlite3', '_archivo_pruebas'}:
            target = destination / 'archivo_local' / item.name
        else:
            target = destination / 'preparados' / item.name
        yield item, target

    model_ids = {item.stem for item in models.glob('*.joblib')}
    for item in children(models):
        if item.name == 'evaluaciones':
            for evaluation in children(item):
                if evaluation.name in model_ids:
                    yield evaluation, destination / 'modelos' / evaluation.name / 'evaluaciones'
                else:
                    yield evaluation, destination / 'archivo_local' / 'evaluaciones' / evaluation.name
        elif item.name == 'solicitudes':
            yield item, destination / 'solicitudes'
        elif item.is_dir() and (item / f'{item.name}.joblib').is_file():
            yield item, destination / 'modelos' / item.name
        else:
            owner = next((name for name in sorted(model_ids, key=len, reverse=True)
                          if item.name in {name + suffix for suffix in ('.joblib', '.zip', '.json', '.status.json',
                                                                        '_predicciones.csv', '_particiones.json')}), None)
            target = destination / 'modelos' / owner if owner else destination / 'archivo_local' / 'modelos'
            yield item, target / item.name


def validate_plan(moves, destination, old):
    destination = destination.resolve()
    if any(destination.is_relative_to(path.resolve()) or path.resolve().is_relative_to(destination)
           for path in old.values()):
        raise ValueError('El destino debe estar separado de las carpetas anteriores.')
    destinations = set()
    for source, target in moves:
        if source.resolve() != source.absolute() or not any(source.is_relative_to(path) for path in old.values()):
            raise ValueError(f'Origen fuera del árbol previsto o enlace: {source}')
        resolved = target.resolve()
        if not resolved.is_relative_to(destination) or resolved != target.absolute() or resolved in destinations:
            raise ValueError(f'Destino inválido o repetido: {target}')
        if target.exists() or any(parent.exists() and not parent.is_dir() for parent in target.parents):
            raise ValueError(f'Ya existe un elemento incompatible en {target}. Revisa el destino antes de continuar.')
        destinations.add(resolved)
    if any(parent in destinations for path in destinations for parent in path.parents):
        raise ValueError('Hay destinos superpuestos. Revisa el plan antes de continuar.')


def move_files(moves):
    moved, created = [], []
    try:
        for source, target in moves:
            for parent in reversed(target.parents):
                if not parent.exists():
                    parent.mkdir()
                    created.append(parent)
            if target.exists():
                raise FileExistsError(target)
            source.rename(target)
            moved.append((source, target))
    except OSError:
        for source, target in reversed(moved):
            target.rename(source)
        for folder in reversed(created):
            if folder.is_dir() and not any(folder.iterdir()):
                folder.rmdir()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--aplicar', action='store_true', help='Aplica los traslados con QA cerrado. Por defecto muestra el plan.')
    args = parser.parse_args()
    destination = data_root()
    moves = list(plan_moves(destination, LEGACY))
    try:
        validate_plan(moves, destination, LEGACY)
        if args.aplicar:
            move_files(moves)
            # Solo retira contenedores vacíos conocidos. Los originales incluyen un .gitkeep versionado.
            for folder in (LEGACY['preparados'] / 'modelos_entrenados' / 'evaluaciones',
                           LEGACY['preparados'] / 'modelos_entrenados', LEGACY['preparados']):
                if folder.is_dir() and not any(folder.iterdir()):
                    folder.rmdir()
        for source, target in moves:
            print(f'{source.name} -> {target.relative_to(destination)}')
        print(f'{len(moves)} traslados {"aplicados" if args.aplicar else "previstos"}. Carpeta: {destination}')
    except (OSError, ValueError) as exc:
        parser.exit(1, f'No se pudo reorganizar: {exc}\n')


if __name__ == '__main__':
    main()
