"""Terminal de Proyecto QA."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datos', type=Path, help='Carpeta de datos. También se puede configurar con QA_DATA_DIR.')
    parser.add_argument('comando', choices=['servir', 'normalizar', 'buscar', 'embeddings', 'organizar-datos'])
    parser.add_argument('opciones', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.datos:
        os.environ['QA_DATA_DIR'] = str(args.datos.expanduser().resolve())
    scripts = {'servir': ROOT / 'app/app_interactiva.py',
               'normalizar': ROOT / 'normalizador/normalizar_datasets.py',
               'buscar': ROOT / 'normalizador/buscar.py',
               'embeddings': ROOT / 'app/preparar_vistas.py',
               'organizar-datos': ROOT / 'organizar_datos.py'}
    if args.comando == 'servir':
        from almacenamiento import data_path
        for section in ('preparados', 'normalizados'):
            data_path(section).mkdir(parents=True, exist_ok=True)
    return subprocess.call([sys.executable, str(scripts[args.comando]), *args.opciones], cwd=ROOT)

if __name__ == '__main__':
    raise SystemExit(main())
