"""Entrada única: python qa.py servir | normalizar | buscar | embeddings."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('comando', choices=['servir', 'normalizar', 'buscar', 'embeddings'])
    args = parser.parse_args(sys.argv[1:2])
    extra = sys.argv[2:]
    scripts = {'servir': ROOT / 'app/app_interactiva.py',
               'normalizar': ROOT / 'normalizador/normalizar_datasets.py',
               'buscar': ROOT / 'normalizador/buscar.py',
               'embeddings': ROOT / 'app/preparar_vistas.py'}
    if args.comando == 'servir':
        (ROOT / 'app/resultados').mkdir(exist_ok=True)
        (ROOT / 'normalizador/resultados').mkdir(exist_ok=True)
    return subprocess.call([sys.executable, str(scripts[args.comando]), *extra], cwd=ROOT)

if __name__ == '__main__':
    raise SystemExit(main())
