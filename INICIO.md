# Ejecutar Proyecto QA sin un IDE

Instala Python 3.11 o 3.12 y descarga o clona este repositorio. Abre una terminal en su carpeta.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe qa.py servir --port 8768
```

En Linux o macOS usa `.venv/bin/python` en lugar de `.venv\Scripts\python.exe`.
Abre http://127.0.0.1:8768 en tu navegador. Mantén la terminal abierta; Ctrl+C detiene el servidor. No requiere VS Code. La interfaz necesita que este proceso esté ejecutándose.

## Organización

- `qa.py`: entrada única desde terminal.
- `app/`: interfaz web, embeddings y entrenamiento. `app/resultados/` conserva vistas, ChromaDB y modelos entrenados.
- `normalizador/`: lectura y normalización. Sus fuentes están en `originales/` y sus salidas en `resultados/`.
- `requirements.txt`: instalación de dependencias desde la raíz.

```powershell
python qa.py normalizar --help
python qa.py buscar --help
python qa.py embeddings --help
python qa.py servir --help
```

Los CSV detectan coma, punto y coma, tabulador o barra vertical. Un punto decimal no es un separador de columnas. El normalizador permite fijar `delimiter` en una configuración si la detección no corresponde a la fuente.

Pearson compara calificaciones reales y predichas en la evaluación de regresión. Va de -1 a 1; no mide por sí solo el error de calificación. Con valores constantes no está definido y se informa como nulo.

## Llevar el proyecto a otro equipo

Instala las dependencias en un entorno nuevo; no copies `.venv`. Git contiene código y configuraciones, pero no las bases y resultados locales. Para conservar tus datos, copia `normalizador/originales`, `normalizador/resultados` y `app/resultados` con el servidor detenido. Configura la clave API en el equipo de destino para generar embeddings nuevos.
