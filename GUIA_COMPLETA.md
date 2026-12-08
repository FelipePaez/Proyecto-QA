# Guía completa de Proyecto QA

Esta guía explica el proyecto desde cero. No necesitas conocer Python, embeddings ni aprendizaje automático para seguirla. Empieza por la sección de instalación y avanza en orden la primera vez.

## 1. Qué hace el programa

Proyecto QA sirve para trabajar con bases de preguntas y respuestas. El flujo completo es:

```text
Archivo original
      ↓
Normalización e IDs trazables
      ↓
Embeddings y similitudes
      ↓
Datos de entrenamiento
      ↓
Modelo de regresión o clasificación
      ↓
Métricas, predicciones y modelo descargable
```

El programa puede:

- guardar y explorar un CSV, TSV, JSON o JSONL sin modificarlo;
- normalizar bases diferentes a un mismo formato;
- crear IDs relacionados para contexto, pregunta, respuesta, párrafo y calificación;
- dividir el contexto en párrafos;
- convertir textos en vectores llamados *embeddings*;
- guardar los vectores localmente en ChromaDB;
- calcular similitudes coseno entre pregunta, respuesta y contexto;
- preparar archivos JSONL y CSV para análisis o entrenamiento;
- entrenar modelos supervisados de regresión o clasificación;
- evaluar el modelo con datos reservados y descargar el resultado.

El modelo de scikit-learn que se entrena aquí predice una nota o una clase. No es un modelo generativo y no redacta respuestas nuevas.

## 2. Conceptos básicos

### Base original

Es el archivo tal como fue obtenido. Conserva sus nombres de columnas, estructura y valores. Guardarlo como original permite consultarlo, pero todavía no crea IDs comunes, párrafos, embeddings ni similitudes.

### Base normalizada

Es una copia organizada en el formato común del proyecto. Cada registro queda relacionado con un contexto, una pregunta y una respuesta. La normalización crea IDs, pero todavía no genera embeddings.

### Vista procesada

Es el resultado de tomar una base normalizada y calcular embeddings, párrafos cercanos y similitudes. Esta vista sí puede utilizarse para entrenar modelos.

### Embedding

Es una lista de números que representa el significado aproximado de un texto. Preguntas o respuestas semánticamente parecidas suelen producir vectores cercanos.

### Similitud coseno

Compara la dirección de dos vectores:

- cerca de `1`: los textos tienen una representación muy parecida;
- cerca de `0`: hay poca relación;
- menor que `0`: las representaciones apuntan en direcciones opuestas.

Una similitud alta no garantiza que la respuesta sea correcta. Es una característica que el modelo puede combinar con otras señales.

### Objetivo o etiqueta

Es la respuesta que el modelo debe aprender a predecir. Puede ser una calificación numérica, una categoría o una etiqueta como “respondible/no respondible”.

## 3. Carpetas importantes

```text
Proyecto-QA/
├── qa.py                         Entrada principal desde terminal
├── verificar.py                  Pruebas automáticas del proyecto
├── requirements.txt              Dependencias de Python
├── app/                          Interfaz, embeddings y entrenamiento
│   ├── app_interactiva.py        Servidor y aplicación web
│   ├── preparar_vistas.py        Cálculo de embeddings y similitudes
│   ├── model_training.py         Entrenamiento con scikit-learn
│   └── vector_store.py           Acceso a ChromaDB
├── normalizador/                 Conversión y búsqueda desde terminal
├── documentacion/                 Informes y evidencias
└── datos/                        Archivos locales de trabajo
    ├── originales/               Fuentes de datos
    ├── normalizados/             Datos limpios y manifiesto
    ├── preparados/               Vistas con similitudes y objetivos
    ├── chroma_db/                Embeddings
    ├── modelos/                  Una carpeta por versión de modelo
    └── exportaciones/            Archivos que se exportan desde la interfaz
```

La carpeta `datos/` se guarda en tu equipo. Si cambias de computador, copia esta carpeta completa con el servidor detenido. En la interfaz puedes abrir **¿Dónde están mis archivos?** para ver la ubicación efectiva.

## 4. Instalación en Windows

### Paso 1. Instalar Python

Instala Python 3.11 o 3.12. Durante la instalación activa la opción para agregar Python al `PATH`.

Comprueba la instalación en PowerShell:

```powershell
python --version
```

### Paso 2. Descargar el proyecto

Puedes descargar el ZIP de GitHub y descomprimirlo o clonarlo:

```powershell
git clone https://github.com/FelipePaez/Proyecto-QA.git
cd Proyecto-QA
```

Si ya tienes esta copia local, entra en ella:

```powershell
cd "C:\Users\Felipe Paez\Documents\Codex\2026-09-26\ne\outputs"
```

### Paso 3. Crear el entorno virtual

El entorno virtual mantiene las dependencias del proyecto separadas de otros programas:

```powershell
python -m venv .venv
```

### Paso 4. Instalar dependencias

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Esto instala ChromaDB, scikit-learn, pandas, OpenAI y las demás bibliotecas.

En esta copia de desarrollo también puede existir `app\.venv`. Si quieres utilizar ese entorno ya instalado, sustituye `.\.venv\Scripts\python.exe` por `.\app\.venv\Scripts\python.exe` en los ejemplos.

## 5. Iniciar y detener la aplicación

Desde la carpeta donde se encuentra `qa.py`, ejecuta:

```powershell
.\.venv\Scripts\python.exe qa.py servir --port 8768
```

Con el entorno existente de esta copia:

```powershell
.\app\.venv\Scripts\python.exe qa.py servir --port 8768
```

Abre en el navegador:

```text
http://127.0.0.1:8768
```

La terminal debe permanecer abierta. La dirección `127.0.0.1` significa que la aplicación funciona en tu propio computador; no es una página pública.

Para detenerla, vuelve a la terminal y presiona `Ctrl+C`.

Si cambias el código o la interfaz, detén y vuelve a iniciar el servidor. Después usa `Ctrl+F5` en el navegador.

## 6. Recorrido rápido recomendado

La primera vez sigue este orden:

1. **Añadir datos:** carga un archivo y guárdalo como original o normalízalo.
2. **Preparar y normalizar:** asigna los campos que se usarán, calcula embeddings y similitudes.
3. **Entrenar modelos:** elige el objetivo, algoritmo y características.
4. **Explorar resultados:** revisa registros, IDs, textos, similitudes y calificaciones.

No tienes que repetir todos los pasos siempre. Una base ya normalizada puede reutilizarse y los embeddings existentes en ChromaDB también se reutilizan.

## 7. Pestaña “Añadir datos”

Esta pestaña permite incorporar un archivo nuevo al proyecto.

### Formatos aceptados

- `.csv`: columnas separadas normalmente por coma o punto y coma;
- `.tsv`: columnas separadas por tabulador;
- `.jsonl`: un objeto JSON por línea;
- `.json`: lista de objetos o estructura anidada.

### Paso 1. Seleccionar el archivo

Arrastra el archivo al área indicada o pulsa para seleccionarlo. La vista previa muestra:

- formato y tamaño;
- número aproximado de registros;
- campos detectados;
- porcentaje de filas que contiene cada campo;
- ejemplos de valores.

Si el CSV usa coma, punto y coma, tabulador o barra vertical, el programa intenta detectar el separador automáticamente.

### Opción A. Guardar como original

Usa esta opción si solo quieres conservar y consultar el archivo sin modificarlo.

El resultado aparecerá en **Explorar resultados** como `Original`. No tendrá IDs normalizados, párrafos, embeddings ni similitudes.

### Opción B. Normalizar

Usa esta opción para convertir el archivo al esquema común. Debes asignar como mínimo:

- **Pregunta:** enunciado presentado al estudiante;
- **Respuesta:** texto que será analizado.

Los demás campos son opcionales:

- **Contexto:** pasaje con la información necesaria para responder;
- **Respuesta esperada:** solución correcta o de referencia;
- **Calificación:** nota humana numérica;
- **No respondible:** etiqueta que indica si el contexto permite responder;
- **ID de origen:** identificador que ya existe en tu archivo.

Ejemplo para un CSV:

```csv
registro,pregunta,respuesta,contexto,nota
1,"¿Cuál es la capital de Colombia?","Bogotá","Colombia es un país cuya capital es Bogotá.",5
2,"¿Cuál es la capital de Colombia?","Medellín","Colombia es un país cuya capital es Bogotá.",1
```

Mapeo:

| Rol del programa | Columna del ejemplo |
|---|---|
| Pregunta | `pregunta` |
| Respuesta | `respuesta` |
| Contexto | `contexto` |
| Calificación | `nota` |
| ID de origen | `registro` |

Pulsa **Analizar calidad para normalizar**. El informe señala preguntas o respuestas vacías, notas no numéricas, duplicados y otros problemas. Corrige el archivo o el mapeo si aparecen errores bloqueantes. Después pulsa **Normalizar y guardar versión estandarizada**.

### JSON anidado

Un JSON puede tener los registros dentro de una ruta como `data.items`. El programa muestra rutas candidatas. Para acceder desde un objeto hijo a un campo superior se pueden usar rutas relativas como `../../context`.

No uses rutas relativas si todas las propiedades están en el mismo objeto.

## 8. Cómo se crean y relacionan los IDs

Los prefijos permiten reconocer el tipo:

| Prefijo | Significado | Ejemplo |
|---|---|---|
| `C-` | Contexto | `C-SQDV-4f33a3880f741a` |
| `P-` | Pregunta | `P-SQDV-f546dc90d96d01` |
| `R-` | Respuesta | `R-SQDV-8c8b03d045ed40` |
| `PAR-` | Párrafo | `PAR-SQDV-26babee355b437` |
| `CAL-` | Calificación | aparece cuando existe una nota |
| `E-` | Embedding | `E-88359bb6ff6bc706c63b647d` |
| `EC-` | Centroide del contexto | `EC-94ecd3f4cc2aeb42d6dfb0c9` |

`SQDV` identifica en este ejemplo a SQuAD dev. La parte final se deriva de las claves de origen mediante SHA-256 abreviado. Esto permite repetir la normalización del mismo contenido y obtener los mismos IDs.

La relación no depende de que los textos se parezcan visualmente. Cada fila normalizada contiene explícitamente:

```json
{
  "context_id": "C-SQDV-...",
  "question_id": "P-SQDV-...",
  "answer_id": "R-SQDV-...",
  "paragraph_id": "PAR-SQDV-...",
  "score_id": null
}
```

Una pregunta apunta a su contexto. Una respuesta apunta a su pregunta. Una calificación, si existe, corresponde a una respuesta. Varios registros pueden compartir contexto o pregunta y tener respuestas diferentes.

## 9. Normalizar una base integrada

La pestaña también permite normalizar fuentes ya configuradas:

- SQuAD 2.0 train y dev;
- CMU QA;
- Mohler 1.0 y 2.0;
- ROARS de 2 y 3 clases;
- BoolQ train y dev cuando sus archivos locales están disponibles.

Selecciona una base y decide si se permite descargar lo que falte. Con descarga desactivada solo se utilizan archivos existentes en `datos/originales`.

También puedes hacerlo desde terminal:

```powershell
.\.venv\Scripts\python.exe qa.py normalizar --dataset squad2_dev --no-download
```

Para descargar una fuente integrada que falte:

```powershell
.\.venv\Scripts\python.exe qa.py normalizar --dataset squad2_dev --download
```

Para todas las fuentes integradas disponibles:

```powershell
.\.venv\Scripts\python.exe qa.py normalizar --dataset all --no-download
```

`--no-download` no significa “no normalizar”. Significa “normaliza usando únicamente archivos locales”.

## 10. Pestaña “Preparar y normalizar”

Esta etapa crea la vista que utilizarán el análisis y el entrenamiento.

### Paso 1. Cargar y previsualizar

Selecciona el archivo que quieres procesar. La aplicación detecta sus campos y muestra una muestra paginada. Confirma que los registros se estén interpretando correctamente.

### Paso 2. Asignar campos

Asigna pregunta y respuesta. Contexto, calificación, respuesta esperada, no respondible e ID de origen son opcionales.

Cuando cambias una opción, la vista de ejemplo indica qué valor real se tomó del archivo. Revísala antes de procesar.

### Paso 3. Calcular características

Al procesar, el programa:

1. estandariza cada registro;
2. separa el contexto en párrafos;
3. obtiene el embedding de la pregunta;
4. obtiene el embedding de la respuesta;
5. obtiene un embedding por párrafo del contexto;
6. calcula el centroide del contexto;
7. encuentra el párrafo más cercano a la pregunta;
8. encuentra el párrafo más cercano a la respuesta;
9. calcula siete similitudes coseno;
10. guarda las referencias a vectores y los objetivos.

Las siete similitudes son:

1. pregunta con respuesta;
2. pregunta con centroide del contexto;
3. respuesta con centroide del contexto;
4. pregunta con el párrafo más cercano a la pregunta;
5. pregunta con el párrafo más cercano a la respuesta;
6. respuesta con el párrafo más cercano a la pregunta;
7. respuesta con el párrafo más cercano a la respuesta.

### Clave de OpenAI

La generación de embeddings necesita una clave API válida y conexión a Internet. La clave se puede leer desde un archivo local o desde `OPENAI_API_KEY`.

Ejemplo temporal en PowerShell:

```powershell
$env:OPENAI_API_KEY="tu_clave"
.\.venv\Scripts\python.exe qa.py servir --port 8768
```

Es más seguro conservar la clave en un archivo fuera del repositorio y pasar su ruta al iniciar:

```powershell
.\.venv\Scripts\python.exe qa.py servir --port 8768 --api-key-file "C:\ruta\KEY.txt"
```

No publiques la clave en GitHub. Las solicitudes de embeddings pueden generar consumo facturable en la cuenta de OpenAI.

### Probar antes de procesar todo

Desde terminal puedes procesar pocas respuestas:

```powershell
.\.venv\Scripts\python.exe qa.py embeddings --dataset squad2_dev --limit 3 --api-key-file "C:\ruta\KEY.txt"
```

Si el resultado es correcto, ejecuta la base completa quitando `--limit`:

```powershell
.\.venv\Scripts\python.exe qa.py embeddings --dataset squad2_dev --api-key-file "C:\ruta\KEY.txt"
```

`--limit` solo limita una prueba. No debe usarse en la ejecución final si necesitas todas las filas.

## 11. ChromaDB y almacenamiento de embeddings

Los embeddings no se repiten dentro de cada CSV porque ocuparían demasiado espacio. Se guardan en:

```text
datos/chroma_db/
```

Las vistas guardan identificadores como `E-...` o `EC-...`. Cuando el modelo necesita el vector completo, busca ese ID en ChromaDB.

Ventajas:

- evita duplicar miles de números en cada fila;
- reutiliza un vector si el texto ya fue procesado;
- permite recuperar varios embeddings por ID;
- mantiene el CSV más manejable.

No borres `chroma_db` si quieres reutilizar los embeddings. Si la eliminas, las vistas pueden conservar referencias a vectores que ya no existen y tendrás que regenerarlas.

## 12. Pestaña “Entrenar modelos”

Solo aparecen bases que ya tienen características calculadas.

### Paso 1. Elegir la base

Selecciona una vista procesada. Si no aparece, vuelve a **Preparar y normalizar** y termina el cálculo de características.

### Paso 2. Elegir el tipo de tarea

#### Regresión

Predice un número continuo, por ejemplo una calificación de `0` a `5`.

Algoritmos disponibles:

- Ridge;
- Random Forest Regressor;
- Extra Trees Regressor;
- Support Vector Regression.

#### Clasificación

Predice una categoría, por ejemplo `correcta/incorrecta` o `respondible/no respondible`.

Algoritmos disponibles:

- regresión logística;
- Random Forest Classifier;
- Extra Trees Classifier;
- Support Vector Classifier.

### Paso 3. Elegir el objetivo

- **Calificación:** numérica para regresión o discreta para clasificación;
- **No respondible:** categoría booleana;
- **Respuesta esperada:** clasificación de textos repetidos.

No conviene clasificar la respuesta esperada si casi cada fila tiene una respuesta diferente. Un clasificador necesita varias observaciones de cada clase.

### Paso 4. Elegir las características

- **Siete similitudes coseno:** opción ligera y fácil de interpretar;
- **Similitudes y textos con TF-IDF:** combina relaciones semánticas y palabras;
- **Solo textos:** utiliza pregunta, respuesta y párrafos;
- **Embeddings y similitudes:** usa vectores completos y similitudes;
- **Solo embeddings:** utiliza únicamente los vectores completos.

Las opciones con embeddings completos usan una muestra reproducible de hasta 1.000 registros para controlar el consumo de memoria.

### Paso 5. Reservar datos para evaluación

Si eliges `20%`, el programa separa aproximadamente:

```text
80% para aprender
20% para evaluar
```

El modelo no ve el 20% durante el ajuste. Así se obtiene una estimación más honesta de cómo funcionaría con registros nuevos. Usar 25% o 30% aumenta la evaluación, pero deja menos datos para aprender.

### Paso 6. Optimización opcional

Al activar **Optimizar hiperparámetros**, el programa compara distintas configuraciones mediante validación cruzada. Puede mejorar el resultado, pero tarda más.

Empieza sin optimización para comprobar que todo funciona. Actívala después para los experimentos finales.

### Paso 7. Entrenar y descargar

Pulsa **Entrenar y evaluar**. Al terminar puedes descargar:

- paquete ZIP del modelo;
- predicciones del conjunto de prueba en CSV;
- métricas y configuración en JSON.

Los archivos también se guardan en:

```text
datos/modelos/
```

## 13. Cómo leer las métricas

### Regresión

- **MAE:** error absoluto promedio. Si es `0.40`, las predicciones se alejan en promedio 0.40 unidades. Menor es mejor.
- **RMSE:** penaliza más los errores grandes. Menor es mejor.
- **R²:** indica cuánto explica el modelo. Cerca de `1` es mejor; `0` se parece a predecir el promedio; puede ser negativo.
- **Pearson:** correlación entre notas reales y predichas. Cerca de `1` indica que ambas tienden a subir juntas; `0` indica poca relación lineal; cerca de `-1` indica relación inversa.

Pearson alto no garantiza errores pequeños. Debe analizarse junto con MAE y RMSE.

### Clasificación

- **Accuracy:** proporción total de aciertos;
- **Balanced accuracy:** promedio del acierto por clase, útil cuando hay clases desbalanceadas;
- **F1 macro:** equilibrio entre precisión y cobertura, dando el mismo peso a cada clase;
- **Precisión macro:** cuántas predicciones de cada clase fueron correctas;
- **Recall macro:** cuántos casos reales de cada clase fueron encontrados.

No evalúes un modelo solo con una métrica. Revisa también las predicciones descargadas y la distribución de clases.

## 14. Pestaña “Explorar resultados”

El selector diferencia tres estados:

- **Original:** archivo guardado sin transformación;
- **Normalizada sin embeddings:** IDs y campos comunes, pero sin similitudes;
- **Vista procesada:** contiene referencias a embeddings y similitudes.

Puedes:

- buscar texto en todos los campos;
- buscar solo en pregunta, respuesta, contexto, párrafos o IDs;
- filtrar por similitud mínima;
- mostrar solo registros con calificación;
- cambiar la cantidad de filas por página;
- recorrer todas las páginas;
- abrir el detalle de una respuesta;
- descargar la base completa;
- eliminar una base con confirmación.

El límite de 50, 100 o 200 es la cantidad mostrada por página. No elimina registros ni limita la base completa. Usa **Siguiente**, **Anterior** o **Ir a página** para recorrerla.

## 15. Buscar desde terminal

Buscar una palabra o frase:

```powershell
.\.venv\Scripts\python.exe qa.py buscar "oil crisis" --dataset squad2_dev --limit 10
```

Buscar en preguntas:

```powershell
.\.venv\Scripts\python.exe qa.py buscar "capital" --field question --limit 20
```

Buscar por un ID exacto:

```powershell
.\.venv\Scripts\python.exe qa.py buscar --id "R-SQDV-8c8b03d045ed40"
```

El parámetro `--limit` indica cuántos resultados se muestran. No modifica los datos.

Cada búsqueda se puede guardar en la carpeta de resultados de búsquedas para conservar trazabilidad.

## 16. Archivos generados por cada base procesada

En `datos/preparados/<nombre_de_base>/` suelen aparecer:

- `vista_respuestas.jsonl`: información completa por respuesta;
- `vista_respuestas.csv`: versión tabular;
- archivos de entrenamiento y manifiestos según el flujo utilizado.

JSONL significa “JSON Lines”: cada línea es un objeto completo. Es resistente para bases grandes porque se lee fila por fila.

CSV es práctico para Excel y herramientas estadísticas. Si un texto contiene comas, el valor se guarda entre comillas. No se debe dividir manualmente la línea por coma; hay que abrirla con un lector CSV.

## 17. Cómo se conecta la interfaz con Python

Al ejecutar `qa.py servir`, Python inicia un servidor HTTP local. El navegador solicita la página y ejecuta el JavaScript de la interfaz.

Cuando pulsas un botón ocurre algo como esto:

```text
Botón del navegador
      ↓
Solicitud a /api/...
      ↓
app_interactiva.py
      ↓
normalizador, ChromaDB o scikit-learn
      ↓
Respuesta JSON
      ↓
La interfaz actualiza tablas, métricas o mensajes
```

Por eso cerrar la terminal detiene la aplicación aunque la pestaña del navegador siga abierta.

## 18. Repetir un proceso

### Volver a normalizar una base

Puedes ejecutar otra vez el mismo comando o usar la interfaz. Si el origen y sus claves no cambian, los IDs deterministas se conservan. La aplicación solicita confirmación si va a reemplazar una versión existente.

### Volver a calcular embeddings

El programa consulta ChromaDB y reutiliza los vectores existentes con el mismo modelo y dimensiones. Solo solicita los que faltan.

### Volver a entrenar

Puedes cambiar algoritmo, características, porcentaje de evaluación u optimización. Cada ejecución genera un artefacto de modelo nuevo.

## 19. Errores frecuentes

### “No está instalado ChromaDB”

Instala las dependencias con el mismo Python que inicia la aplicación:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### “Asigna pregunta y respuesta”

En el mapeo no se eligió una columna para alguno de esos dos roles. Selecciona ambas y revisa la vista de ejemplo.

### “No se encontró la vista procesada”

La base está original o normalizada, pero todavía no tiene características. Ejecuta **Preparar y normalizar** o `qa.py embeddings`.

### Error de autenticación de OpenAI

Comprueba que la clave exista, no tenga espacios extra, siga activa y que la ruta de `--api-key-file` sea correcta.

### El navegador no abre la aplicación

Comprueba que la terminal siga mostrando el servidor, usa exactamente el puerto indicado y prueba:

```text
http://127.0.0.1:8768
```

### El puerto está ocupado

Utiliza otro:

```powershell
.\.venv\Scripts\python.exe qa.py servir --port 8770
```

Después abre `http://127.0.0.1:8770`.

### La interfaz muestra la versión anterior

Detén el servidor, inícialo de nuevo y presiona `Ctrl+F5` en el navegador.

### El CSV se ve dividido incorrectamente

Confirma que el separador detectado corresponda al archivo. Los textos que contienen el separador deben estar entre comillas. Para una fuente personalizada también se puede fijar `delimiter` en su configuración.

### No aparecen algoritmos o bases para entrenar

Recarga la página con `Ctrl+F5`. Si no aparece una base, primero genera su vista procesada con embeddings y características.

## 20. Verificar que la instalación funciona

Ejecuta:

```powershell
.\.venv\Scripts\python.exe verificar.py
```

La verificación usa datos temporales y comprueba:

- CSV con distintos separadores;
- normalización básica;
- regresión y clasificación;
- cálculo de Pearson;
- exportación del modelo;
- inicio del servidor y respuesta HTTP.

Estas pruebas confirman el funcionamiento técnico. Sus métricas sintéticas no representan la calidad de un modelo entrenado con tus bases reales.

## 21. Flujo completo de ejemplo con SQuAD dev

### 1. Descargar y normalizar

```powershell
.\.venv\Scripts\python.exe qa.py normalizar --dataset squad2_dev --download
```

### 2. Probar tres respuestas con embeddings

```powershell
.\.venv\Scripts\python.exe qa.py embeddings --dataset squad2_dev --limit 3 --api-key-file "C:\ruta\KEY.txt"
```

### 3. Revisar el resultado

```powershell
.\.venv\Scripts\python.exe qa.py servir --port 8768 --api-key-file "C:\ruta\KEY.txt"
```

Abre `http://127.0.0.1:8768`, entra en **Explorar resultados** y selecciona `squad2_dev`.

### 4. Procesar toda la base

Detén el servidor si necesitas liberar recursos y ejecuta:

```powershell
.\.venv\Scripts\python.exe qa.py embeddings --dataset squad2_dev --api-key-file "C:\ruta\KEY.txt"
```

La base completa puede tardar y consumir API. Revisa antes el resultado de tres filas.

### 5. Entrenar

SQuAD no tiene una calificación humana numérica, por lo que regresión sobre `score` no es el ejemplo adecuado. Puedes experimentar con clasificación de `is_unanswerable`, reservar 20% para evaluación y comenzar con regresión logística y similitudes. Interpreta el resultado como un experimento de clasificación, no como un calificador automático.

## 22. Flujo recomendado para una base propia de calificaciones

Tu archivo ideal debería tener:

```text
id, pregunta, respuesta_estudiante, contexto, respuesta_correcta, calificacion
```

Proceso recomendado:

1. guarda una copia original;
2. normaliza asignando cada columna;
3. revisa el informe de calidad;
4. procesa una muestra pequeña con embeddings;
5. revisa preguntas, respuestas y similitudes;
6. procesa la base completa;
7. entrena una regresión para `calificacion`;
8. empieza con Ridge y siete similitudes;
9. reserva 20% para evaluación;
10. compara MAE, RMSE, R² y Pearson;
11. prueba Extra Trees o Random Forest;
12. activa optimización solo después de tener un flujo estable;
13. descarga el modelo, metadatos y predicciones;
14. documenta qué base, campos y configuración produjo cada resultado.

## 23. Buenas prácticas

- Conserva siempre el archivo original.
- No edites manualmente los IDs normalizados.
- Usa un ID de origen estable si tu archivo ya lo tiene.
- Revisa faltantes y duplicados antes de entrenar.
- Empieza con pocas filas para controlar tiempo y consumo de API.
- No uses la misma fila para entrenar y evaluar.
- Compara varias métricas.
- Guarda las predicciones del conjunto de prueba.
- No publiques claves API, datos privados ni `.venv`.
- Haz una copia de `datos/` con el servidor detenido antes de mover el proyecto.

## 24. Ayuda de todos los comandos

```powershell
.\.venv\Scripts\python.exe qa.py servir --help
.\.venv\Scripts\python.exe qa.py normalizar --help
.\.venv\Scripts\python.exe qa.py buscar --help
.\.venv\Scripts\python.exe qa.py embeddings --help
```

La regla práctica es sencilla: **añadir conserva**, **normalizar organiza**, **preparar calcula características**, **entrenar aprende** y **explorar permite revisar todo**.
