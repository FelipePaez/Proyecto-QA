# Resultado 1 — Especificación de fuentes y arquitectura

Proyecto QA · Pasantía · Documento de especificación

## Alcance

La aplicación recibe fuentes heterogéneas, las transforma a una estructura común de contexto, pregunta y respuesta (C-P-R) y conserva datos de origen. La salida se utiliza para calcular características y entrenar modelos. Los requisitos de intercambio externo se describen al final como contratos propuestos para las fases de servicios e integración.

## Inventario de fuentes

| Conjunto | Original y estructura | Contexto, pregunta y respuesta | Objetivo disponible |
|---|---|---|---|
| `squad2_train` | `squad2_train.json`, artículos → párrafos → preguntas → respuestas | Pasaje de Wikipedia, pregunta y una fila por respuesta de referencia. Las preguntas imposibles generan una fila con respuesta nula. | Texto de referencia y etiqueta de no respondible. Partición *train*. |
| `squad2_dev` | `squad2_dev.json`, misma estructura | Conserva las anotaciones múltiples como filas de la misma pregunta. | Texto de referencia y etiqueta de no respondible. Partición *dev*. |
| `cmu_qa_v1.2` | `cmu_qa_v1.2.tar.gz`, tablas TSV y documentos de artículos | Texto de artículo cuando está disponible y pares de pregunta/respuesta. | Respuesta de referencia. Dificultad del autor y del respondiente cuando está disponible. |
| `mohler_v1.0` | `mohler_short_answer_v1.0.tar.gz`, archivos de preguntas, respuestas y notas | Pregunta, respuesta de estudiante y referencia. | Nota humana de 0 a 5. |
| `mohler_v2.0` | `mohler_short_answer_v2.0.zip`, archivos indexados y notas | Pregunta, respuesta de estudiante y referencia. | Promedio normalizado a 0–5 según el adaptador. |
| `boolq_train` | `adicionales/boolq_train.jsonl`, objetos `passage`, `question`, `answer` | Pasaje, pregunta y respuesta booleana serializada como texto. | Respuesta verdadero/falso. Partición *train*. |
| `boolq_dev` | `adicionales/boolq_dev.jsonl`, misma estructura | Pasaje, pregunta y respuesta booleana serializada como texto. | Respuesta verdadero/falso. Partición de validación (*dev*). |
| `roars_2class` | `roars_dataset/ROARS.csv` y su diccionario. El adaptador genera la tabla de respuestas utilizables | Pasaje, pregunta y respuesta del estudiante. | Etiqueta humana binaria 0/1. |
| `roars_3class` | Mismo origen de ROARS | Mismas observaciones con otro esquema de anotación. | Etiqueta humana de tres clases 0/1/2. |
| `final_parametros_contextualizado_pruebas_coma` | CSV local bajo `originales/adicionales/`, identificado por el manifiesto | `contexto_chroma`, `pregunta` y `student_answer`, con `rid` de origen y `Gs` como referencia. | Nota numérica `score_me`. La escala no está declarada en la configuración. |

Las fuentes integradas se identifican con el catálogo `SOURCES` en el normalizador. Las configuraciones adicionales se encuentran en `normalizador/config_*.json`. Los nombres, huellas y conteos verificados quedan en la evidencia del Resultado 2. Las variantes de ROARS comparten fuente y observaciones. Las particiones y variantes se mantienen como vistas separadas para evitar confundirlas con corpus independientes.

## Diccionario del registro normalizado

| Campo | Tipo | Significado |
|---|---|---|
| `dataset` | texto | Nombre del conjunto al que pertenece el registro. |
| `context_id` | texto | ID determinista `C-…`. Referencia al contexto, incluso si el texto no está disponible. |
| `question_id` | texto | ID determinista `P-…`. Se deriva del contexto y la clave de pregunta de origen. Puede repetirse en varias respuestas. |
| `answer_id` | texto | ID único `R-…` para cada respuesta o fila explícitamente no respondible. |
| `paragraph_id` | texto o nulo | Referencia directa a un párrafo cuando el adaptador la provee. Los párrafos se relacionan también mediante `context_id`. |
| `score_id` | texto o nulo | ID `CAL-…` derivado de la respuesta. Existe cuando hay nota. |
| `context_text`, `context_kind` | texto o nulo, texto | Pasaje de origen y tipo de contexto. |
| `question_text`, `answer_text` | texto, texto o nulo | Enunciado y respuesta. Una respuesta nula requiere una marca de no respondible. |
| `reference_answer` | texto o nulo | Respuesta esperada según la fuente. Se conserva separada de la respuesta candidata. |
| `score`, `score_scale` | número finito o nulo, texto o nulo | Nota o código humano y escala declarada por la fuente. Su significado depende del conjunto. |
| `is_unanswerable` | booleano | Indica que la fuente marca explícitamente el caso como no respondible. |
| `difficulty_questioner`, `difficulty_answerer` | texto o nulo | Dificultad declarada por cada rol en las fuentes que la publican. |
| `source_file`, `source_url` | texto | Archivo o ruta usada por el adaptador y URL cuando se conoce. |
| `source_record_id`, `source_answer_id` | texto | Identificadores que permiten ubicar el registro y la respuesta en el origen. |

`contextos.jsonl` contiene una fila por contexto. `parrafos.jsonl` usa `paragraph_id`, `context_id`, `paragraph_index` y `paragraph_text`, además del conjunto y la procedencia. El índice empieza en cero. La relación es **un contexto → varias preguntas → varias respuestas**. Cada respuesta tiene como máximo una calificación en el esquema actual.

## Arquitectura y requisitos

```mermaid
flowchart LR
    O[Originales y configuración] --> N[Normalizador Python]
    UI[Interfaz local y CLI] --> N
    N --> D[JSONL, CSV y manifiesto de versiones]
    D --> F[Preparación de características]
    F --> C[ChromaDB para embeddings]
    F --> M[Entrenamiento y artefactos del modelo]
    M -. publicación prevista .-> A[API de calificación]
    W[Web externa, LMS y EGD] -. integración prevista .-> A
```

| Tipo | Requisito y criterio de verificación |
|---|---|
| Funcional | Importar JSON y CSV con mapeo configurable. Exportar una fila por respuesta en JSONL y CSV con IDs y procedencia. |
| Funcional | Preservar objetivos de la fuente y distinguir notas, referencias y etiquetas. Mantener sin nota los datos sin anotación humana. |
| Funcional | Permitir a la web consultar versiones publicadas y solicitar una calificación con una versión seleccionada. La salida debe incluir resultado, escala cuando aplique e ID de solicitud. |
| Trazabilidad | Usar huellas SHA-256 para relacionar fuentes, configuración y archivos generados. Una referencia de contexto debe resolverse en el conjunto correspondiente. |
| Portabilidad | Ejecutar el procesamiento desde la terminal y producir JSONL UTF-8 y CSV UTF-8 con BOM. La instalación se describe en el README del proyecto. |
| Interoperabilidad | Definir cargas JSON y conservar identificadores del LMS y del EGD. Pruebas reales en las fases de integración correspondientes. |
| Privacidad | Limitar el intercambio a texto e identificadores autorizados. Mantener las credenciales y las respuestas de estudiantes fuera del material de entrega. |

## Contrato inicial para integración

| Consumidor | Aporta | Recibe |
|---|---|---|
| Web externa | `model_id`, `model_version`, pregunta, respuesta y contexto cuando el modelo lo exige. | Catálogo de modelos, resultado y `request_id`. |
| LMS | `platform_record_id`, pregunta o interacción, respuesta y contexto disponible. | Calificación y escala cuando corresponda, o estado de error asociado a `request_id`. |
| EGD | `platform_record_id`, tipo de evento, texto o traza y contexto permitido. | Resultado del servicio solicitado y `request_id`. |

**Estado de acceso.** En el material y el entorno revisados no se acreditaron URL de pruebas, credenciales ni datos autorizados para el LMS o el EGD. El diseño de integración queda especificado. La confirmación de acceso y las pruebas reales corresponden al Resultado 4.
