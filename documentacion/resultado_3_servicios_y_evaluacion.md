# Resultado 3 — Servicios de lenguaje y evaluación de modelos

## Qué quedó implementado

- **Entrenamiento reproducible.** Cada corrida registra la huella de la vista usada, configuración, columnas, estimador, versiones de librerías y particiones con IDs de respuesta. El ajuste y la prueba interna se separan por pregunta. La optimización también agrupa preguntas cuando está activada. El paquete ZIP incluye el modelo, el manifiesto, las particiones y las predicciones internas.
- **Actividad 8 · Evaluación independiente.** Desde **Entrenar modelos → Modelos guardados** se selecciona una versión y otra vista etiquetada. El evaluador aplica el modelo guardado sin reajustarlo, verifica escala, clases y embeddings, y excluye preguntas que aparecen en la fuente de entrenamiento. Conserva métricas, línea base y dos CSV, uno de predicciones por ID y otro de filas excluidas con su motivo. En **Probar una pregunta nueva** se puede solicitar una predicción individual del modelo seleccionado sin publicarlo. Si la pregunta coincide con la fuente de entrenamiento, la prueba individual pide otra. El resultado incluye la versión, un ID de solicitud y la evidencia disponible. Esta prueba individual no incorpora etiquetas ni modifica las métricas. La comprobación de coincidencias puede dejar pasar paráfrasis o solapamientos solo de contexto.
- **Actividad 9 · Comparar regresores.** El catálogo muestra juntos los modelos evaluados con la misma vista, escala y muestra efectiva. La huella de la muestra combina IDs de respuesta y calificaciones reales para evitar comparaciones entre filas diferentes después de las exclusiones. La tabla muestra MAE, RMSE, R² y Pearson cuando están definidos.
- **Actividad 10 · Clasificación con datos reales.** La evaluación de BoolQ muestra accuracy, precisión, recall y F1 macro, precisión, recall, F1 y cantidad por clase, matriz de confusión y un CSV con ID de respuesta, clase real, clase predicha y acierto.
- **Publicación.** Tras una evaluación externa, una persona puede aprobar, publicar o retirar una versión en el catálogo. Las transiciones quedan registradas. Los modelos anteriores al versionado siguen visibles y descargables. Para evaluarlos y publicarlos con este flujo se requiere reentrenarlos y registrar sus particiones.
- **Predicción.** El servicio usa el esquema de características del modelo y la misma función para las siete similitudes coseno usada al preparar vistas. Recupera vectores de ChromaDB y, cuando faltan, usa la clave configurada para generar embeddings compatibles. Devuelve las señales utilizadas y los pasajes cercanos disponibles como apoyo para revisar la salida. Las señales no son atribuciones causales. Las solicitudes guardan ID, modelo, versión, huella de entrenamiento y resultado, sin almacenar los textos recibidos en el registro.
- **Sentimientos.** El servicio local aplica un léxico en español o inglés y reglas de negación. Devuelve polaridad, puntuación heurística y términos detectados. Se verificó con ejemplos redactados para la prueba funcional, incluyendo negaciones, textos neutros y casos ambiguos.

## Resultados con datos reales

Para la regresión se ajustaron Ridge y Random Forest en **Mohler v1.0** y se aplicaron al mismo subconjunto de **Mohler v2.0**. Las versiones comparten parte del contenido y describen notas de 0 a 5 con distinta agregación. Se excluyeron **630 respuestas** de v2.0 cuyas preguntas ya estaban en la fuente de entrenamiento, por lo que se evaluaron **1.643 respuestas** por modelo. La línea base predice la media de las notas del ajuste.

| Modelo de regresión | MAE ↓ | RMSE ↓ | R² ↑ | Pearson ↑ | MAE de la línea base ↓ |
|---|---:|---:|---:|---:|---:|
| Ridge | 1,001 | 1,140 | −0,164 | 0,230 | 0,904 |
| Random Forest | 1,040 | 1,253 | −0,406 | 0,114 | 0,904 |

Ridge tuvo el menor error entre los dos regresores ajustados. Ambos quedaron por debajo de la línea base en MAE y se conservaron como **evaluados** para análisis posterior.

Para la clasificación, se ajustó una regresión logística en **BoolQ train** y se evaluó en **BoolQ dev**. Se excluyó una coincidencia de pregunta y quedaron **3.269 registros**. El modelo obtuvo **F1 macro de 0,640** frente a **0,383** de la clase mayoritaria. La **exactitud fue 65,2 %**, la precisión macro fue 0,639 y el recall macro fue 0,646. El objetivo devuelve una de las dos clases de respuesta de BoolQ. La matriz de confusión está disponible en la evidencia y en el catálogo.

| Clase | Precisión | Recall | F1 | Respuestas |
|---|---:|---:|---:|---:|
| `False` | 0,534 | 0,622 | 0,575 | 1.236 |
| `True` | 0,745 | 0,669 | 0,705 | 2.033 |

Para sentimientos hubo **9 coincidencias de 12** con la etiqueta esperada de los ejemplos de verificación. Los errores incluyen expresiones positivas implícitas y sarcasmo. Este conjunto pequeño comprueba el funcionamiento del servicio y deja pendiente medir desempeño con un corpus educativo independiente.

## Uso en la aplicación

1. Inicia `python qa.py servir --port 8768` desde la raíz del proyecto.
2. Abre **Entrenar modelos** y ajusta un modelo sobre una vista con objetivos reales.
3. En **Modelos guardados**, selecciona el modelo y una base compatible. Pulsa **Evaluar sin reentrenar**.
4. Abre el informe para comparar sus métricas con la línea base y descargar las predicciones.
5. En **Comparación de regresores**, revisa los modelos agrupados por muestra común. Para una prueba individual, selecciona una versión y usa **Probar una pregunta nueva**. Completa los campos que solicita el modelo y pulsa **Obtener predicción**.
6. Si la evaluación respalda el uso previsto, pulsa **Aprobar modelo** y luego **Publicar modelo**. El catálogo de la API lista las versiones publicadas. **Retirar modelo** lo quita del catálogo e impide nuevas predicciones.

## Contrato de servicio local

| Ruta | Función |
|---|---|
| `GET /api/v1/models` | Lista versiones publicadas, su objetivo y sus campos requeridos. |
| `POST /api/v1/predict` | Recibe `model_id`, `model_version`, `question` y, según el catálogo, `answer` y `context`. Devuelve `prediction`, `score_scale`, `request_id` y evidencia disponible. |
| `POST /api/v1/sentiment` | Recibe `text` y `language` (`es` o `en`). Devuelve etiqueta, términos detectados, puntuación y versión del servicio. |

Para la API local con autorización, define `QA_SERVICE_TOKEN` antes de iniciar y envía `Authorization: Bearer <token>`. `--service-origin` autoriza orígenes concretos para peticiones desde navegador y requiere el token. Para una futura web desplegada, conserva el token en su servidor y expón por el proxy solamente las rutas `/api/v1` necesarias. El explorador continúa escuchando en `127.0.0.1`.

Ejemplo de consulta local sin token configurado:

```powershell
Invoke-RestMethod http://127.0.0.1:8768/api/v1/models
Invoke-RestMethod http://127.0.0.1:8768/api/v1/sentiment -Method Post `
  -ContentType 'application/json' -Body '{"text":"El ejemplo fue claro y útil.","language":"es"}'
```

## Evidencia y reproducción

- [Evidencia de las corridas](evidencia_resultado_3.json), con versiones, huellas, métricas, línea base y los casos de sentimiento.
- `python verificar.py` comprueba el ciclo de aprobación y retiro, la trazabilidad de predicción, el rechazo de una copia del dataset como evaluación y los endpoints con token y CORS. La publicación de prueba se hace con artefactos temporales.
- Se comprobó con los vectores locales que la inferencia recupera la similitud pregunta-respuesta de una fila de Mohler y el mismo párrafo cercano a la pregunta en una fila de BoolQ.
- `python verificar_resultado_3.py --report documentacion/evidencia_resultado_3.json` vuelve a entrenar los tres modelos usando las vistas completas presentes en este equipo. Cada ejecución genera nuevos IDs de modelo y nuevos informes locales bajo `app/resultados/modelos_entrenados/`.

La conexión con la web externa, el LMS y el EGD, el piloto en otro equipo y las pruebas de rendimiento corresponden al Resultado 4.
