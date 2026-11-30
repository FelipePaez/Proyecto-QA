# Resultado 2 — Procesamiento, consolidación y validación de datos

Proyecto QA · Pasantía · Evidencia del proceso de normalización

## Flujo entregado

1. **Ingestión.** El normalizador lee JSON, JSONL, CSV o TSV. Para archivos propios se seleccionan los campos del original mediante configuración JSON o desde la vista de importación. Los adaptadores integrados leen la estructura particular de cada corpus.
2. **Normalización.** El proceso limpia los campos de texto, convierte notas a números, aplica reglas de faltantes y registra los casos que requieren atención. La vista de calidad y el normalizador de archivos propios usan la misma lógica.
3. **Consolidación.** Cada respuesta válida se escribe con sus identificadores de contexto, pregunta y respuesta. Cuando hay una nota, se genera su `score_id`. Se exportan las tablas consolidadas y un JSONL y un CSV por conjunto. Los contextos y párrafos quedan relacionados por `context_id`.
4. **Versionado.** `manifest.json` asocia a cada conjunto regenerado las huellas SHA-256 de las fuentes, el mapeo aplicado, la versión del esquema, las huellas del código y de los archivos de salida, y el conteo por base. Las fuentes adicionales identifican su archivo de entrada. ROARS identifica además su tabla intermedia y su preparador.

## Reglas de calidad

| Caso | Decisión aplicada |
|---|---|
| Texto con HTML habitual | Quitar las etiquetas de formato, conservar los límites de bloques y saltos, decodificar entidades y descartar el contenido de `script` y `style`. Los símbolos escapados que expresan texto, como `&lt;`, se conservan como caracteres. |
| Pregunta vacía después de limpiar | Excluir el registro y contabilizarlo en el informe. |
| Respuesta vacía | Excluir el registro cuando no hay respuesta utilizable. Si la fuente lo marca explícitamente como no respondible, conservarlo con respuesta nula. Una lista parcialmente vacía con pregunta respondible se reporta como error. |
| Contexto, referencia o calificación faltante | Preservar `null` en JSONL y celda vacía en CSV. No se inventan notas, referencias ni pasajes. La política de imputación consiste en conservar el faltante cuando no existe un valor verificable. |
| Calificación informada | Interpretar punto o coma decimal. Detener el proceso si no es posible convertirla a un número finito e indicar el registro. |
| Duplicado comprobado | Conservar la primera copia exacta cuando se configuró un ID de origen y coinciden el registro original y los valores mapeados. Conservar y señalar repeticiones con identidad diferente o que no se puedan confirmar como duplicados. |
| Registro con estructura incompatible | Excluir registros tabulares con columnas faltantes o adicionales y elementos JSON que no sean objetos. Si hay corrupción del archivo que impide parsearlo, detener el proceso y reportar el error. |
| Diferencias entre adaptadores | Los corpus integrados conservan su semántica de origen. En ROARS se filtran las observaciones sin pregunta o respuesta antes del mapeo. SQuAD conserva las anotaciones múltiples y los casos no respondibles. |

En el informe de calidad, **registros utilizables** cuenta candidatos con pregunta y respuesta o marca de no respondible. **Respuestas que se crearían** descuenta duplicados y refleja la expansión de las listas de respuestas. El detalle es una muestra de los hallazgos y las cifras resumen abarcan toda la entrada analizada.

## Evidencia y reproducción

La evidencia consolidada está en [evidencia_resultado_2.json](evidencia_resultado_2.json). Enumera cada base regenerada, sus huellas, sus archivos de salida y los conteos observados. Se verificó la integridad de los archivos frente a los manifiestos y se ejecutó `python verificar.py` con casos controlados de HTML, duplicados, nulos, corrupción, calificaciones, encabezados CSV y repetibilidad.

La corrida completa produjo **180.310 registros en 10 conjuntos**. Cada variante de ROARS conservó 981 observaciones después de filtrar 87 filas de la fuente compartida. La base parametrizada generó 2.207 registros, de los cuales 2.206 tienen calificación. La nota faltante se conservó nula. Los casos controlados confirmaron la eliminación de duplicados exactos y el rechazo de calificaciones no finitas.

Para reproducir la corrida desde la raíz del proyecto en PowerShell, con los originales disponibles localmente:

```powershell
$audit = Join-Path ([IO.Path]::GetTempPath()) ('qa-entrega-' + [guid]::NewGuid().ToString('N'))
python qa.py normalizar --dataset all --no-download --output-dir "$audit/all" --work-dir "$audit/trabajo"
foreach ($split in @('train', 'dev')) {
    python qa.py normalizar --dataset "boolq_$split" --no-download `
        --input "normalizador/originales/adicionales/boolq_$split.jsonl" `
        --config "normalizador/config_boolq_$split.json" --output-dir "$audit/boolq_$split"
}
$base = 'final_parametros_contextualizado_pruebas_coma'
python qa.py normalizar --dataset $base --no-download `
    --input "normalizador/originales/adicionales/${base}_75da21fa2dab.csv" `
    --config "normalizador/config_$base.json" --output-dir "$audit/$base"
python normalizador/auditar_entrega.py `
    --manifests "$audit/all/manifest.json" "$audit/boolq_train/manifest.json" `
        "$audit/boolq_dev/manifest.json" "$audit/$base/manifest.json" `
    --views app/resultados/prueba_parametrizada/vista_respuestas.jsonl `
        "app/resultados/${base}_75da21fa2dab/vista_respuestas.jsonl" `
    --report "$audit/evidencia_resultado_2.json"
python verificar.py
```

`--dataset all` procesa las siete bases con adaptador integrado. BoolQ y el CSV parametrizado se agregan mediante sus configuraciones. El versionado identifica insumos y transformación. La huella de una exportación verifica los bytes de esa corrida y puede variar entre equipos cuando el registro contiene una ruta absoluta de origen.

### Solapamiento entre las vistas parametrizadas

Se comparó el multiconjunto de **pregunta, respuesta candidata, referencia y calificación** de ambas vistas. Las **2.207 filas de cada una coincidieron** bajo esos campos, incluidas sus multiplicidades. Esta comprobación no compara contexto, embeddings ni demás características. Para evaluación, las dos vistas no deben asignarse como conjuntos independientes.

La corrida de cierre se hizo con los originales completos disponibles en un directorio temporal. Los resultados de producción y los artefactos ya vinculados a modelos se conservaron, y los manifiestos versionados quedan disponibles al regenerar una base con el código actualizado.
