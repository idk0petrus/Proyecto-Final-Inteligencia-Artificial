# Pruebas realizadas

Estas son corridas reales hechas sobre el conjunto de datos incluido. El entorno disponible para esta verificación no tenía GPU: Python 3.13, TensorFlow 2.20.0 en CPU. Por eso son resultados preliminares y no deben describirse como experimentos ejecutados en GPU.

## Integridad del flujo

- Compilación sintáctica de los cinco archivos Python: correcta.
- Notebook `.ipynb`: JSON válido.
- Las 472 imágenes incluidas corresponden a rutas existentes en `metadata.csv`.
- La separación normal de pintor y técnica pasó las verificaciones de grupos y clases.
- E7 se comprobó por separado: artistas sin identificar se excluyen y los grupos de artista no se comparten entre train, validación y test.
- Los dos scripts de entrenamiento completaron una corrida de humo con MobileNetV2, una época de cabeza y una de ajuste fino.
- Los dos scripts de galería generaron CSV, galerías y matriz de confusión para técnica.
- `05_aprendizaje_no_supervisado.py` ejecutó extracción de embeddings y K-Means sobre 468 imágenes; produjo asignaciones, tabla cruzada, métricas, modelo serializado y mapa PCA.
- También terminaron las corridas de comparación E1 y E3 para las dos tareas, con parada temprana cuando no mejoró la validación.

## Resultados E1 y E3 de referencia

| Tarea | Experimento | Prueba | Top-1 | Top-3 | Macro-F1 | Exactitud balanceada | Baseline mayoritario |
|---|---|---:|---:|---:|---:|---:|---:|
| Pintor | E1 CNN desde cero | 21 | 0.095 | 0.286 | 0.051 | 0.075 | 0.190 |
| Pintor | E3 MobileNetV2 + ajuste fino | 21 | 0.429 | 0.810 | 0.264 | 0.325 | 0.190 |
| Técnica | E1 CNN desde cero | 78 | 0.090 | 0.936 | 0.126 | 0.318 | 0.744 |
| Técnica | E3 MobileNetV2 + ajuste fino | 78 | 0.859 | 1.000 | 0.584 | 0.536 | 0.744 |

Parámetros: semilla 42; E1 con un máximo de 10 épocas y parada temprana; E3 con un máximo de 10 épocas para cada fase. Lotes: 8 en pintor, 8 para E1 de técnica y 16 para E3 de técnica.

## Cómo interpretar estos valores

E3 superó a E1 en top-1 en ambas tareas y sobrepasó el baseline mayoritario en esta muestra. En técnica, el top-1 de E3 es alto pero la exactitud balanceada y macro-F1 son menores, señal de que el desequilibrio entre clases sigue importando. La prueba de pintor contiene solo 21 obras y la de técnica 78; los resultados pueden variar bastante con otra partición o con más datos.

La versión de datos probada contiene diez pintores y cuatro técnicas (óleo, acuarela, temple y pastel). No hay datos suficientes para acrílico. No se rellenaron los resultados de E2, E4, E5, E6 o E7; se deben ejecutar si se incluyen en la comparación final. Si la orientación del curso o el profesor exige GPU, vuelve a ejecutar las configuraciones en Colab con T4 y reemplaza los resultados por esos valores, guardando la configuración y los CSV producidos.

## Checkpoints reales para la aplicación

Se entrenaron después dos corridas adicionales MobileNetV2 para que Atelier IA pueda predecir imágenes nuevas. Son modelos de aplicación, distintos de los checkpoints E3 históricos de arriba. Ejecución real en CPU, TensorFlow 2.20.0, semilla 42, lote 8, hasta 6 épocas de cabeza y 5 de ajuste fino. Ambos checkpoints finales están guardados en `salidas/modelo_app_pintor_cpu/modelo_final.keras` y `salidas/modelo_app_tecnica_cpu/modelo_final.keras`; sus clases, configuración, predicciones y métricas están en las mismas carpetas.

| Corrida de aplicación | Tarea | N test | Top-1 | Top-3 | Macro-F1 | Balanceada | Baseline |
|---|---|---:|---:|---:|---:|---:|---:|
| modelo_app_pintor_cpu | Pintor | 21 | 0.429 | 0.714 | 0.264 | 0.325 | 0.190 |
| modelo_app_tecnica_cpu | Técnica | 78 | 0.897 | 1.000 | 0.658 | 0.632 | 0.744 |

El endpoint local `/api/predict` se verificó enviando una imagen JPG del dataset: devolvió respuesta válida Top-3 para ambas tareas. Los modelos también se cargaron al iniciar `web_app.py`. Las cifras de aplicación son nuevas corridas y no deben sustituir ni mezclarse con la tabla comparativa E1/E3 histórica.

## Experimento no supervisado

El script `05_aprendizaje_no_supervisado.py` se ejecutó sobre 468 imágenes. El extractor MobileNetV2 congelado produjo embeddings de 1280 dimensiones. K-Means probó k entre 2 y 8; el silhouette más alto fue k=3 y 0.0516. Como auditoría posterior, ARI frente a etiquetas de técnica fue 0.2097 y NMI 0.2226. Estos valores indican alineación modesta; no son exactitud ni predicciones de clase. Se guardaron `asignaciones_clusters.csv`, `cruce_clusters_tecnica.csv`, `metricas.json`, `mapa_clusters_pca.png` y `kmeans_model.joblib` en `salidas/no_supervisado_tecnica/`.
