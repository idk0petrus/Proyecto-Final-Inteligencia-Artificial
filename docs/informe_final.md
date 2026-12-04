# Clasificación de pintores y técnicas pictóricas mediante redes neuronales

**Estudiante:** Pedro Antonio Palacios González  
**Asignatura:** Inteligencia Artificial  
**Institución:** Universidad de Pinar del Río  
**Fecha:** diciembre de 2026  
**Proyecto:** experimento reproducible de clasificación de imágenes, más interfaz web local de exploración.

---

## Resumen

Este proyecto estudia la clasificación automática de obras pictóricas en dos tareas supervisadas e incorpora una exploración no supervisada de grupos visuales. Se utiliza una copia de obras de dominio público obtenida desde la API del Art Institute of Chicago. Se comparan una CNN entrenada desde cero (E1) y MobileNetV2 con transferencia de aprendizaje y ajuste fino (E3); además, K-Means agrupa embeddings visuales sin usar etiquetas durante el ajuste. Las ejecuciones documentadas se realizaron en CPU.

MobileNetV2 alcanzó top-1 de 0.429 para pintor y 0.859 para técnica en los conjuntos de prueba respectivos. Los resultados son prometedores en la muestra, pero no bastan para afirmar un desempeño general: la prueba de pintor contiene 21 imágenes, la técnica está fuertemente desbalanceada y ninguna de las cuatro obras de pastel del test fue reconocida por E3 como pastel. No hubo suficientes ejemplos de acrílico.

Se incluye una interfaz web local con paneles de dataset, comparación de experimentos, metodología, documentación del método y vista previa de imágenes. La interfaz ejecuta inferencia sobre imágenes nuevas con los checkpoints de MobileNetV2 incluidos. La predicción es una sugerencia experimental, no una validación histórica.

## 1. Problemática y necesidad

Las colecciones digitales contienen numerosas obras y no siempre resulta sencillo explorar sus registros cuando el usuario desconoce la autoría o el medio pictórico. La catalogación experta es esencial, pero una herramienta experimental de clasificación puede ayudar a organizar la consulta y proponer etiquetas iniciales.

La necesidad abordada consiste en estudiar si los patrones visuales aprendidos de obras etiquetadas permiten sugerir pintor y técnica. El modelo no sustituye a curadores ni historiadores del arte. Tampoco autentica una obra, detecta falsificaciones ni determina procedencia.

### Objetivo general

Comparar dos enfoques de aprendizaje profundo para clasificar imágenes de obras por pintor y por técnica, analizar métricas y errores, documentar limitaciones y presentar los resultados mediante una interfaz local comprensible.

### Objetivos específicos

1. Preparar una copia reproducible de imágenes y metadata del Art Institute of Chicago.
2. Formular dos tareas independientes de clasificación multiclase supervisada.
3. Comparar una CNN base con MobileNetV2 de transferencia de aprendizaje.
4. Evaluar con particiones separadas y métricas adecuadas al desbalance.
5. Revisar predicciones y clases débiles, y comunicar los resultados sin exagerarlos.
6. Facilitar la exploración del proyecto mediante un sitio web local que no falsee la inferencia.

## 2. Dataset y preparación

### 2.1 Fuente

Los datos se obtuvieron de la API pública del Art Institute of Chicago. El proceso filtra registros de dominio público y requiere identificador de imagen. Se almacenan imágenes y un archivo de metadata para relacionar cada imagen con los campos de la obra, incluido el medio descrito por el museo.

La copia de trabajo contiene **472 imágenes JPG**, **151 registros con etiqueta de pintor** y **468 registros con etiqueta de técnica**. Para el problema de pintor se seleccionaron diez clases principales con un mínimo de ejemplos, dando **125 imágenes** para esa tarea. Las técnicas disponibles fueron óleo, acuarela, temple y pastel. No hubo datos suficientes de acrílico.

| Técnica | Imágenes |
|---|---:|
| Óleo | 340 |
| Acuarela | 71 |
| Temple | 31 |
| Pastel | 26 |

La distribución está muy desbalanceada. En pintor también hay pocas imágenes por clase, y la partición de prueba es reducida.

### 2.2 Etiquetado y preprocesamiento

La técnica se asigna con reglas de texto sobre `medium_display`: términos como `oil`, `watercolor/watercolour`, `gouache`, `tempera`, `distemper` o `pastel` se vinculan a las clases correspondientes. Se excluyen medios mixtos y registros no pertinentes para las cuatro clases objetivo. Esta etiqueta es una aproximación basada en la metadata; no es una nueva verificación material de cada obra.

Las imágenes permanecen en color RGB. La entrada de red se prepara a 224 × 224 píxeles preservando la relación de aspecto mediante relleno, sin estirar la pintura. Se emplea aumento leve durante entrenamiento; no se modifica el color, pues puede ser una característica visual importante.

### 2.3 Separación de datos

Los grupos se separan por obra para evitar que una misma obra quede en entrenamiento y prueba. Los tamaños usados en las corridas:

| Tarea | Entrenamiento | Validación | Prueba |
|---|---:|---:|---:|
| Pintor | 84 | 20 | 21 |
| Técnica | 325 | 65 | 78 |

Entrenamiento ajusta los pesos; validación ayuda a elegir cuándo detener el aprendizaje; prueba se reserva para la evaluación final. No se debe reutilizar el conjunto de prueba para ajustar repetidamente el modelo.

## 3. Formulación y método

### 3.1 Tipo de problema

Es **aprendizaje supervisado multiclase**. Cada ejemplo incluye una imagen y una etiqueta conocida. Se aprenden dos funciones independientes:

- imagen → clase de pintor;
- imagen → clase de técnica.

Los dos predictores se entrenan y evalúan por separado. No se utiliza la salida de autoría para obtener la técnica.

### 3.2 Modelos comparados

**E1 — CNN desde cero.** Red convolucional de referencia que aprende sus filtros usando la muestra del proyecto. Usa convoluciones, normalización, activación ReLU, max-pooling, agrupación global y una salida softmax. Su ventaja es ser una referencia clara; su desventaja es que requiere suficientes datos para aprender características visuales generales.

**E3 — MobileNetV2 con transferencia de aprendizaje.** Se reutilizan pesos preentrenados, se reemplaza la cabeza clasificadora y se entrena en dos fases. Primero se congela la base y se ajusta la cabeza; después se descongelan capas finales para ajuste fino con menor tasa de aprendizaje. Las capas Batch Normalization se mantienen congeladas. La transferencia aprovecha características visuales ya aprendidas, pero aún puede sobreajustar o apoyarse en correlaciones espurias.

### 3.3 Entrenamiento

El código utiliza entropía cruzada dispersa para las clases, optimizador Adam, ponderación de clases suavizada para contrarrestar el desbalance, dropout, aumento de datos, parada temprana y reducción de tasa de aprendizaje si la validación deja de mejorar. Se fija semilla 42. Las imágenes se procesan por lotes; las corridas registradas usaron lotes pequeños para ajustarse a CPU.

### Algoritmos y tipo de aprendizaje

El proyecto implementa **dos paradigmas de aprendizaje distintos**. El principal es supervisado: E1 (CNN desde cero) y E3 (MobileNetV2 preentrenada) clasifican imágenes con etiquetas conocidas. E3 usa transferencia de aprendizaje y ajuste fino, que son estrategias dentro del aprendizaje supervisado, no un tercer paradigma. Como segundo tipo, el experimento adicional de agrupamiento aplica aprendizaje no supervisado mediante K-Means para explorar grupos visuales sin usar las etiquetas durante el ajuste.

Durante la clasificación supervisada se minimiza entropía cruzada dispersa con Adam y retropropagación del gradiente. Los pesos de clase, dropout, transformaciones de entrenamiento y early stopping ayudan a controlar desbalance y sobreajuste. La capa softmax entrega probabilidades por clase.

### Experimento de aprendizaje no supervisado

El script `05_aprendizaje_no_supervisado.py` extrae vectores de características con una MobileNetV2 congelada preentrenada en ImageNet y aplica K-Means a las 468 imágenes con etiqueta de técnica. **No entrega esas etiquetas a K-Means**: las usa únicamente después del agrupamiento para una auditoría comparativa. La cantidad de clusters se escoge buscando el mayor silhouette entre k=2 y k=8; el mejor valor fue k=3.

El clustering obtuvo silhouette **0.0516**, un valor bajo que sugiere separación débil de los grupos en este espacio de características. La comparación post hoc con la técnica anotada dio ARI **0.2097** y NMI **0.2226**, alineación modesta. Esos valores no son exactitud de clasificación; los clusters son IDs arbitrarios y no equivalen automáticamente a óleo, acuarela, temple o pastel. Se incluyó el experimento porque permite explorar estructura visual cuando las etiquetas son incompletas y contrastar qué información aporta el aprendizaje supervisado. El resultado negativo/modesto también es útil: muestra que los rasgos genéricos no separan limpiamente las técnicas en esta muestra.

### Estructuras de datos utilizadas

El código sí utiliza estructuras de datos concretas, principalmente las bibliotecas estándar de Python, Pandas, NumPy y TensorFlow:

| Estructura | Uso concreto |
|---|---|
| `DataFrame` de Pandas | Metadata tabular, etiquetas, rutas y columnas `train/val/test`; predicciones y reportes. |
| Diccionarios (`dict`) | Parámetros/configuración, mapeo clase→índice, métricas por tarea, particiones por nombre y respuestas JSON. |
| Listas (`list`) | Nombres ordenados de clases, rutas, resultados top-k y capas/etapas del entrenamiento. |
| Conjuntos (`set`) | Comprobar clases/grupos presentes y detectar intersección/fuga de obras entre particiones. |
| Arrays de NumPy | Etiquetas numéricas, probabilidades, matrices de confusión y cálculos de métricas. |
| `tf.data.Dataset` y tensores | Flujo de lectura de rutas, decodificación, redimensionado, lotes y entrada numérica al modelo. |
| Modelo funcional de Keras | Grafo de capas convolucionales/preentrenadas y cabeza softmax que transforma píxeles en probabilidades. |
| K-Means de scikit-learn y modelo `joblib` | Centroides y asignación de cluster para el aprendizaje no supervisado; el estimador ajustado se serializa para reproducibilidad. |
| Archivos CSV, JSON, JPG y `.keras` | Persistencia de metadata, configuración, métricas, imágenes y pesos/modelos entrenados. |

Son estructuras usadas por el programa; no se programó desde cero una lista enlazada, árbol binario, tabla hash propia ni cola de búsqueda. Las capas de una CNN forman un grafo computacional dentro de Keras, pero este proyecto no construye manualmente una estructura de búsqueda de AIMA.

## 4. Experimentos y resultados

Las pruebas reportadas se ejecutaron en CPU, Python 3.13 y TensorFlow 2.20.0. En ese entorno no se detectó GPU. E1 se configuró con máximo de diez épocas y terminó por parada temprana en siete épocas para pintor y cinco para técnica. E3 tuvo hasta diez épocas por fase: pintor completó diez y diez; técnica se detuvo a nueve y siete. Tamaño de lote 8, excepto E3 técnica con lote 16.

| Tarea | Modelo | N test | Top-1 | Top-3 | Macro-F1 | Exactitud balanceada | Baseline mayoritario |
|---|---|---:|---:|---:|---:|---:|---:|
| Pintor | E1 · CNN desde cero | 21 | 0.0952 | 0.2857 | 0.0511 | 0.0750 | 0.1905 |
| Pintor | E3 · MobileNetV2 ajustada | 21 | 0.4286 | 0.8095 | 0.2643 | 0.3250 | 0.1905 |
| Técnica | E1 · CNN desde cero | 78 | 0.0897 | 0.9359 | 0.1256 | 0.3182 | 0.7436 |
| Técnica | E3 · MobileNetV2 ajustada | 78 | 0.8590 | 1.0000 | 0.5843 | 0.5364 | 0.7436 |

### 4.1 Interpretación

- E3 supera E1 en top-1 para ambas tareas, coherente con el beneficio potencial de la transferencia de aprendizaje en conjuntos limitados.
- En pintor, E3 supera el baseline mayoritario de 0.1905, pero solo hay 21 imágenes de test. Las métricas por clase son inestables y no justifican generalización amplia.
- En técnica, top-1 de 0.859 supera el baseline 0.7436. Sin embargo, macro-F1 de 0.5843 y exactitud balanceada de 0.5364 reflejan la desigualdad entre clases.
- En la matriz de confusión de E3 técnica, las 58 obras de óleo se clasificaron correctamente y ninguna de las cuatro obras de pastel fue reconocida como pastel.
- E1 técnica tiene top-3 0.9359 pero top-1 0.0897. Con cuatro categorías, top-3 puede ser poco exigente y no debe presentarse aislado.

Top-1 cuenta aciertos en primera posición; top-3 verifica si la clase correcta aparece entre las tres candidatas; macro-F1 promedia F1 por clase con igual peso; exactitud balanceada promedia recall por clase; baseline mayoritario siempre predice la clase de mayor frecuencia. La matriz de confusión complementa las métricas agregadas.

### 4.2 Resultados del experimento no supervisado

| Datos | Procedimiento | k elegido | Silhouette | ARI vs. técnica | NMI vs. técnica |
|---:|---|---:|---:|---:|---:|
| 468 imágenes | MobileNetV2 congelada + K-Means | 3 | 0.0516 | 0.2097 | 0.2226 |

El silhouette bajo indica grupos poco separados. ARI y NMI se calcularon después del ajuste para describir cuánto se parecen los grupos a las técnicas catalogadas; no son accuracy ni participaron en el entrenamiento/selección de k. El mapa PCA, asignaciones y tabla cruzada están en `salidas/no_supervisado_tecnica/`.

### 4.3 Checkpoints de inferencia incluidos en la aplicación

Para entregar una app que realmente permita probar imágenes nuevas, se entrenaron después dos MobileNetV2 adicionales con la misma partición y semilla 42: `modelo_app_pintor_cpu` y `modelo_app_tecnica_cpu`. Cada corrida permitió hasta 6 épocas para la cabeza y 5 para ajuste fino; ambas usaron lote 8 y se ejecutaron en CPU. Son corridas diferenciadas de los E3 históricos comparados arriba, y sus métricas no deben mezclarse con aquella tabla.

| Checkpoint de app | Tarea | N test | Top-1 | Top-3 | Macro-F1 | Balanceada | Baseline mayoritario |
|---|---|---:|---:|---:|---:|---:|---:|
| `modelo_app_pintor_cpu` | Pintor | 21 | 0.4286 | 0.7143 | 0.2643 | 0.3250 | 0.1905 |
| `modelo_app_tecnica_cpu` | Técnica | 78 | 0.8974 | 1.0000 | 0.6580 | 0.6318 | 0.7436 |

Los archivos `modelo_final.keras`, `clases.json`, configuración, predicciones y métricas se guardan dentro de cada corrida. La app carga los dos checkpoints y aplica padding a 256 y recorte central a 224, igual que en evaluación. La imagen permanece en la aplicación local; el endpoint de inferencia funciona en el servidor del usuario.

## 5. Qué se implementa del contenido del curso

| Contenido | Relación con el proyecto | Alcance real |
|---|---|---|
| Introducción a IA | Medida de rendimiento y tarea de percepción/clasificación. | Aplicado al planteamiento; no desarrolla una IA general. |
| Agentes inteligentes / PEAS | Marco conceptual para especificar percepciones, salida y criterio de rendimiento. | Parcial y conceptual. El prototipo no es un agente autónomo con planificación y acciones. |
| Búsqueda | La API se consulta y los metadatos se filtran. | No hay BFS, DFS, búsqueda greedy, A* ni formulación de estados/acciones/costos. Consultar registros no equivale a implementar búsqueda de IA. |
| Aprendizaje automático | CNN/MobileNet para clasificación con etiquetas y K-Means para formar grupos sin etiquetas de técnica. | Sí: supervisado y no supervisado. |
| Aprendizaje profundo | CNN, backpropagation vía TensorFlow, transferencia de aprendizaje. | Sí, directamente. |
| Visión por computador | Clasificación de imágenes. | Sí; no detección, segmentación, reconstrucción 3D ni reconocimiento de firma. |

### PEAS como análisis conceptual

- **Rendimiento:** acierto y rendimiento por clase, observado en top-1, macro-F1 y exactitud balanceada.
- **Entorno:** colección estática digital de imágenes y metadatos.
- **Actuación/salida:** producir probabilidades/clases sugeridas; no modificar el catálogo ni actuar físicamente.
- **Percepción:** imagen de la obra y, en la preparación de datos, metadata asociada.

La formulación PEAS sirve para explicar el problema; la implementación efectiva es un pipeline de clasificación y evaluación, no un agente autónomo integral.

### Relación con AIMA y repositorio docente

En la 4.ª edición estadounidense de Russell y Norvig, son especialmente relevantes el capítulo 2 (agentes), el 19 (aprendizaje de ejemplos), el 21 (aprendizaje profundo) y el 25 (visión por computador). La numeración puede variar en la edición global. Del repositorio docente Malayibiri se conectan Introducción, Agentes, Aprendizaje Automático, Aprendizaje Profundo y la ficha del problema de pintor y técnica. El tema de búsqueda se explica para delimitar lo que no se implementó.

## 6. Interfaz gráfica incluida

Se añade `interfaz/index.html`, una interfaz responsive servida por `web_app.py` y conectada a los checkpoints locales. Incluye:

1. Resumen visual de datos y métricas.
2. Vista del dataset, distribución de técnicas y mapa PCA del clustering no supervisado.
3. Comparación interactiva por tarea entre E1 y E3.
4. Laboratorio para cargar una imagen y consultar sugerencias Top-3 reales del clasificador elegido.
5. Metodología, alcance, procedencia de los modelos y límites de uso.

**Checkpoints de aplicación:** se incluyen dos modelos MobileNetV2 entrenados para esta interfaz, uno de pintor y otro de técnica. Son corridas adicionales de 6 épocas de cabeza y hasta 5 de ajuste fino, con lote 8, semilla 42 y CPU; no son los mismos checkpoints que las corridas E3 originales de la tabla anterior. Sus métricas y configuración se guardan bajo `salidas/modelo_app_*_cpu`. La app predice imágenes nuevas, pero una confianza alta no constituye una atribución fiable y las obras externas pueden estar fuera de distribución.

## 7. Estructura de archivos

- `01_preparar_datos.py`: consulta la API, filtra metadata y descarga/prepara imágenes.
- `common.py`: funciones compartidas de carga, particiones, modelos, entrenamiento y evaluación.
- `02_entrenar_pintor.py`: experimentos de pintor.
- `03_entrenar_tecnica.py`: experimentos de técnica.
- `04_galeria_y_evaluacion.py`: revisión de resultados y galerías.
- `05_aprendizaje_no_supervisado.py`: embeddings MobileNetV2 y agrupamiento K-Means sin etiquetas; guarda el modelo con `joblib`.
- `web_app.py`: servidor local y endpoint de inferencia para los checkpoints incluidos.
- `proyecto_colab.ipynb`: notebook para ejecución en Colab.
- `datos/metadata.csv`, `datos/imagenes/`: copia de trabajo local.
- `salidas/E1_*_cpu`, `salidas/E3_*_cpu`: métricas, CSV, matrices y galerías reales.
- `interfaz/index.html`: interfaz gráfica local.
- `docs/informe_final.docx`: este informe editable.
- `docs/presentacion_proyecto_arte_ia.pptx`: presentación visual de la propuesta y los resultados.
- `docs/manual_uso_proyecto.pdf`: guía paso a paso de uso desde VS Code.

## 8. Cómo abrir la interfaz

1. Abrir la carpeta raíz del proyecto en VS Code.
2. Abrir **Terminal → Nuevo terminal**.
3. Instalar las dependencias de `requirements.txt` en el entorno virtual.
4. Ejecutar `python web_app.py` desde la raíz del proyecto.
5. Abrir `http://localhost:8000` en el navegador.
6. En Laboratorio visual, cargar una imagen, elegir Pintor o Técnica y pulsar Analizar.
7. Para detener el servidor, volver a la terminal y presionar `Ctrl+C`.

El servidor carga los dos checkpoints incluidos y procesa la imagen en el equipo local. El endpoint no envía imágenes a un servicio externo.

## 9. Limitaciones, riesgos y trabajo futuro

1. Muestra reducida, con especialmente pocos ejemplos de pastel y test de pintor.
2. Desbalance de clases y ausencia de acrílico suficiente.
3. El etiquetado por texto del medio depende de la calidad de la metadata del museo.
4. Puede haber sesgo de época, artista, soporte, composición u otros indicios en lugar de rasgos generales de técnica.
5. No se ha evaluado en colecciones externas.
6. Los checkpoints incluidos son modelos de tarea limitados al dataset y a la configuración descrita; su predicción fuera de dominio no está validada.
7. Corridas de referencia en CPU; no deben reportarse como GPU.
8. No es herramienta de autenticación ni reemplaza criterio experto.

Trabajo futuro: ampliar datos y artistas, auditar etiquetas, conseguir soporte suficiente por clase, comparar más arquitecturas con protocolo fijo y evaluar con una colección externa. La exportación de checkpoints y la inferencia local ya están implementadas para los dos MobileNetV2 incluidos; requieren validación más amplia antes de cualquier uso operativo.

## 10. Conclusiones

En la muestra y configuración probadas, MobileNetV2 tuvo mejor top-1 que la CNN desde cero para ambas tareas supervisadas. K-Means añadió un segundo paradigma —aprendizaje no supervisado— para explorar agrupamientos, pero su silhouette bajo y su alineación modesta con las técnicas muestran que no recupera limpiamente esas categorías. Las limitaciones muestrales y de balance impiden una afirmación fuerte de generalización. La aportación es el experimento reproducible, el análisis transparente y una interfaz funcional que comunica tanto predicciones como límites.

## 11. Referencias

- Russell, S. J. y Norvig, P. *Artificial Intelligence: A Modern Approach*. 4.ª ed. Pearson, 2021. Tabla de contenidos: https://aima.cs.berkeley.edu/
- Art Institute of Chicago. *API Documentation*. https://api.artic.edu/docs/
- Universidad de Pinar del Río. *Orientaciones del proyecto final de Inteligencia Artificial*. https://malayibiri.github.io/curso-ia-upr/04-proyecto/orientacion.html
- Universidad de Pinar del Río. *Pintor y técnica de obras de arte*. https://malayibiri.github.io/curso-ia-upr/03-problemas/agente-obras-arte.html
- TensorFlow. *Transfer learning and fine-tuning*. https://www.tensorflow.org/tutorials/images/transfer_learning
