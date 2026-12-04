# Clasificación de pintores y técnicas pictóricas mediante redes neuronales

**Estudiante:** Pedro Antonio Palacios González  
**Asignatura:** Inteligencia Artificial  
**Institución:** Universidad de Pinar del Río  
**Fecha:** diciembre de 2026  
**Proyecto:** experimento reproducible de clasificación de imágenes, más interfaz web local de exploración.

---

## Resumen

Este proyecto estudia la clasificación automática de obras pictóricas en dos tareas independientes: predecir el pintor y predecir la técnica a partir de la imagen. Se utiliza una copia de obras de dominio público obtenida desde la API del Art Institute of Chicago. Se comparan una CNN entrenada desde cero (E1) y MobileNetV2 con transferencia de aprendizaje y ajuste fino (E3). Las ejecuciones completas documentadas se realizaron en CPU.

MobileNetV2 alcanzó top-1 de 0.429 para pintor y 0.859 para técnica en los conjuntos de prueba respectivos. Los resultados son prometedores en la muestra, pero no bastan para afirmar un desempeño general: la prueba de pintor contiene 21 imágenes, la técnica está fuertemente desbalanceada y ninguna de las cuatro obras de pastel del test fue reconocida por E3 como pastel. No hubo suficientes ejemplos de acrílico.

Se incluye una interfaz web local con paneles de dataset, comparación de experimentos, metodología, preguntas de defensa y vista previa de imágenes. La interfaz no ejecuta inferencia sobre imágenes nuevas porque no se distribuyen checkpoints entrenados. Explicita esta limitación y no presenta predicciones inventadas.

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

## 5. Qué se implementa del contenido del curso

| Contenido | Relación con el proyecto | Alcance real |
|---|---|---|
| Introducción a IA | Medida de rendimiento y tarea de percepción/clasificación. | Aplicado al planteamiento; no desarrolla una IA general. |
| Agentes inteligentes / PEAS | Marco conceptual para especificar percepciones, salida y criterio de rendimiento. | Parcial y conceptual. El prototipo no es un agente autónomo con planificación y acciones. |
| Búsqueda | La API se consulta y los metadatos se filtran. | No hay BFS, DFS, búsqueda greedy, A* ni formulación de estados/acciones/costos. Consultar registros no equivale a implementar búsqueda de IA. |
| Aprendizaje automático | Ejemplos etiquetados, entrenamiento/validación/prueba, selección de modelos y métricas. | Sí, directamente; supervisado y multiclase. |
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

Se añade `interfaz/index.html`, una interfaz local responsive, sin framework ni dependencias externas obligatorias. Se abre con un servidor estático de Python desde la carpeta `interfaz`. Incluye:

1. Resumen visual de datos y métricas.
2. Vista de dataset y desbalance por técnica.
3. Comparación interactiva por tarea entre E1 y E3.
4. Laboratorio con carga por selección o arrastrar y soltar, para vista previa local.
5. Metodología, alcance, temas del curso y preguntas/respuestas breves para defensa.

**Límite deliberado:** los checkpoints `.keras` entrenados no se incluyen. Por ello el laboratorio muestra la imagen, pero no ofrece una clasificación real nueva. El botón de clasificación permanece deshabilitado y la interfaz explica el motivo. Las cifras mostradas son resultados históricos reales de las pruebas documentadas, no predicciones de la imagen cargada.

## 7. Estructura de archivos

- `01_preparar_datos.py`: consulta la API, filtra metadata y descarga/prepara imágenes.
- `common.py`: funciones compartidas de carga, particiones, modelos, entrenamiento y evaluación.
- `02_entrenar_pintor.py`: experimentos de pintor.
- `03_entrenar_tecnica.py`: experimentos de técnica.
- `04_galeria_y_evaluacion.py`: revisión de resultados y galerías.
- `proyecto_colab.ipynb`: notebook para ejecución en Colab.
- `datos/metadata.csv`, `datos/imagenes/`: copia de trabajo local.
- `salidas/E1_*_cpu`, `salidas/E3_*_cpu`: métricas, CSV, matrices y galerías reales.
- `interfaz/index.html`: interfaz gráfica local.
- `informe_final.docx`: este informe editable.
- `manual_uso_proyecto.pdf`: guía paso a paso de uso desde VS Code.

## 8. Cómo abrir la interfaz

1. Abrir la carpeta raíz del proyecto en VS Code.
2. Abrir **Terminal → Nuevo terminal**.
3. Ejecutar `python -m http.server 8000 --directory interfaz`.
4. Abrir `http://localhost:8000` en el navegador.
5. Para detener el servidor, volver a la terminal y presionar `Ctrl+C`.

La app es una interfaz informativa y de exploración. No se comunica con un backend de inferencia ni requiere instalar TensorFlow para mostrar sus paneles.

## 9. Limitaciones, riesgos y trabajo futuro

1. Muestra reducida, con especialmente pocos ejemplos de pastel y test de pintor.
2. Desbalance de clases y ausencia de acrílico suficiente.
3. El etiquetado por texto del medio depende de la calidad de la metadata del museo.
4. Puede haber sesgo de época, artista, soporte, composición u otros indicios en lugar de rasgos generales de técnica.
5. No se ha evaluado en colecciones externas.
6. No se incluyen checkpoints, por lo que la interfaz no ejecuta inferencia nueva.
7. Corridas de referencia en CPU; no deben reportarse como GPU.
8. No es herramienta de autenticación ni reemplaza criterio experto.

Trabajo futuro: ampliar datos y artistas, auditar etiquetas, conseguir soporte suficiente por clase, comparar más arquitecturas con protocolo fijo, evaluar en otra colección, exportar los checkpoints con configuración y normalización, y después integrar una ruta real de inferencia en la interfaz.

## 10. Preguntas y respuestas para la defensa

**¿Qué problema aborda?**  Sugiere pintor y técnica de una obra desde su imagen para apoyar exploración/catálogo; no autentica.

**¿Qué datos utilizaste?**  Una copia de 472 imágenes públicas y metadata de la API del Art Institute of Chicago; 151 etiquetas de pintor y 468 de técnica. Diez clases de pintor seleccionadas y cuatro técnicas disponibles.

**¿Qué aprendizaje implementaste?**  Supervisado multiclase: cada imagen de entrenamiento tiene su etiqueta.

**¿Qué algoritmos comparaste?**  Una CNN entrenada desde cero y MobileNetV2 preentrenada con cabeza nueva y ajuste fino.

**¿Por qué usar transferencia?**  Reutiliza características visuales aprendidas en una colección mayor, algo útil cuando el conjunto propio es pequeño.

**¿Implementaste búsqueda de AIMA?**  No. La descarga consulta registros, pero no se implementan BFS, DFS o A*, ni un espacio de estados.

**¿Es un agente inteligente completo?**  No. PEAS ayuda a describir la tarea; el código implementa un pipeline de clasificación, no planificación autónoma.

**¿Qué resultado destaca?**  E3 logró top-1 0.859 en técnica, pero el macro-F1 fue 0.584 y el modelo no reconoció las cuatro muestras de pastel del test.

**¿Por qué reportar más de accuracy?**  El desbalance puede hacer que la clase mayoritaria domine. Macro-F1 y exactitud balanceada hacen visible el desempeño por clase.

**¿Qué diferencia hay entre validación y prueba?**  Validación apoya selección y parada; prueba se reserva para evaluar rendimiento final.

**¿Qué puede hacer la interfaz?**  Explorar dataset, métricas, metodología, cargar una imagen para vista previa y consultar preguntas de defensa. No infiere sobre imágenes nuevas porque faltan checkpoints.

**¿Los resultados son de GPU?**  No. Los resultados incluidos se ejecutaron en CPU.

## 11. Conclusiones

En la muestra y configuración probadas, MobileNetV2 tuvo mejor top-1 que la CNN desde cero para ambas tareas. La comparación ilustra el potencial de transferencia de aprendizaje, pero las limitaciones muestrales y de balance impiden una afirmación fuerte de generalización. La aportación es el experimento reproducible y su análisis transparente, junto con una interfaz de comunicación de resultados que no oculta los límites ni inventa predicciones.

## Referencias

- Russell, S. J. y Norvig, P. *Artificial Intelligence: A Modern Approach*. 4.ª ed. Pearson, 2021. Tabla de contenidos: https://aima.cs.berkeley.edu/
- Art Institute of Chicago. *API Documentation*. https://api.artic.edu/docs/
- Universidad de Pinar del Río. *Orientaciones del proyecto final de Inteligencia Artificial*. https://malayibiri.github.io/curso-ia-upr/04-proyecto/orientacion.html
- Universidad de Pinar del Río. *Pintor y técnica de obras de arte*. https://malayibiri.github.io/curso-ia-upr/03-problemas/agente-obras-arte.html
- TensorFlow. *Transfer learning and fine-tuning*. https://www.tensorflow.org/tutorials/images/transfer_learning
