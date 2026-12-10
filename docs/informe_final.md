# Clasificación supervisada de pintores y técnicas pictóricas mediante características visuales

**Autor:** Pedro Antonio Palacios González  
**Asignatura:** Inteligencia Artificial · Universidad de Pinar del Río  
**Fuente de datos:** Art Institute of Chicago API  

## Resumen

Se construyó un experimento reproducible de clasificación supervisada de imágenes de pinturas para sugerir pintor o técnica. La copia de trabajo contiene 472 imágenes reales. Se comparan CNN/MobileNetV2 supervisadas y, como experimento adicional homogéneo, cuatro algoritmos de árboles que reciben embeddings visuales de 1.280 dimensiones extraídos por MobileNetV2 preentrenada en ImageNet y congelada. Las tareas de pintor y técnica son independientes. Los resultados muestran que el mejor macro-F1 entre árboles de esta corrida fue Extra Trees para pintor (0,251) e HistGradientBoosting para técnica (0,561); estas cifras describen una partición pequeña y no autorizan afirmaciones de generalización amplia.

## 1. Introducción y papel de la IA

La tarea es apoyar la exploración de una colección digital cuando no se conoce la etiqueta de una obra. Dada una imagen, un clasificador supervisado ordena clases candidatas de pintor o técnica. La IA identifica correlaciones visuales presentes en los ejemplos, pero no verifica autoría, autenticidad, fecha ni procedencia. La decisión final corresponde a una persona especialista.

Las orientaciones del curso permiten abordar una problemática con búsqueda o con aprendizaje de máquina y piden comparar al menos dos algoritmos. No exigen combinar dos paradigmas. Por eso mantengo un único método —aprendizaje supervisado— y comparo cuatro algoritmos de árboles, además de los experimentos supervisados de visión profunda.

## 2. Modelación del problema

### 2.1 Entradas y salidas

Para el experimento de árboles, cada obra se transforma en **X ∈ R¹²⁸⁰**, un vector de características visuales obtenido con MobileNetV2 preentrenada en ImageNet, sin la cabeza final y congelada. La imagen se decodifica como RGB, se ajusta a 224×224 con padding para conservar su proporción y se procesa con la normalización esperada por MobileNetV2.

Se entrenan dos funciones independientes:

- **y₁ = pintor:** etiqueta normalizada del artista entre diez clases elegibles.
- **y₂ = técnica:** etiqueta normalizada entre óleo, acuarela, temple y pastel.

La columna de salida no se incluye en X. Los embeddings no se entrenan ni ajustan con las etiquetas locales. Para los modelos CNN históricos la entrada también es la imagen, y se aprende directamente con la etiqueta correspondiente.

### 2.2 Datos

La colección real se descargó desde la API pública del Art Institute of Chicago. La copia incluye 472 JPG y metadata asociada; 151 registros tienen pintor y 468 tienen técnica. La tarea de pintor selecciona diez clases con mínimo de seis obras, con 125 casos. La distribución de técnica es óleo 340, acuarela 71, temple 31 y pastel 26. No se dispone de suficiente evidencia de acrílico para incluirlo. La etiqueta de técnica es inferida desde el campo de medio; no es un análisis material nuevo.

Se mantienen las particiones fijadas por obra: pintor train/val/test = 84/20/21 y técnica = 325/65/78. El test se reserva para evaluación final. La semilla de los modelos de árboles es 42.

## 3. Algoritmos y método de aprendizaje

El proyecto usa **un solo paradigma: aprendizaje supervisado**. Las redes neuronales y los cuatro algoritmos de árboles aprenden con pares (X, y). No se ejecuta aprendizaje no supervisado en esta versión.

### 3.1 Modelos de árboles comparados

| Algoritmo | Idea | Tratamiento del desbalance |
|---|---|---|
| Decision Tree | Árbol de decisión único, con profundidad y tamaño de hoja limitados. | `class_weight=balanced`. |
| Random Forest | Votación de árboles ajustados sobre muestras bootstrap y subconjuntos de rasgos. | `balanced_subsample`. |
| Extra Trees | Ensamble con particiones de rasgos/umbrales más aleatorizadas. | `class_weight=balanced`. |
| HistGradientBoosting | Boosting secuencial con histogramas, cada etapa corrige errores previos. | Pesos balanceados por ejemplo en entrenamiento. |

Las configuraciones concretas están en `src/06_comparar_arboles.py`. Los hiperparámetros se fijan antes de evaluar test; no se seleccionan mirando test. El macro-F1 de validación se registra como referencia, no como resultado de prueba.

### 3.2 Comparación de visión profunda y método recomendado

El proyecto conserva experimentos supervisados de CNN desde cero (baseline) y MobileNetV2 con transferencia de aprendizaje y ajuste fino. La tabla histórica E1/E3 se mantiene separada: fue generada por otra configuración y no se confunde con las métricas de los árboles. Transfer learning es una estrategia dentro del aprendizaje supervisado, no un paradigma adicional.

Para el prototipo de consulta mantengo MobileNetV2 con ajuste fino: permite partir de patrones visuales ya aprendidos y adaptar una cabeza de salida a las clases de pintor o técnica. Los checkpoints de la aplicación registraron top-1 de 0,429 para pintor y 0,897 para técnica, con macro-F1 de 0,264 y 0,658. Son mediciones de esta copia de datos, no una certificación ni una conclusión universal. En el grupo de árboles, los mejores macro-F1 observados fueron Extra Trees para pintor (0,251) e HistGradientBoosting para técnica (0,561). Como el test es pequeño, esta clasificación de resultados es descriptiva; no se afirma que un modelo sea óptimo fuera de estos datos.

## 4. Implementación y reproducibilidad

`src/06_comparar_arboles.py` carga los splits, verifica imágenes y etiquetas, extrae o reutiliza embeddings, entrena los cuatro modelos en train, registra macro-F1 en validación y evalúa una vez en test. Guarda archivos `.joblib`, predicciones por obra, reportes JSON y matrices de confusión CSV/PNG bajo `salidas/comparacion_arboles/`. La caché de embeddings queda en `salidas/cache_embeddings_mobilenetv2.npz`.

Ejecución desde la raíz:

```bash
python -m pip install -r requirements.txt
python src/06_comparar_arboles.py --tarea ambas
```

Los pesos ImageNet de MobileNetV2 se incluyen en `modelos/`, por lo que la extracción no requiere descargarlos. Posteriores corridas pueden reutilizar el archivo de embeddings. `--tarea pintor` y `--tarea tecnica` permiten correr cada tarea por separado.

## 5. Resultados

Resultados reales de la corrida ejecutada en CPU sobre los splits incluidos:

| Tarea | Algoritmo | N test | Baseline mayoritario | Accuracy | Macro-F1 | Exactitud balanceada | Top-3 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| pintor | DecisionTree | 21 | 0.190 | 0.238 | 0.199 | 0.258 | 0.524 |
| pintor | RandomForest | 21 | 0.190 | 0.333 | 0.247 | 0.283 | 0.762 |
| pintor | ExtraTrees | 21 | 0.190 | 0.381 | 0.251 | 0.333 | 0.762 |
| pintor | HistGradientBoosting | 21 | 0.190 | 0.238 | 0.111 | 0.150 | 0.571 |
| tecnica | DecisionTree | 78 | 0.744 | 0.667 | 0.297 | 0.316 | 0.910 |
| tecnica | RandomForest | 78 | 0.744 | 0.833 | 0.411 | 0.409 | 0.987 |
| tecnica | ExtraTrees | 78 | 0.744 | 0.846 | 0.496 | 0.459 | 0.987 |
| tecnica | HistGradientBoosting | 78 | 0.744 | 0.846 | 0.561 | 0.523 | 0.987 |

En pintor, Extra Trees obtuvo el mayor macro-F1 de los cuatro (0,251), pero solo se probaron 21 obras y el resultado es muy sensible a pocos ejemplos. En técnica, HistGradientBoosting logró macro-F1 0,561 y exactitud balanceada 0,523; aunque accuracy fue 0,846, esa métrica por sí sola oculta diferencias de clase. Las cuatro técnicas están desbalanceadas y el modelo debe interpretarse junto a las matrices y los reportes por clase. Top-3 es menos estricto que top-1 y no debe presentarse aislado.

La comparación CNN/MobileNetV2 histórica del informe mantiene sus resultados propios y no debe juntarse en una única clasificación de “ganador” con esta tabla: los modelos reciben representaciones distintas y tienen experimentos separados. Para compararlos rigurosamente con árboles habría que definir un protocolo común adicional, anunciado antes de observar el test.

## 6. Limitaciones y uso responsable

- Muestra pequeña, especialmente para pintor; macro-F1 y exactitud balanceada fluctúan con pocos ejemplos.
- El dataset está desequilibrado: óleo domina técnica.
- Las etiquetas proceden de metadata descriptiva, no de peritaje de materiales.
- Los embeddings ImageNet pueden representar objetos/escenas generales y no necesariamente rasgos artísticos relevantes.
- Una partición interna no mide generalización a otros museos, artistas o periodos.
- Las puntuaciones no autentican obras ni verifican atribución.

El resultado es una prueba académica y una ayuda experimental para explorar datos, no una herramienta de catalogación autónoma. El siguiente paso es ampliar la colección, evaluar splits agrupados por artista cuando sea pertinente y validar con una fuente externa independiente.

## Referencias

- Art Institute of Chicago. API pública de obras y documentación: https://api.artic.edu/docs/.
- Russell, S. y Norvig, P. *Artificial Intelligence: A Modern Approach*. 4.ª ed., Pearson, 2021.
- Orientaciones del Proyecto de Curso de IA 2026–2027: https://malayibiri.github.io/curso-ia-upr/04-proyecto/orientacion.html.
- Documentación de scikit-learn para árboles y ensambles: https://scikit-learn.org/stable/supervised_learning.html.
