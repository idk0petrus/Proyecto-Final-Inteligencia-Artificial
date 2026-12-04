# Clasificación de pintores y técnicas pictóricas mediante redes neuronales

## 1. Portada

**Estudiante:** Pedro Antonio Palacios González  
**Asignatura:** Inteligencia Artificial  
**Institución:** Universidad de Pinar del Río  
**Curso:** 2026–2027  
**Profesor:** [Completar]  
**Fecha de entrega:** [Completar]

## 2. Introducción

Las colecciones de arte en línea reúnen miles de imágenes, pero consultar manualmente la autoría y el medio de cada obra requiere tiempo y conocimientos especializados. En este proyecto se estudia cómo la inteligencia artificial puede apoyar esa consulta visual. Se entrenan dos clasificadores independientes: uno predice el pintor y otro predice la técnica pictórica a partir de la imagen.

El sistema es experimental. Sus predicciones no sustituyen el criterio de especialistas ni se usan para autenticar, tasar o atribuir una obra de manera definitiva. La contribución del trabajo consiste en preparar un conjunto reproducible, comparar modelos y analizar sus aciertos y errores.

## 3. Desarrollo

### 3.1 Modelación del problema

Cada ejemplo consta de una imagen y sus metadatos. La imagen se decodifica en RGB, se ajusta a 256 × 256 conservando la relación de aspecto y se recorta a la entrada del modelo. La salida es una distribución de probabilidades sobre clases.

- **Tarea de pintor:** clasificación multiclase entre los diez pintores con más obras disponibles que alcanzan el mínimo de seis imágenes.
- **Tarea de técnica:** clasificación multiclase según las etiquetas identificables en `medium_display`: óleo, temple, acuarela, acrílico y pastel. Las obras con técnica mixta se excluyen. Si una clase no alcanza el mínimo, se debe indicar y no presentar métricas de esa clase como si existiera.
- **Entradas:** píxeles RGB de la obra.
- **Salidas:** clase predicha, probabilidad de la primera opción y tres clases más probables.

Formalmente, dado un conjunto de imágenes etiquetadas `D = {(x_i, y_i)}`, se aprende una función `f(x)` que estima la clase `y`. Son dos funciones independientes: `f_pintor` y `f_tecnica`.

### 3.2 Recolección de datos

Los metadatos proceden de la API pública del Art Institute of Chicago. Se filtran obras de dominio público con identificador de imagen. Las imágenes se descargan mediante IIIF; el programa guarda registros de progreso para permitir reanudar una ejecución interrumpida.

La técnica se deriva de expresiones del campo `medium_display`. Se excluyen grabados, fotografías, atribuciones dudosas y combinaciones de dos o más técnicas objetivo. Se registran el número de páginas consultadas, la cantidad de obras con imagen, los filtros usados y el total por clase en `datos/resumen_datos.json`.

**Descripción de la descarga utilizada para los resultados de este informe:**

- Fecha: [Completar]
- Páginas consultadas: [Completar]
- Imágenes disponibles: [Completar]
- Imágenes asignadas a pintor: [Completar]
- Imágenes asignadas a técnica: [Completar]
- Clases de técnica presentes: [Completar]
- Clases excluidas por falta de ejemplos: [Completar]
- Limitaciones observadas: [Completar]

El conjunto descargado no es necesariamente equilibrado. En la copia revisada para este trabajo había 472 imágenes, 151 etiquetas de pintor y 468 etiquetas de técnica; las técnicas presentes eran óleo, acuarela, temple y pastel. Acrílico no tenía ejemplos suficientes en esa descarga. Se deben volver a consultar los recuentos si se usa una descarga distinta. El split de pintor de esa muestra deja alrededor de 21 imágenes de prueba entre diez clases, por lo que sus métricas tienen alta incertidumbre; amplía la recolección para la evaluación final y comenta esa limitación si no es posible.

### 3.3 Revisión bibliográfica

Russell y Norvig describen los fundamentos de agentes inteligentes y aprendizaje supervisado. Para las redes convolucionales y transferencia de aprendizaje se consultan la documentación técnica de TensorFlow/Keras y las referencias utilizadas en clase. Para el conjunto de datos se consulta la documentación de la API del Art Institute of Chicago.

La transferencia de aprendizaje reutiliza un modelo preentrenado y adapta sus capas finales a la tarea. La evaluación se separa en entrenamiento, validación y prueba para estimar la generalización y reducir el riesgo de fuga entre conjuntos.

### 3.4 Proyecto de programación

El proyecto se organiza en módulos:

1. `01_preparar_datos.py`: consulta registros, asigna etiquetas y guarda imágenes y metadata.
2. `common.py`: carga los datos, prepara splits agrupados, construye modelos, entrena y calcula métricas.
3. `02_entrenar_pintor.py` y `03_entrenar_tecnica.py`: lanzan tareas de clasificación independientes.
4. `04_galeria_y_evaluacion.py`: comprueba resultados, produce galerías y deja columnas para el análisis manual.
5. `proyecto_colab.ipynb`: presenta el flujo reproducible en Google Colab.

Se comparan una CNN desde cero, MobileNetV2 y EfficientNetB0. Para los modelos preentrenados se usa una fase con la base congelada y otra de ajuste fino. Se usa aumento de datos moderado, ponderación de clases y callbacks de parada temprana, reducción de tasa de aprendizaje y guardado del mejor modelo.

Los splits agrupan por obra para impedir que la misma obra aparezca en distintos subconjuntos. En E7, para técnica, se agrupa por artista identificable y se excluyen ejemplos sin autor conocido. La configuración y los splits se guardan para reproducibilidad.

### 3.5 Descripción del experimento

**Entorno de estas corridas preliminares:** CPU (sin GPU detectada), Python 3.13, TensorFlow 2.20.0.  
**Semilla:** 42  
**Resolución de entrada:** 224 × 224 después del ajuste con relleno  
**Partición:** pintor 84/20/21 y técnica 325/65/78 para entrenamiento/validación/prueba. Las métricas de esta muestra son preliminares; si la entrega exige GPU, vuelve a correr en Colab y reemplaza estos valores por la salida de T4.

Se informa top-1, top-3, macro-F1, exactitud balanceada y baseline de clase mayoritaria. La matriz de confusión de técnica y los reportes por clase se analizan junto con la galería de errores. La prueba se reserva para la evaluación final y no se utiliza para seleccionar repetidamente hiperparámetros.

#### Resultados de pintor

| Experimento | Configuración | Top-1 | Top-3 | Macro-F1 | Exactitud balanceada | Baseline mayoritario |
|---|---|---:|---:|---:|---:|---:|
| E1 | CNN desde cero, CPU, lote 8, máximo 10 épocas (paró en 7) | 0.095 | 0.286 | 0.051 | 0.075 | 0.190 |
| E2 | MobileNetV2 congelada | Pendiente | Pendiente | Pendiente | Pendiente | Pendiente |
| E3 | MobileNetV2 con ajuste fino, CPU, lote 8, 10+10 épocas | 0.429 | 0.810 | 0.264 | 0.325 | 0.190 |
| E4 | MobileNetV2 sin aumento | | | | | |
| E5 | EfficientNetB0 | | | | | |
| E6 | MobileNetV2 en gris | | | | | |

#### Resultados de técnica

| Experimento | Configuración | Top-1 | Top-3 | Macro-F1 | Exactitud balanceada | Baseline mayoritario |
|---|---|---:|---:|---:|---:|---:|
| E1 | CNN desde cero, CPU, lote 8, máximo 10 épocas (paró en 5) | 0.090 | 0.936 | 0.126 | 0.318 | 0.744 |
| E2 | MobileNetV2 congelada | Pendiente | Pendiente | Pendiente | Pendiente | Pendiente |
| E3 | MobileNetV2 con ajuste fino, CPU, lote 16, 10+10 épocas | 0.859 | 1.000 | 0.584 | 0.536 | 0.744 |
| E4 | MobileNetV2 sin aumento | | | | | |
| E5 | EfficientNetB0 | | | | | |
| E6 | MobileNetV2 en gris | | | | | |
| E7 | MobileNetV2 con artistas separados | | | | | |

**Análisis preliminar:** En pintor, MobileNetV2 con ajuste fino (E3) obtuvo top-1 de 0.429 frente a 0.095 de la CNN desde cero (E1), superando también el baseline mayoritario de 0.190. En técnica, E3 alcanzó top-1 de 0.859 frente a 0.090 de E1 y 0.744 del baseline mayoritario. Sin embargo, la exactitud balanceada de E3 en técnica fue 0.536 y el macro-F1 0.584; la exactitud global no basta para concluir que el rendimiento sea bueno en todas las técnicas. Además, el test de pintor contiene solo 21 obras, así que cada error cambia bastante el resultado. Las corridas se hicieron en CPU y no sustituyen una repetición en GPU si la asignatura la exige.

**Matriz de confusión de técnica:** insertar `salidas/E3_tecnica_cpu/matriz_confusion.png` y comentar las clases que se confunden. La matriz corresponde a la copia de datos actual, que tiene cuatro técnicas, no cinco.

**Análisis de galería:** revisar `salidas/E3_pintor_cpu/galeria.csv` y `salidas/E3_tecnica_cpu/galeria.csv`. Completar `causa_fallo` y `comentario_manual` después de inspeccionar las imágenes y el medio original. No presentar `comentario_auto` como explicación comprobada.

## 4. Conclusiones y recomendaciones

En estas corridas preliminares, la transferencia de aprendizaje con MobileNetV2 superó a la CNN sencilla en top-1 para ambas tareas. El resultado es alentador, pero todavía no demuestra generalización amplia: el conjunto es pequeño, desbalanceado y no contiene ejemplos suficientes de acrílico. Para fortalecer la conclusión se recomienda ampliar los datos, repetir las corridas principales en GPU y revisar el desempeño por clase antes de recomendar el sistema.

### Trabajo futuro

Se puede ampliar la cobertura de técnicas y artistas, añadir colecciones de otros museos con licencias compatibles, revisar etiquetas con especialistas, probar una separación externa por museo y estudiar explicabilidad visual. Una futura demostración web sería opcional; no sustituye los experimentos ni forma parte de los requisitos mínimos del curso.

## Referencias

- Russell, S. J. y Norvig, P. *Artificial Intelligence: A Modern Approach*. 4.ª ed. Pearson, 2021.
- Art Institute of Chicago. *API Documentation*. https://api.artic.edu/docs/
- Universidad de Pinar del Río. *Orientaciones del proyecto final de Inteligencia Artificial*. https://malayibiri.github.io/curso-ia-upr/04-proyecto/orientacion.html
- Universidad de Pinar del Río. *Banco de problemas: Pintor y técnica de obras de arte*. https://malayibiri.github.io/curso-ia-upr/03-problemas/agente-obras-arte.html
- TensorFlow. *Image classification and transfer learning*. https://www.tensorflow.org/tutorials/images/transfer_learning
