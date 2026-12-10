# Arte, pintores y aprendizaje automático

**Autor:** Pedro Antonio Palacios González  
**Carrera:** Ingeniería Informática · Universidad de Pinar del Río

En este proyecto estudio si un sistema de visión por computador puede ofrecer una primera sugerencia sobre el pintor o la técnica de una obra. Trabajo con pinturas reales del Art Institute of Chicago y comparo varios clasificadores sin presentar sus resultados como una atribución confirmada.

## Método elegido

Uso un único método de aprendizaje: **aprendizaje supervisado**. La colección contiene etiquetas conocidas, así que el modelo puede aprender la relación entre una imagen y su pintor o técnica. Son dos tareas separadas: una predice pintor y la otra técnica.

Revisé las orientaciones del curso de Malayibiri. La guía permite plantear el proyecto mediante búsqueda **o** aprendizaje de máquina y pide comparar al menos dos algoritmos; no exige implementar dos paradigmas distintos. Por eso mantengo un solo método y comparo más de dos algoritmos supervisados. [Orientaciones del proyecto](https://malayibiri.github.io/curso-ia-upr/04-proyecto/orientacion.html).

Para los modelos de árboles, **X** es un vector de 1.280 características visuales por imagen, extraído con MobileNetV2 preentrenada en ImageNet y congelada. **y** es la etiqueta de pintor o la de técnica, según la tarea. Uso estas características visuales en vez de convertir los nombres, fechas u otros metadatos en atajos para la predicción.

### Algoritmos que comparo

- **Decision Tree:** un árbol individual. Sirve como referencia sencilla e interpretable.
- **Random Forest:** combina muchos árboles entrenados con muestras y subconjuntos de características distintos; suele reducir la variabilidad de un árbol aislado.
- **Extra Trees:** también combina árboles, con divisiones más aleatorias; resulta útil para probar otra estrategia de ensamble.
- **HistGradientBoosting:** añade árboles de forma secuencial, intentando corregir errores previos.
- **CNN y MobileNetV2:** mantengo además los experimentos supervisados de visión profunda. La CNN aprende filtros desde cero; MobileNetV2 reutiliza características preentrenadas y se ajusta para la tarea. La interfaz conserva los checkpoints de MobileNetV2.

En la corrida de árboles incluida, Extra Trees obtuvo el mayor macro-F1 observado para pintor y HistGradientBoosting para técnica. Eso describe esta partición de prueba, no demuestra que sean los mejores para cualquier colección. La interfaz mantiene los checkpoints supervisados de MobileNetV2 como una vía de inferencia independiente de la comparación de árboles; sus cifras se reportan aparte y también son experimentales.

## Qué datos utilizo

La copia de trabajo contiene **472 imágenes JPG** y su metadata. Hay 125 obras en las diez clases de pintor seleccionadas y 468 registros con una de cuatro etiquetas de técnica: óleo (340), acuarela (71), temple (31) y pastel (26). La distribución es desigual, especialmente en técnica. Las etiquetas proceden de la información del museo; no son un peritaje nuevo de cada pintura.

Los datos son reales, no sintéticos. Las particiones separan las obras entre entrenamiento, validación y prueba. El conjunto de prueba se reserva para evaluar los modelos y no se usa para ajustar sus parámetros.

## Organización

```text
proyecto_arte_ia_corregido/
├── README.md
├── requirements.txt
├── web_app.py                 # entrada para abrir la aplicación
├── iniciar_interfaz.bat       # acceso rápido en Windows
├── src/                       # código fuente y experimentos
│   ├── common.py
│   ├── 01_preparar_datos.py
│   ├── 02_entrenar_pintor.py
│   ├── 03_entrenar_tecnica.py
│   ├── 04_galeria_y_evaluacion.py
│   └── 06_comparar_arboles.py
├── datos/                     # imágenes y metadata
├── modelos/                   # pesos base incluidos
├── salidas/                   # checkpoints, métricas y resultados
├── interfaz/                  # galería web local
├── notebooks/                 # cuaderno para Google Colab
├── tests/                     # pruebas del experimento
└── docs/                      # informe y registro de pruebas
```

## Ejecutar la comparación de árboles

Desde la carpeta raíz, con las dependencias instaladas:

```powershell
python src/06_comparar_arboles.py --tarea ambas
```

También se puede ejecutar una tarea por separado:

```powershell
python src/06_comparar_arboles.py --tarea pintor
python src/06_comparar_arboles.py --tarea tecnica
```

MobileNetV2 ya tiene sus pesos base incluidos en `modelos/`. La primera ejecución calcula los vectores visuales y los guarda temporalmente en `salidas/`; las siguientes pueden reutilizarlos. Los resultados comparativos —métricas, matrices de confusión, predicciones y modelos— se guardan en `salidas/comparacion_arboles/`.

Para probar la interfaz local, ejecuta:

```powershell
python web_app.py
```

Después abre `http://localhost:8000`. La aplicación carga los modelos de MobileNetV2 incluidos y permite probar una imagen localmente.

## Resultados de los cuatro modelos de árboles

Los valores son de la partición de prueba incluida. Uso macro-F1 y exactitud balanceada junto con accuracy para no ocultar el efecto del desbalance.

| Tarea | Algoritmo | N de prueba | Baseline mayoritario | Accuracy | Macro-F1 | Exactitud balanceada | Top-3 |
|---|---|---:|---:|---:|---:|---:|---:|
| Pintor | Decision Tree | 21 | 0.190 | 0.238 | 0.199 | 0.258 | 0.524 |
| Pintor | Random Forest | 21 | 0.190 | 0.333 | 0.247 | 0.283 | 0.762 |
| Pintor | Extra Trees | 21 | 0.190 | 0.381 | 0.251 | 0.333 | 0.762 |
| Pintor | HistGradientBoosting | 21 | 0.190 | 0.238 | 0.111 | 0.150 | 0.571 |
| Técnica | Decision Tree | 78 | 0.744 | 0.667 | 0.297 | 0.316 | 0.910 |
| Técnica | Random Forest | 78 | 0.744 | 0.833 | 0.411 | 0.409 | 0.987 |
| Técnica | Extra Trees | 78 | 0.744 | 0.846 | 0.496 | 0.459 | 0.987 |
| Técnica | HistGradientBoosting | 78 | 0.744 | 0.846 | 0.561 | 0.523 | 0.987 |

El test de pintor tiene 21 obras y el de técnica, 78. Por eso pequeñas variaciones pueden cambiar las puntuaciones. El macro-F1 bajo en varias corridas refleja que el buen accuracy global no garantiza el mismo rendimiento en cada clase. Las tablas completas y los resultados por obra están en `salidas/comparacion_arboles/`.

## Qué método recomiendo para esta problemática

Para sugerir pintor o técnica a partir de una imagen, mantengo la **clasificación supervisada de imágenes** como método principal: las etiquetas de la colección permiten entrenar y medir las dos tareas de forma directa. MobileNetV2 con transferencia de aprendizaje es la opción que uso en la interfaz porque aprovecha características visuales preentrenadas y sus checkpoints ya están integrados en la aplicación. Los cuatro modelos de árboles amplían la comparación sobre los mismos tipos de rasgos visuales y muestran que no todos los algoritmos responden igual.

En las corridas registradas, los checkpoints de la aplicación obtuvieron top-1 de 0.429 para pintor y 0.897 para técnica; sus macro-F1 fueron 0.264 y 0.658, respectivamente. Son resultados de esta colección y estas particiones. Dentro de la comparación de árboles, Extra Trees tuvo el mayor macro-F1 observado para pintor y HistGradientBoosting para técnica. No llamo a ninguno “óptimo” para cualquier museo: el test es pequeño y hace falta validar con más obras independientes.

## Pruebas y documentos

- Informe editable: `docs/informe_final.docx` y `docs/informe_final.md`.
- Notebook: `notebooks/proyecto_colab.ipynb`.
- Pruebas del código: `python -m unittest discover -s tests -v`.

La aplicación y los clasificadores son prototipos académicos. No autentican obras, no verifican procedencia y no sustituyen el criterio de especialistas.
