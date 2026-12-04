# Clasificación de pintores y técnicas pictóricas

**Autor:** Pedro Antonio Palacios González  
**Asignatura:** Inteligencia Artificial · Universidad de Pinar del Río  
**Ejecución prevista:** Google Colab con GPU  

## De qué trata

El proyecto compara modelos que reciben una imagen de una obra y predicen dos etiquetas en tareas independientes: su pintor y su técnica. Se usan redes convolucionales, transferencia de aprendizaje y un conjunto obtenido de la API pública del Art Institute of Chicago. La predicción es experimental; no confirma autorías ni reemplaza la catalogación de especialistas.

No añadí una APK ni una web. Las orientaciones de la asignatura priorizan un experimento reproducible, la comparación de algoritmos y el informe; una aplicación no es necesaria para cumplir el objetivo. Para fortalecer la entrega conviene dedicar el tiempo a los datos, los splits, las métricas y el análisis de errores.

## Contenido del proyecto

| Archivo | Función |
|---|---|
| `01_preparar_datos.py` | Consulta la API, etiqueta técnicas, descarga imágenes y crea la metadata. |
| `common.py` | Funciones comunes de carga, splits, modelos, entrenamiento y evaluación. |
| `02_entrenar_pintor.py` | Ejecuta el clasificador de pintores. |
| `03_entrenar_tecnica.py` | Ejecuta el clasificador de técnica. |
| `04_galeria_y_evaluacion.py` | Verifica predicciones, calcula métricas y genera galerías revisables. |
| `proyecto_colab.ipynb` | Guía de ejecución en Google Colab. |
| `interfaz/index.html` | Interfaz gráfica local Atelier IA: datos, métricas, metodología y vista previa de imagen. |
| `iniciar_interfaz.bat` | Atajo opcional para iniciar la interfaz en Windows. |
| `informe_final.docx` | Informe completo editable con resultados, alcance, interfaz y preguntas de defensa. |
| `informe_final.md` | Versión de texto del informe. |
| `manual_uso_proyecto.pdf` | Guía paso a paso para VS Code, interfaz, datos y experimentos. |
| `PRUEBAS_REALIZADAS.md` | Ambiente, comandos y verificaciones ejecutadas. |
| `informe_base.md` | Plantilla ampliada con apartados para experimentos opcionales. |
| `requirements.txt` | Dependencias de Python. |

## Abrirlo en VS Code

1. Descarga y descomprime `proyecto_arte_ia_corregido.zip`.
2. En VS Code selecciona **Archivo → Abrir carpeta…** y abre `proyecto_arte_ia_corregido`.
3. Para usar Colab, sube `proyecto_colab.ipynb` desde **Archivo → Subir cuaderno**. No hace falta ejecutar TensorFlow en Windows.
4. En Colab selecciona **Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU**.
5. Ejecuta las celdas en orden. Cuando el cuaderno lo pida, selecciona el ZIP completo `proyecto_arte_ia_corregido.zip`; se extraerá en Google Drive junto con los datos de muestra.

## Datos y criterio de clases

La fuente principal es la API del Art Institute of Chicago. El código filtra registros de dominio público, imágenes sin identificador y atribuciones dudosas. Las técnicas se extraen de `medium_display` mediante reglas de texto. Si aparecen dos o más técnicas objetivo, la obra se marca mixta y se excluye de la clasificación de técnica.

El ZIP incluye una copia de trabajo de 472 imágenes y su `metadata.csv`: 151 etiquetas de pintor y 468 de técnica. En pintor aparecían 16 etiquetas y seis tenían menos de seis obras. La corrección selecciona por defecto los diez pintores más frecuentes que sí alcanzan el mínimo de seis, antes de repartir los datos. Así se evita que las clases pequeñas hagan fallar la estratificación. Las carpetas de datos están excluidas de Git por `.gitignore` para no subir cientos de imágenes al repositorio; permanecen dentro del ZIP descargado y pueden regenerarse con el script.

En esa versión de datos había cuatro técnicas utilizables: óleo (340), acuarela (71), temple (31) y pastel (26). No había suficientes obras acrílicas. Por tanto, no reportes que el clasificador evaluó cinco técnicas: informa la ausencia de acrílico como limitación o amplía/revisa la recolección antes de entrenar. Los recuentos cambian al descargar una nueva versión; revisa siempre `datos/resumen_datos.json`. El snapshot sirve para reproducir el flujo y comparar prototipos, pero el test de pintor queda pequeño; para conclusiones sólidas conviene ampliar la descarga antes de la corrida final.

Las imágenes mantienen su proporción con `resize_with_pad`; no se estiran hasta hacerlas cuadradas. El split normal agrupa por obra. El experimento E7 de técnica excluye filas sin artista identificable y verifica que cada técnica tenga suficientes artistas para separar grupos.

## Prueba pequeña en Colab

El cuaderno tiene una prueba de conectividad (tres páginas) y después el flujo de recolección. La prueba pequeña no reemplaza la descarga completa ni los experimentos finales.

Comandos equivalentes desde una terminal en la carpeta del proyecto:

```bash
python -m pip install -r requirements.txt
python 01_preparar_datos.py --fuente artic --max-paginas 3 --contacto TU_CORREO
python 02_entrenar_pintor.py --muestra 400 --epocas-cabeza 1 --epocas-ft 1 --nombre humo_pintor
python 03_entrenar_tecnica.py --muestra 400 --epocas-cabeza 1 --epocas-ft 1 --nombre humo_tecnica
```

Para la descarga moderada usada en la guía de Colab (200 páginas):

```bash
python 01_preparar_datos.py --fuente artic --max-paginas 200 --contacto TU_CORREO
```

`--muestra` vuelve a crear los splits para esa muestra. El código no utiliza sus métricas como resultado final. Si no aparece acrílico, aumenta el número de páginas y comprueba de nuevo los recuentos antes de decidir si la clase puede evaluarse.

## Experimentos

Ejecuta cada línea como una corrida independiente. Las carpetas de resultados deben tener nombres distintos.

```bash
python 02_entrenar_pintor.py --modelo baseline --nombre E1_pintor
python 02_entrenar_pintor.py --modelo mobilenetv2 --solo-congelado --nombre E2_pintor
python 02_entrenar_pintor.py --modelo mobilenetv2 --nombre E3_pintor
python 02_entrenar_pintor.py --modelo mobilenetv2 --sin-augment --nombre E4_pintor
python 02_entrenar_pintor.py --modelo efficientnetb0 --nombre E5_pintor
python 02_entrenar_pintor.py --modelo mobilenetv2 --gris --nombre E6_pintor

python 03_entrenar_tecnica.py --modelo baseline --nombre E1_tecnica
python 03_entrenar_tecnica.py --modelo mobilenetv2 --solo-congelado --nombre E2_tecnica
python 03_entrenar_tecnica.py --modelo mobilenetv2 --nombre E3_tecnica
python 03_entrenar_tecnica.py --modelo mobilenetv2 --sin-augment --nombre E4_tecnica
python 03_entrenar_tecnica.py --modelo efficientnetb0 --nombre E5_tecnica
python 03_entrenar_tecnica.py --modelo mobilenetv2 --gris --nombre E6_tecnica
python 03_entrenar_tecnica.py --modelo mobilenetv2 --split-por-artista --nombre E7_tecnica
```

La prueba se evalúa al final de cada entrenamiento. No se debe usar repetidamente para escoger hiperparámetros; para eso está validación. Se guarda la misma partición por tarea y se verifica que no haya grupos compartidos entre train, validación y test.

## Métricas y galerías

Cada corrida produce `metricas.json` con valores de validación y prueba, `predicciones_test.csv`, matriz de confusión CSV/PNG, reporte por clase, curvas de aprendizaje, configuración, clases y modelo. La evaluación incluye top-1, top-3, macro-F1, exactitud balanceada y baseline mayoritario. El ZIP incluye los resultados y galerías reales de E1/E3 ejecutados en CPU; el directorio no contiene modelos entrenados finales. No describas esas pruebas como hechas en GPU.

Para producir galerías de la corrida principal:

```bash
python 04_galeria_y_evaluacion.py --run salidas/E3_pintor --n-aciertos 6 --n-errores 10
python 04_galeria_y_evaluacion.py --run salidas/E3_tecnica --n-aciertos 6 --n-errores 10
```

Revisa `galeria.csv` y completa `causa_fallo` y `comentario_manual` con observaciones tuyas; el texto automático es solo una pista. Asegúrate de que las imágenes sigan disponibles bajo `datos/` para poder abrirlas.

## Opciones de entrenamiento

- `--modelo`: `baseline`, `mobilenetv2` o `efficientnetb0`.
- `--top-artistas 10`: número de clases de pintor, entre las que tienen al menos seis ejemplos.
- `--muestra N`: corrida rápida muestreada por clase.
- `--lote N`: tamaño de lote; prueba 16 si Colab se queda sin memoria.
- `--solo-congelado`: entrena solo la cabeza nueva.
- `--sin-augment`: desactiva los aumentos.
- `--gris`: convierte a gris y replica los canales.
- `--split-por-artista`: solo para técnica; excluye autoría desconocida.
- `--rehacer-splits`: genera de nuevo los splits si cambió la metadata.
- `--epocas-baseline`, `--epocas-cabeza`, `--epocas-ft`: épocas máximas por fase.

El código comprueba que los splits guardados correspondan al conjunto y a las clases que se están usando. Aun así, si cambias la fuente o los parámetros de datos, usa `--rehacer-splits` o elimina los `splits_*.csv` previos.

## Informe

Completa `informe_base.md` después de ejecutar las corridas. No inventes resultados: registra la versión de datos, número de imágenes por clase, GPU, versiones de software y métricas reales. Incluye la matriz de confusión de técnica y comenta errores concretos de las galerías.

## Fuentes

- Orientaciones del proyecto: https://malayibiri.github.io/curso-ia-upr/04-proyecto/orientacion.html
- Problema del banco: https://malayibiri.github.io/curso-ia-upr/03-problemas/agente-obras-arte.html
- Documentación de la API: https://api.artic.edu/docs/
- Russell, S. y Norvig, P. *Artificial Intelligence: A Modern Approach*, 4.ª edición, Pearson, 2021.

## Limitaciones

La clasificación automática del medio depende de la calidad de las descripciones del museo. Las clases son desiguales y la colección no representa todo el arte ni todas las épocas. Una métrica alta no demuestra que el sistema haya aprendido rasgos artísticos generales; puede apoyarse en época, soporte, artista u otros indicios. El modelo sirve como experimento académico, no para autenticación o valoración de obras.
