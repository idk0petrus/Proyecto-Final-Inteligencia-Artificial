# Atelier IA · interfaz local

Interfaz web responsive para explorar el proyecto de clasificación de pintores y técnicas.

## Abrir desde VS Code

1. Abre en VS Code la carpeta raíz `proyecto_arte_ia_corregido`.
2. Crea/activa el entorno virtual e instala las dependencias: `python -m pip install -r requirements.txt`.
3. En VS Code elige **Terminal → Nuevo terminal** y ejecuta desde la raíz:

   ```powershell
   python web_app.py
   ```

   Si Windows no reconoce `python`, prueba `py web_app.py`.
4. Espera el mensaje de modelos cargados y abre `http://localhost:8000` en el navegador.
5. En Laboratorio visual selecciona una imagen, elige Pintor o Técnica y pulsa **Analizar imagen**.
6. Para detener el servidor, vuelve a la terminal y pulsa `Ctrl+C`.

## Qué incluye

- Resumen de la muestra y cifras de resultados.
- Dataset y distribución de clases.
- Comparación interactiva entre E1 y E3, separada por tarea.
- Laboratorio de vista previa local de imágenes.
- Metodología, alcance y límites de uso.

## Modelos y alcance

Se incluyen los checkpoints `.keras` de MobileNetV2 para pintor y técnica en `salidas/modelo_app_*_cpu/`. El servidor local `web_app.py` los carga, procesa la imagen con el mismo tamaño y recorte del entrenamiento, y devuelve las tres clases con mayor probabilidad. Las imágenes se envían solo al servidor local de la aplicación.

Las métricas del panel son evaluaciones en el conjunto de prueba, no garantías para cualquier imagen. El conjunto es pequeño y desbalanceado, especialmente en pastel. Una predicción no verifica autenticidad, procedencia ni técnica material; úsala como demostración académica.

TensorFlow y las dependencias indicadas en `requirements.txt` deben estar instalados para activar la inferencia.
