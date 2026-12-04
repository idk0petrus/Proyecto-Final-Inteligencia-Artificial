# Atelier IA · interfaz local

Interfaz web responsive para explorar el proyecto de clasificación de pintores y técnicas.

## Abrir desde VS Code

1. Abre en VS Code la carpeta raíz `proyecto_arte_ia_corregido`.
2. Menú **Terminal → Nuevo terminal**.
3. Ejecuta desde la carpeta raíz:

   ```powershell
   python -m http.server 8000 --directory interfaz
   ```

   Si Windows no reconoce `python`, prueba `py -m http.server 8000 --directory interfaz`.
4. En el navegador abre `http://localhost:8000`.
5. Para detener el servidor, vuelve a la terminal y pulsa `Ctrl+C`.

## Qué incluye

- Resumen de la muestra y cifras de resultados.
- Dataset y distribución de clases.
- Comparación interactiva entre E1 y E3, separada por tarea.
- Laboratorio de vista previa local de imágenes.
- Metodología, alcance real del proyecto y preguntas para defensa.

## Importante: inferencia no activada

Esta versión no distribuye los checkpoints `.keras` entrenados. Por eso el laboratorio puede previsualizar una imagen, pero no puede clasificar una imagen nueva. El botón está deshabilitado de forma intencional y la interfaz lo indica claramente. Las cifras E1/E3 que aparecen son las métricas reales de los ensayos existentes, no predicciones de una imagen cargada.

La interfaz no necesita instalar paquetes Python ni TensorFlow para ejecutarse; basta Python con su servidor HTTP estándar.
