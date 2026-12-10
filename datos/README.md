# Datos del proyecto

El ZIP trae una copia de trabajo de 472 imágenes y `metadata.csv`, además de `resumen_datos.json`. La carpeta se puede regenerar o ampliar con `src/01_preparar_datos.py`; el programa guarda metadatos y progreso para reanudar una descarga.

La fuente configurada es la API pública del Art Institute of Chicago. El filtro del programa mantiene registros marcados como dominio público; consulta las condiciones y la licencia en https://www.artic.edu/terms y registra la fecha de consulta en el informe.

Antes de comparar experimentos, conserva la misma descarga y revisa los recuentos por etiqueta en `resumen_datos.json`. El CSV de metadatos contiene rutas relativas a esta carpeta. En una recolección nueva, comprueba si las cinco técnicas objetivo tienen suficientes imágenes. No rellenes una clase ausente con ejemplos fabricados.
