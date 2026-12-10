# Pesos preentrenados incluidos

`mobilenet_v2_imagenet_no_top.h5` contiene los pesos oficiales de MobileNetV2 preentrenada en ImageNet, sin la cabeza de clasificación. Se utiliza congelada únicamente como extractor de embeddings visuales en `src/06_comparar_arboles.py`; no se ajusta con las etiquetas locales.

- Fuente: Keras Applications / TensorFlow, MobileNetV2, configuración 1.0 y entrada 224×224, pesos `no_top`.
- Descarga oficial equivalente: `https://storage.googleapis.com/tensorflow/keras-applications/mobilenet_v2/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224_no_top.h5`
- SHA-256: `f8aff69536bd77a692c594f559c798c19bf7f3f36668fc9fa00b21c6aab4797c`
- Licencia/uso: revisar los términos aplicables de TensorFlow/Keras Applications y de ImageNet antes de redistribuir fuera de este proyecto académico.

Se incluye el archivo para que la extracción de características no dependa de descargar esos pesos al ejecutar el experimento. Las dependencias de Python sí deben instalarse en el entorno del usuario.
