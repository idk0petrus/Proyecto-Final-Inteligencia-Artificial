# Servidor local de la aplicación: interfaz web y predicción real con los modelos incluidos.
from __future__ import annotations

import base64
import json
import logging
import os
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "interfaz"
RUNS = {
    "pintor": ROOT / "salidas" / "modelo_app_pintor_cpu",
    "tecnica": ROOT / "salidas" / "modelo_app_tecnica_cpu",
}
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MODELS: dict[str, dict] = {}
BACKEND_ERROR = None


def load_models() -> None:
    """Carga checkpoints locales. Si faltan dependencias, la web aún sirve sus páginas."""
    global BACKEND_ERROR
    try:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf

        for task, folder in RUNS.items():
            model_path = folder / "modelo_final.keras"
            classes_path = folder / "clases.json"
            if not model_path.exists() or not classes_path.exists():
                raise FileNotFoundError(f"Faltan los archivos de modelo para {task}: {folder}")
            model = tf.keras.models.load_model(model_path, compile=False)
            classes = json.loads(classes_path.read_text(encoding="utf-8"))
            MODELS[task] = {"model": model, "classes": classes, "tf": tf}
        logging.info("Modelos listos: %s", ", ".join(MODELS))
    except Exception as exc:  # El panel informativo seguirá disponible aunque no cargue TensorFlow.
        BACKEND_ERROR = str(exc)
        logging.exception("No fue posible cargar los modelos locales")


class AtelierHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB), **kwargs)

    def log_message(self, fmt, *args):
        logging.info("%s - %s", self.address_string(), fmt % args)

    def send_json(self, status: int, body: dict) -> None:
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/health":
            self.send_json(200, {
                "ready": len(MODELS) == len(RUNS),
                "tasks": sorted(MODELS),
                "device": "CPU",
                "message": "Modelos locales cargados." if len(MODELS) == len(RUNS)
                           else "Vista informativa disponible; revisa TensorFlow y los checkpoints.",
            })
            return
        if path == "/":
            self.path = "/index.html"
        return super().do_GET()

    def do_POST(self):
        if urlparse(self.path).path != "/api/predict":
            self.send_json(404, {"error": "Ruta no encontrada."})
            return
        if not self.headers.get("Content-Type", "").startswith("application/json"):
            self.send_json(415, {"error": "Envía la imagen como JSON con contenido base64."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_IMAGE_BYTES * 2:
                self.send_json(413, {"error": "La imagen supera el tamaño permitido de 8 MB."})
                return
            payload = json.loads(self.rfile.read(length))
            task = payload.get("task")
            if task not in RUNS:
                self.send_json(400, {"error": "Tarea no válida. Usa pintor o tecnica."})
                return
            if task not in MODELS:
                self.send_json(503, {"error": "El modelo no está cargado. Revisa dependencias y archivos."})
                return
            encoded = payload.get("image", "")
            if "," in encoded:
                encoded = encoded.split(",", 1)[1]
            image_bytes = base64.b64decode(encoded, validate=True)
            if not image_bytes or len(image_bytes) > MAX_IMAGE_BYTES:
                self.send_json(413, {"error": "Imagen vacía o superior a 8 MB."})
                return
            bundle = MODELS[task]
            tf = bundle["tf"]
            # Mantiene el preprocesamiento de evaluación: padding a 256 y recorte central 224.
            image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
            image.set_shape([None, None, 3])
            image = tf.image.resize_with_pad(image, 256, 256)
            image = tf.image.crop_to_bounding_box(image, 16, 16, 224, 224)
            probabilities = bundle["model"].predict(tf.expand_dims(image, 0), verbose=0)[0]
            ranked = probabilities.argsort()[::-1][:min(3, len(bundle["classes"]))]
            items = [
                {"label": str(bundle["classes"][int(idx)]), "score": float(probabilities[idx])}
                for idx in ranked
            ]
            self.send_json(200, {
                "task": task,
                "predictions": items,
                "caveat": "Sugerencia automática del modelo; no verifica autoría, técnica material ni autenticidad.",
                "model": "MobileNetV2, entrenamiento local CPU",
            })
        except (ValueError, json.JSONDecodeError) as exc:
            self.send_json(400, {"error": f"No se pudo leer la solicitud o imagen: {exc}"})
        except Exception as exc:
            logging.exception("Falló la inferencia")
            self.send_json(500, {"error": f"No se pudo clasificar esta imagen: {exc}"})


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    load_models()
    port = int(os.environ.get("PORT", "8000"))
    server = ThreadingHTTPServer(("0.0.0.0", port), AtelierHandler)
    logging.info("Atelier IA listo en http://0.0.0.0:%s", port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logging.info("Servidor detenido por el usuario.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
