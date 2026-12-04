# Agrupa obras por semejanza visual sin usar sus etiquetas durante el ajuste.
from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parent
METADATA = ROOT / "datos" / "metadata.csv"
OUTPUT = ROOT / "salidas" / "no_supervisado_tecnica"
SEED = 42
IMAGE_SIZE = 224
BATCH_SIZE = 16

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("arte_ia.clustering")


def load_image(path: tf.Tensor) -> tf.Tensor:
    """Lee una imagen RGB y la ajusta sin deformar la proporción."""
    raw = tf.io.read_file(path)
    image = tf.io.decode_image(raw, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize_with_pad(image, IMAGE_SIZE, IMAGE_SIZE)
    return tf.keras.applications.mobilenet_v2.preprocess_input(image)


def main() -> None:
    if not METADATA.exists():
        raise SystemExit(f"No encuentro la metadata: {METADATA}")

    data = pd.read_csv(METADATA)
    data = data.dropna(subset=["tecnica", "ruta"]).copy()
    data["ruta_local"] = data["ruta"].map(lambda p: str(ROOT / "datos" / p))
    data = data[data["ruta_local"].map(lambda p: Path(p).is_file())].reset_index(drop=True)
    if len(data) < 20:
        raise SystemExit("Hay muy pocas imágenes etiquetadas para un análisis de agrupamiento.")

    log.info("Extrayendo rasgos visuales de %d imágenes con MobileNetV2 congelada", len(data))
    encoder = tf.keras.applications.MobileNetV2(
        include_top=False, weights="imagenet", pooling="avg",
        input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
    )
    paths = tf.constant(data["ruta_local"].tolist())
    images = tf.data.Dataset.from_tensor_slices(paths)
    images = images.map(load_image, num_parallel_calls=2).batch(BATCH_SIZE).prefetch(2)
    features = encoder.predict(images, verbose=1)
    features = normalize(features)

    # Se escoge k por cohesión/separación visual, sin consultar la columna de técnica.
    scores = []
    candidates = range(2, min(9, len(data) - 1))
    for k in candidates:
        km = KMeans(n_clusters=k, random_state=SEED, n_init=20)
        labels = km.fit_predict(features)
        score = float(silhouette_score(features, labels, metric="euclidean"))
        scores.append({"k": int(k), "silhouette": score})
        log.info("k=%d, silhouette=%.4f", k, score)

    best_k = max(scores, key=lambda row: row["silhouette"])["k"]
    final = KMeans(n_clusters=best_k, random_state=SEED, n_init=20)
    clusters = final.fit_predict(features)
    data["cluster"] = clusters

    # Las etiquetas se usan solo aquí, después del ajuste, para auditar los grupos.
    ari = float(adjusted_rand_score(data["tecnica"], clusters))
    nmi = float(normalized_mutual_info_score(data["tecnica"], clusters))
    silhouette = float(silhouette_score(features, clusters, metric="euclidean"))

    OUTPUT.mkdir(parents=True, exist_ok=True)
    data[["obra_id", "titulo", "artista", "tecnica", "ruta", "cluster"]].to_csv(
        OUTPUT / "asignaciones_clusters.csv", index=False
    )
    joblib.dump(final, OUTPUT / "kmeans_model.joblib")
    pd.crosstab(data["cluster"], data["tecnica"]).to_csv(OUTPUT / "cruce_clusters_tecnica.csv")
    report = {
        "metodo": "KMeans sobre embeddings visuales MobileNetV2 congelada de ImageNet",
        "aprendizaje": "no supervisado; no usa etiquetas en ajuste ni selección de k",
        "n_imagenes": int(len(data)),
        "dimensiones_embedding": int(features.shape[1]),
        "k_seleccionado_por_silhouette": int(best_k),
        "silhouette_final": silhouette,
        "ari_vs_tecnica_solo_auditoria": ari,
        "nmi_vs_tecnica_solo_auditoria": nmi,
        "semilla": SEED,
        "candidatos_k": scores,
        "advertencia": "Los identificadores de cluster no son nombres de técnicas ni predicciones supervisadas.",
    }
    (OUTPUT / "metricas.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    coords = PCA(n_components=2, random_state=SEED).fit_transform(features)
    fig, ax = plt.subplots(figsize=(9, 6))
    scatter = ax.scatter(coords[:, 0], coords[:, 1], c=clusters, cmap="tab10", s=24, alpha=.8)
    ax.set_title(f"Agrupamiento visual K-Means · k={best_k}")
    ax.set_xlabel("Componente principal 1")
    ax.set_ylabel("Componente principal 2")
    ax.grid(alpha=.15)
    legend = ax.legend(*scatter.legend_elements(), title="Cluster", loc="best")
    ax.add_artist(legend)
    fig.tight_layout()
    fig.savefig(OUTPUT / "mapa_clusters_pca.png", dpi=170)
    plt.close(fig)

    log.info("Clustering terminado: %s", json.dumps(report, ensure_ascii=False))
    log.info("Salidas guardadas en %s", OUTPUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
