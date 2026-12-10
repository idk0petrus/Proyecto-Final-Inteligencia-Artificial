# -*- coding: utf-8 -*-
"""Comparación reproducible de cuatro clasificadores de árboles.

Paradigma: aprendizaje supervisado. X son embeddings de imagen MobileNetV2
preentrenada en ImageNet y congelada; y es pintor o técnica (dos tareas separadas).
El conjunto de prueba no interviene en ajuste ni selección de hiperparámetros.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, Iterable, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, top_k_accuracy_score)
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "datos"
OUT_DIR = ROOT / "salidas" / "comparacion_arboles"
SEED = 42
TASKS = {
    "pintor": ("artista", ROOT / "salidas" / "splits_pintor.csv"),
    "tecnica": ("tecnica", ROOT / "salidas" / "splits_tecnica.csv"),
}
LOG = logging.getLogger("comparacion_arboles")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tarea", choices=("ambas", "pintor", "tecnica"), default="ambas")
    parser.add_argument("--rehacer-embeddings", action="store_true",
                        help="vuelve a extraer los embeddings, aunque exista caché")
    parser.add_argument("--lote", type=int, default=16)
    return parser.parse_args()


def load_tensorflow():
    """Importación diferida: permite probar clasificadores sin cargar TF."""
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("Falta TensorFlow. Instala dependencias con: pip install -r requirements.txt") from exc
    return tf


def image_embedding_extractor():
    """MobileNetV2 congelada; no se ajusta con etiquetas de este proyecto."""
    tf = load_tensorflow()
    bundled_weights = ROOT / "modelos" / "mobilenet_v2_imagenet_no_top.h5"
    weights = str(bundled_weights) if bundled_weights.is_file() else "imagenet"
    try:
        encoder = tf.keras.applications.MobileNetV2(
            include_top=False, weights=weights, pooling="avg", input_shape=(224, 224, 3)
        )
    except Exception as exc:
        raise RuntimeError(
            "No se pudieron cargar los pesos MobileNetV2. Verifica que modelos/" 
            "mobilenet_v2_imagenet_no_top.h5 esté incluido o, si se eliminó, que haya internet "
            "para descargar los pesos ImageNet."
        ) from exc
    encoder.trainable = False
    return tf, encoder


def _decode_and_resize(path, tf):
    image = tf.io.read_file(path)
    image = tf.io.decode_image(image, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize_with_pad(image, 224, 224)
    return tf.keras.applications.mobilenet_v2.preprocess_input(image)


def load_or_extract_embeddings(paths: Iterable[str], cache: Path, batch_size: int = 16,
                               force: bool = False) -> Tuple[Dict[str, np.ndarray], str]:
    """Devuelve rutas→vectores; caché identificada por las rutas exactas usadas."""
    ordered = sorted(set(str(Path(p).resolve()) for p in paths))
    if not ordered:
        raise ValueError("No hay imágenes para extraer características.")
    signatures = [f"{Path(p).stat().st_size}:{Path(p).stat().st_mtime_ns}" for p in ordered]
    if cache.exists() and not force:
        try:
            saved = np.load(cache, allow_pickle=False)
            saved_paths = saved["paths"].astype(str).tolist()
            saved_signatures = saved["signatures"].astype(str).tolist()
            if saved_paths == ordered and saved_signatures == signatures:
                feats = saved["features"].astype(np.float32)
                if feats.ndim == 2 and len(feats) == len(ordered) and np.isfinite(feats).all():
                    return dict(zip(ordered, feats)), "cache"
        except (OSError, ValueError, KeyError):
            LOG.warning("Caché de embeddings inválida; se recalculará.")

    tf, encoder = image_embedding_extractor()
    path_tensor = tf.constant(ordered)
    ds = tf.data.Dataset.from_tensor_slices(path_tensor)
    ds = ds.map(lambda p: _decode_and_resize(p, tf), num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    features = encoder.predict(ds, verbose=1).astype(np.float32)
    if features.shape != (len(ordered), 1280) or not np.isfinite(features).all():
        raise RuntimeError(f"Dimensión/valores inesperados en embeddings: {features.shape}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, paths=np.asarray(ordered), signatures=np.asarray(signatures), features=features)
    return dict(zip(ordered, features)), "extraidos"


def make_estimators(seed: int = SEED):
    """Cuatro algoritmos de árboles, con complejidad moderada para muestra pequeña."""
    return {
        "DecisionTree": DecisionTreeClassifier(
            criterion="gini", max_depth=6, min_samples_leaf=3, class_weight="balanced", random_state=seed
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, max_features="sqrt", min_samples_leaf=2,
            class_weight="balanced_subsample", n_jobs=-1, random_state=seed
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=300, max_features="sqrt", min_samples_leaf=2,
            class_weight="balanced", n_jobs=-1, random_state=seed
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.06, max_leaf_nodes=15, l2_regularization=1.0,
            # La muestra de pintor es pequeña: el split interno por defecto no tiene
            # suficientes filas por clase para early stopping de HistGradientBoosting.
            early_stopping=False, random_state=seed
        ),
    }


def _metrics(model, X, y, labels):
    pred = model.predict(X)
    result = {
        "n": int(len(y)),
        "accuracy_top1": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
    }
    if hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(X)
            result["accuracy_top3"] = float(top_k_accuracy_score(
                y, proba, k=min(3, len(model.classes_)), labels=model.classes_
            ))
        except ValueError:
            result["accuracy_top3"] = None
    return pred, result


def _load_task(task: str):
    col, split_path = TASKS[task]
    if not split_path.is_file():
        raise FileNotFoundError(f"No existe el split {split_path}. Ejecuta primero los experimentos de preparación/entrenamiento.")
    df = pd.read_csv(split_path)
    if not {col, "ruta", "split"}.issubset(df.columns):
        raise ValueError(f"El split {split_path.name} no tiene columnas necesarias ({col}, ruta, split).")
    df = df.dropna(subset=[col, "ruta", "split"]).copy()
    df["ruta_abs"] = df["ruta"].map(lambda p: str((DATA_DIR / str(p)).resolve()))
    missing = df.loc[~df["ruta_abs"].map(lambda p: Path(p).is_file()), "ruta_abs"].tolist()
    if missing:
        raise FileNotFoundError(f"Faltan {len(missing)} imágenes. Primera ruta: {missing[0]}")
    if not set(df["split"].astype(str)).issubset({"train", "val", "test"}):
        raise ValueError("Se encontraron nombres de partición inesperados; se esperan train/val/test.")
    return df.reset_index(drop=True), col


def _save_cm(y_true, y_pred, labels, out: Path, task: str, model_name: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(out / f"{task}_{model_name}_confusion.csv", encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(max(6, len(labels) * .62), max(5, len(labels) * .55)))
    ax.imshow(cm, cmap="Blues")
    ax.set_title(f"{task.capitalize()} · {model_name} · test")
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Real")
    ax.set_xticks(range(len(labels)), labels=labels, rotation=75, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), labels=labels, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / f"{task}_{model_name}_confusion.png", dpi=150)
    plt.close(fig)


def run_task(task: str, embeddings: Dict[str, np.ndarray], out: Path):
    df, col = _load_task(task)
    labels = sorted(df[col].astype(str).unique().tolist())
    result_rows = []
    for model_name, model in make_estimators().items():
        subsets = {name: df[df["split"].astype(str) == name] for name in ("train", "val", "test")}
        if any(part.empty for part in subsets.values()):
            raise ValueError(f"La tarea {task} tiene una partición vacía.")
        train = subsets["train"]
        X_train = np.stack([embeddings[p] for p in train["ruta_abs"]])
        y_train = train[col].astype(str).to_numpy()
        present = np.unique(y_train)
        if len(present) < 2:
            raise ValueError(f"El conjunto train de {task} contiene menos de dos clases.")
        if isinstance(model, HistGradientBoostingClassifier):
            sample_weight = compute_sample_weight(class_weight="balanced", y=y_train)
            model.fit(X_train, y_train, sample_weight=sample_weight)
        else:
            model.fit(X_train, y_train)

        val = subsets["val"]
        X_val = np.stack([embeddings[p] for p in val["ruta_abs"]])
        y_val = val[col].astype(str).to_numpy()
        _, val_metrics = _metrics(model, X_val, y_val, labels)

        test = subsets["test"]
        X_test = np.stack([embeddings[p] for p in test["ruta_abs"]])
        y_test = test[col].astype(str).to_numpy()
        pred, test_metrics = _metrics(model, X_test, y_test, labels)
        majority_label = str(train[col].astype(str).value_counts().idxmax())
        baseline_pred = np.full(len(y_test), majority_label, dtype=object)
        baseline_accuracy = float(accuracy_score(y_test, baseline_pred))
        report = classification_report(y_test, pred, labels=labels, output_dict=True, zero_division=0)
        result_rows.append({"tarea": task, "algoritmo": model_name,
                            "validacion_macro_f1": val_metrics["macro_f1"],
                            "test_baseline_mayoritario_accuracy": baseline_accuracy,
                            **{f"test_{k}": v for k, v in test_metrics.items()}})
        task_out = out / task
        task_out.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": model, "classes": list(model.classes_), "task": task,
                     "feature_extractor": "MobileNetV2 ImageNet congelada; include_top=False; pooling=avg",
                     "embedding_dim": int(X_train.shape[1]), "seed": SEED},
                    task_out / f"{model_name}.joblib")
        pd.DataFrame({"ruta": test["ruta"].tolist(), "y_real": y_test,
                      "y_pred": pred}).to_csv(task_out / f"{model_name}_predicciones_test.csv", index=False, encoding="utf-8-sig")
        (task_out / f"{model_name}_reporte_test.json").write_text(
            json.dumps({"validacion": val_metrics, "test": test_metrics, "por_clase": report},
                       ensure_ascii=False, indent=2), encoding="utf-8")
        _save_cm(y_test, pred, labels, task_out, task, model_name)
        LOG.info("%s / %s: val macro-F1=%.3f; test macro-F1=%.3f",
                 task, model_name, val_metrics["macro_f1"], test_metrics["macro_f1"])
    return result_rows


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    tasks = ("pintor", "tecnica") if args.tarea == "ambas" else (args.tarea,)
    frames = {t: _load_task(t)[0] for t in tasks}
    all_paths = [p for frame in frames.values() for p in frame["ruta_abs"].tolist()]
    features, source = load_or_extract_embeddings(
        all_paths, ROOT / "salidas" / "cache_embeddings_mobilenetv2.npz", args.lote, args.rehacer_embeddings
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for task in tasks:
        rows.extend(run_task(task, features, OUT_DIR))
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT_DIR / "resumen_comparacion.csv", index=False, encoding="utf-8-sig")
    metadata = {
        "paradigma": "aprendizaje supervisado",
        "X": "embedding visual de 1280 rasgos de MobileNetV2 preentrenada en ImageNet y congelada",
        "y": {"pintor": "artista", "tecnica": "tecnica"},
        "algoritmos": list(make_estimators().keys()),
        "fuente_embeddings": source,
        "seleccion": "no se ajustan hiperparámetros con test; se reporta validación y prueba",
        "semilla": SEED,
        "resultados": rows,
        "nota": "Las métricas describen esta muestra; no validan generalización ni autenticidad de obras."
    }
    (OUT_DIR / "resumen_comparacion.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))
    print(f"\nResultados guardados en: {OUT_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
