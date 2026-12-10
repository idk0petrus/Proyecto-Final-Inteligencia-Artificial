# -*- coding: utf-8 -*-
"""
common.py — utilidades compartidas del proyecto «Pintor y técnica de obras de arte».

Contiene:
  * carga de metadatos y splits estratificados AGRUPADOS por obra (sin fuga);
  * tf.data (lectura, redimensionado, versión en grises);
  * modelos: baseline CNN, MobileNetV2 y EfficientNetB0 (transferencia de aprendizaje);
  * entrenamiento en dos fases (backbone congelado -> fine-tuning);
  * evaluación: top-1, top-3, macro-F1, exactitud balanceada, matriz de confusión;
  * guardado de modelo, splits, clases, configuración y predicciones.

Conexión con AIMA 4.ª ed.: cap. 19 (aprendizaje supervisado, validación),
cap. 22 (CNN, regularización, transfer learning), cap. 27 (clasificación de imágenes).

Requisitos: tensorflow>=2.12, scikit-learn, pandas, matplotlib, pillow.
"""
import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import matplotlib

matplotlib.use("Agg")  # sin pantalla (Colab, Kaggle, servidor)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras
from tensorflow.keras import layers

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("arte_ia")

# Memoria GPU: crecimiento progresivo. Sin esto TensorFlow se adueña de toda la VRAM
# al primer uso y un segundo proceso (u otra celda del cuaderno) se queda sin memoria.
for _gpu in tf.config.list_physical_devices("GPU"):
    try:
        tf.config.experimental.set_memory_growth(_gpu, True)
    except (RuntimeError, ValueError):
        pass  # ya se inicializó: se ignora

SEMILLA_SPLIT = 42   # semilla FIJA de los splits: misma partición en todos los experimentos
IMG = 224            # tamaño de entrada de la red
IMG_CARGA = 256      # tamaño tras redimensionar; luego se recorta a IMG
COL_ETIQUETA = {"pintor": "artista", "tecnica": "tecnica"}  # tarea -> columna del CSV
COLUMNAS_OBLIGATORIAS = {"obra_id", "ruta", "artista", "tecnica"}


# ----------------------------------------------------------------------------
# Argumentos de línea de comandos (compartidos por 02 y 03)
# ----------------------------------------------------------------------------
def parser_entrenamiento(tarea: str) -> argparse.ArgumentParser:
    """Parser compartido por 02_entrenar_pintor.py y 03_entrenar_tecnica.py."""
    p = argparse.ArgumentParser(description=f"Entrena y evalúa el clasificador de {tarea}")
    p.add_argument("--metadata", default="datos/metadata.csv")
    p.add_argument("--dir-datos", default="datos", help="carpeta base de las rutas de imagen")
    p.add_argument("--salida", default="salidas")
    p.add_argument("--nombre", default=None, help="nombre de la corrida (p. ej. E3_pintor)")
    p.add_argument("--modelo", choices=["baseline", "mobilenetv2", "efficientnetb0"],
                   default="mobilenetv2")
    p.add_argument("--solo-congelado", action="store_true", help="solo fase 1 (backbone congelado)")
    p.add_argument("--sin-augment", action="store_true", help="desactiva la data augmentation")
    p.add_argument("--gris", action="store_true", help="escala de grises (replicada a 3 canales)")
    p.add_argument("--split-por-artista", action="store_true",
                   help="(solo técnica) splits disjuntos por artista: experimento E7")
    p.add_argument("--rehacer-splits", action="store_true")
    p.add_argument("--muestra", type=int, default=0, help="usa solo N filas (corrida de humo)")
    p.add_argument("--top-artistas", type=int, default=10, help="número de pintores más frecuentes usados en la tarea de autor")
    p.add_argument("--lote", type=int, default=32)
    p.add_argument("--epocas-baseline", type=int, default=30)
    p.add_argument("--epocas-cabeza", type=int, default=10)
    p.add_argument("--epocas-ft", type=int, default=10)
    p.add_argument("--lr-baseline", type=float, default=1e-3)
    p.add_argument("--lr-cabeza", type=float, default=1e-3)
    p.add_argument("--lr-ft", type=float, default=1e-5)
    p.add_argument("--descongelar", type=int, default=30,
                   help="n.º de capas finales del backbone a ajustar en la fase 2")
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--semilla", type=int, default=42, help="semilla de entrenamiento (no cambia los splits)")
    return p


# ----------------------------------------------------------------------------
# Datos y splits
# ----------------------------------------------------------------------------
def cargar_metadata(ruta_csv: Union[str, Path], dir_datos: Union[str, Path]) -> pd.DataFrame:
    """Lee metadata.csv y descarta las filas cuya imagen no existe en disco."""
    df = pd.read_csv(ruta_csv)
    faltan = COLUMNAS_OBLIGATORIAS - set(df.columns)
    if faltan:
        raise SystemExit(f"{ruta_csv} no tiene las columnas obligatorias: {sorted(faltan)}")
    if "artista_original" not in df.columns:
        df["artista_original"] = df["artista"]
    existe = df["ruta"].map(lambda r: (Path(dir_datos) / str(r)).exists())
    if not existe.all():
        log.warning("%d imágenes no existen en disco; se descartan.", int((~existe).sum()))
    return df[existe].reset_index(drop=True)


def preparar_splits(df: pd.DataFrame, tarea: str, ruta_splits: Union[str, Path],
                    por_artista: bool = False, rehacer: bool = False,
                    min_ejemplos: int = 6, relajar: bool = False) -> pd.DataFrame:
    """Splits ≈70/14/17 (train/val/test), ESTRATIFICADOS por etiqueta y AGRUPADOS por obra.

    Con por_artista=True (solo técnica) el grupo es el artista: ningún artista aparece en
    dos splits. Se guarda un CSV y se reutiliza en todos los experimentos de la tarea.

    Requisitos:
      * al menos 6 grupos (obras/artistas) con etiqueta;
      * al menos `min_ejemplos` (6) en la clase MENOS FRECUENTE: StratifiedGroupKFold con
        6 pliegues necesita ≥6 por clase, si no un pliegue sale vacío y el reparto queda
        inutilizable. Si no se cumple se lanza SystemExit con mensaje accionable.

    Con relajar=True (solo la corrida de humo, --muestra) no se aborta: se bajan los pliegues
    a 2 y se avisa con WARNING. Nunca se parte en silencio con un reparto roto.
    """
    ruta_splits = Path(ruta_splits)
    col = COL_ETIQUETA[tarea]
    d = df[df[col].notna() & (df[col].astype(str).str.len() > 0)].reset_index(drop=True)
    if por_artista and tarea == "tecnica":
        d["_grupo"] = d["artista_original"].fillna(d["obra_id"]).astype(str)
    else:
        d["_grupo"] = d["obra_id"].astype(str)
    if ruta_splits.exists() and not rehacer:
        anterior = pd.read_csv(ruta_splits)
        claves = {"obra_id", col, "split"}
        if claves.issubset(anterior.columns):
            actuales = set(zip(d["obra_id"].astype(str), d[col].astype(str)))
            guardadas = set(zip(anterior["obra_id"].astype(str), anterior[col].astype(str)))
            if por_artista and "artista_original" in anterior.columns:
                actuales = set(zip(d["obra_id"].astype(str), d[col].astype(str),
                                   d["artista_original"].fillna("").astype(str)))
                guardadas = set(zip(anterior["obra_id"].astype(str), anterior[col].astype(str),
                                    anterior["artista_original"].fillna("").astype(str)))
            if actuales == guardadas:
                log.info("Reutilizando splits guardados: %s", ruta_splits)
                return anterior
        log.warning("Los splits guardados no corresponden a estas filas/clases; se volverán a crear.")

    n_grupos = d["_grupo"].nunique()
    if n_grupos < 6:
        raise SystemExit(
            f"Solo hay {n_grupos} grupos ({'artistas' if por_artista else 'obras'}) con etiqueta de «{col}»; "
            "se necesitan al menos 6 para partir en train/val/test. Descarga más datos o, "
            "para E7, verifica que haya suficientes artistas distintos.")

    if por_artista and tarea == "tecnica":
        grupos_por_clase = d.groupby(col)["_grupo"].nunique()
        pocos = grupos_por_clase[grupos_por_clase < 6]
        if len(pocos):
            detalle = ", ".join(f"{k}: {v} artistas" for k, v in pocos.items())
            raise SystemExit("E7 necesita al menos seis artistas distintos por técnica para "
                             f"una separación estratificada; insuficientes: {detalle}. "
                             "Aumenta los datos o informa esta limitación sin presentar E7 como comparable.")

    n_pliegues = 6
    conteo = d[col].value_counts()
    clase_min, n_min = conteo.idxmin(), int(conteo.min())
    if n_min < min_ejemplos:
        if not relajar:
            raise SystemExit(
                f"La clase menos frecuente de «{col}» («{clase_min}») tiene solo {n_min} ejemplos "
                f"y se necesitan al menos {min_ejemplos} para estratificar en {n_pliegues} pliegues. "
                "Descarga más páginas, baja --min-por-tecnica / --min-obras-artista en 01_preparar_datos.py "
                "o, si la clase es residual, deja que 01 la descarte.")
        n_pliegues = max(2, min(6, n_min))
        log.warning("Corrida de humo: la clase «%s» tiene solo %d ejemplos; se usan %d pliegues "
                    "en vez de 6 para poder partir igualmente.", clase_min, n_min, n_pliegues)

    # Busca una partición con todas las clases presentes en cada conjunto.
    particion = None
    mejor_puntuacion = float("inf")
    proporciones_objetivo = {"train": 0.70, "val": 0.14, "test": 0.16}
    conteo_total = d[col].value_counts()
    for semilla in range(SEMILLA_SPLIT, SEMILLA_SPLIT + 12):
        try:
            sgkf = StratifiedGroupKFold(n_splits=n_pliegues, shuffle=True, random_state=semilla)
            for idx_tv, idx_test in sgkf.split(d, d[col], d["_grupo"]):
                tv = d.iloc[idx_tv]
                n2 = max(2, min(n_pliegues, int(tv[col].value_counts().min())))
                sgkf2 = StratifiedGroupKFold(n_splits=n2, shuffle=True, random_state=semilla + 1)
                clases_todas = set(d[col])
                for idx_train_rel, idx_val_rel in sgkf2.split(tv, tv[col], tv["_grupo"]):
                    candidatos = {
                        "train": set(tv.iloc[idx_train_rel][col]),
                        "val": set(tv.iloc[idx_val_rel][col]),
                        "test": set(d.iloc[idx_test][col]),
                    }
                    if not all(candidatos[parte] == clases_todas for parte in ("train", "val", "test")):
                        continue
                    partes_datos = {
                        "train": tv.iloc[idx_train_rel],
                        "val": tv.iloc[idx_val_rel],
                        "test": d.iloc[idx_test],
                    }
                    puntuacion = 0.0
                    for parte, subset in partes_datos.items():
                        puntuacion += 2 * abs(len(subset) / len(d) - proporciones_objetivo[parte])
                        conteo_parte = subset[col].value_counts()
                        puntuacion += sum(abs(float(conteo_parte.get(clase, 0)) / int(conteo_total[clase])
                                                  - proporciones_objetivo[parte])
                                          for clase in clases_todas) / len(clases_todas)
                    if puntuacion < mejor_puntuacion:
                        mejor_puntuacion = puntuacion
                        particion = (tv.copy(), idx_train_rel.copy(), idx_val_rel.copy(), idx_test.copy())
        except ValueError:
            continue
    if particion is None:
        raise SystemExit("No se encontró una partición válida con todas las clases en train, "
                         "validación y test. Aumenta los datos por clase o reduce el número "
                         "de clases; no se guardarán splits incompletos.")
    tv, idx_train_rel, idx_val_rel, idx_test = particion
    d["split"] = "train"
    d.loc[d.index[idx_test], "split"] = "test"
    d.loc[tv.index[idx_val_rel], "split"] = "val"

    # Verificación de fuga: ningún grupo en dos splits
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        comun = set(d.loc[d["split"] == a, "_grupo"]) & set(d.loc[d["split"] == b, "_grupo"])
        assert not comun, f"Fuga de grupos entre {a} y {b}: {list(comun)[:5]}"

    d = d.drop(columns="_grupo")
    d.to_csv(ruta_splits, index=False)
    return d


def _leer_imagen(ruta: str, etiqueta: int, gris: bool,
                 recorte_aleatorio: bool) -> Tuple[tf.Tensor, int]:
    img = tf.io.read_file(ruta)
    img = tf.io.decode_image(img, channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    # resize_with_pad conserva la proporción (bandas laterales negras) y NO deforma la
    # pintura; un resize directo a (256, 256) estira las obras no cuadradas.
    img = tf.image.resize_with_pad(img, IMG_CARGA, IMG_CARGA)  # float32 en [0, 255]
    # Recorte a IMG (224 px): aleatorio en entrenamiento (jitter) y central en el resto.
    # Se hace AQUÍ y no dentro del modelo porque en Keras 3 la capa RandomCrop no
    # recorta cuando training=False: en la validación el backbone recibiría 256 px y
    # el entrenamiento fallaría.
    if recorte_aleatorio:
        img = tf.image.random_crop(img, [IMG, IMG, 3])
    else:
        desf = (IMG_CARGA - IMG) // 2
        img = tf.image.crop_to_bounding_box(img, desf, desf, IMG, IMG)
    if gris:
        img = tf.image.grayscale_to_rgb(tf.image.rgb_to_grayscale(img))
    return img, etiqueta


def construir_dataset(df_split: pd.DataFrame, col: str, clase_a_id: Dict[str, int],
                      dir_datos: Union[str, Path], lote: int, entrenamiento: bool,
                      gris: bool, semilla: int,
                      sin_augment: bool = False) -> tf.data.Dataset:
    """tf.data: rutas -> imagen (IMG x IMG) -> batch. Solo el train se baraja.

    El recorte aleatorio solo se aplica en el split de entrenamiento y nunca con
    --sin-augment (así la comparación E2 es justa: sin ninguna aumentación)."""
    rutas = [str(Path(dir_datos) / r) for r in df_split["ruta"]]
    y = df_split[col].map(clase_a_id).astype("int32").values
    ds = tf.data.Dataset.from_tensor_slices((rutas, y))
    if entrenamiento:
        ds = ds.shuffle(len(rutas), seed=semilla, reshuffle_each_iteration=True)
    aleatorio = entrenamiento and not sin_augment
    ds = ds.map(lambda r, l: _leer_imagen(r, l, gris, aleatorio),
                num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(lote).prefetch(tf.data.AUTOTUNE)


def _muestra_estratificada(df: pd.DataFrame, col: str, n: int,
                           semilla: int = SEMILLA_SPLIT) -> pd.DataFrame:
    """Corrida de humo (~n filas) MUESTREADA POR CLASE, no al azar.

    Un muestreo simple de 400 filas deja a veces clases con menos de 6 ejemplos y, con el
    requisito de estratificación en 6 pliegues, los splits no se pueden hacer. Aquí cada
    clase aporta ~n/n_clases filas (y al menos 6 si las tiene), así la corrida de humo
    siempre llega al entrenamiento.
    """
    clases = df[col].dropna().unique()
    if len(clases) == 0:
        return df
    cuota = max(6, int(np.ceil(n / len(clases))))
    partes = [g.sample(n=min(len(g), cuota), random_state=semilla)
              for _, g in df.groupby(col) if g[col].notna().all()]
    out = pd.concat(partes) if partes else df.iloc[0:0]
    return out.sample(frac=1, random_state=semilla)  # barajar sin perder la cuota por clase


def pesos_clases(y_train: np.ndarray, n_clases: Optional[int] = None) -> Dict[int, float]:
    """Raíz de los pesos 'balanced': compensa el desbalance sin inestabilizar el entrenamiento.

    `compute_class_weight` recibe las etiquetas REALMENTE presentes en y_train (np.unique),
    así funciona tanto con etiquetas 0..n-1 como con códigos arbitrarios: el índice del
    diccionario coincide siempre con la neurona de salida correspondiente.
    n_clases es opcional y solo se usa como verificación de consistencia.
    """
    clases = np.unique(y_train)
    if n_clases is not None and len(clases) > n_clases:
        raise ValueError(f"Hay {len(clases)} etiquetas distintas en y_train y solo {n_clases} salidas.")
    pesos = compute_class_weight("balanced", classes=clases, y=y_train)
    return {int(c): float(np.sqrt(w)) for c, w in zip(clases, pesos)}


# ----------------------------------------------------------------------------
# Modelos
# ----------------------------------------------------------------------------
def capa_aumento(sin_augment: bool) -> keras.Sequential:
    """Aumento visual dentro del modelo: volteo horizontal + rotación leve
    (±3.6° con 0.01). Con --sin-augment no se aplica nada (solo queda el recorte
    central, que a este tamaño es identidad): sirve para la comparación justa E2.

    El recorte a IMG x IMG NO ocurre aquí sino en tf.data al cargar la imagen
    (aleatorio en entrenamiento, central en el resto); ver _leer_imagen.
    NO se altera el color ni el brillo: son señal para pintor y técnica.
    La rotación es pequeña a propósito: pinturas con rotaciones grandes quedan deformes
    respecto a cómo las ve el espectador (0.03 ≈ ±10.8° era demasiado)."""
    if sin_augment:
        return keras.Sequential([layers.CenterCrop(IMG, IMG)], name="recorte_centro")
    return keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.01),
    ], name="augmentation")


def construir_modelo(nombre: str, n_clases: int, sin_augment: bool,
                     dropout: float) -> Tuple[keras.Model, Optional[keras.Model]]:
    """Devuelve (modelo, backbone). backbone es None en el baseline."""
    entrada = keras.Input(shape=(IMG, IMG, 3))
    x = capa_aumento(sin_augment)(entrada)
    backbone = None

    if nombre == "baseline":
        # Baseline CNN simple, desde cero (AIMA cap. 22: capas convolucionales + pooling)
        x = layers.Rescaling(1.0 / 255)(x)
        for filtros in (32, 64, 128, 256):
            x = layers.Conv2D(filtros, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.ReLU()(x)
            x = layers.MaxPooling2D()(x)
    else:
        if nombre == "mobilenetv2":
            backbone = keras.applications.MobileNetV2(
                include_top=False, weights="imagenet", input_shape=(IMG, IMG, 3))
            x = layers.Rescaling(1.0 / 127.5, offset=-1.0)(x)  # [0,255] -> [-1,1]
        else:  # efficientnetb0 (incluye su propio rescalado; espera valores 0-255)
            backbone = keras.applications.EfficientNetB0(
                include_top=False, weights="imagenet", input_shape=(IMG, IMG, 3))
        backbone.trainable = False                # fase 1: backbone congelado
        x = backbone(x, training=False)           # BatchNorm del backbone en modo inferencia

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    salida = layers.Dense(n_clases, activation="softmax")(x)
    return keras.Model(entrada, salida, name=f"clasificador_{nombre}"), backbone


def descongelar(backbone: keras.Model, n_capas: int) -> None:
    """Fase 2: ajusta las últimas n_capas del backbone; BatchNorm sigue congelada."""
    backbone.trainable = True
    for capa in backbone.layers[:-n_capas]:
        capa.trainable = False
    for capa in backbone.layers:
        if isinstance(capa, layers.BatchNormalization):
            capa.trainable = False


def compilar(modelo: keras.Model, lr: float, n_clases: int) -> None:
    modelo.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy", keras.metrics.SparseTopKCategoricalAccuracy(k=min(3, n_clases), name="top3")],
    )


def callbacks_entrenamiento(dir_run: Union[str, Path], etapa: str) -> list:
    return [
        keras.callbacks.ModelCheckpoint(str(Path(dir_run) / f"mejor_{etapa}.keras"),
                                        monitor="val_loss", save_best_only=True),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7),
        keras.callbacks.CSVLogger(str(Path(dir_run) / f"historial_{etapa}.csv")),
    ]


# ----------------------------------------------------------------------------
# Evaluación
# ----------------------------------------------------------------------------
def predecir(modelo: keras.Model, ds: tf.data.Dataset, df_split: pd.DataFrame,
             col: str, clases: list) -> pd.DataFrame:
    """Predicciones sobre un split. df_split debe estar en el MISMO orden que ds (sin shuffle)."""
    proba = modelo.predict(ds, verbose=0)
    pred = proba.argmax(axis=1)
    top3 = np.argsort(-proba, axis=1)[:, :3]
    out = df_split.reset_index(drop=True).copy()
    out["etiqueta_real"] = out[col]
    out["etiqueta_pred"] = [clases[i] for i in pred]
    out["p_top1"] = proba.max(axis=1)
    out["top3"] = ["|".join(clases[j] for j in fila) for fila in top3]
    return out


def guardar_matriz_png(cm: np.ndarray, clases: list, ruta: Union[str, Path],
                       normalizar: bool = True) -> None:
    n = len(clases)
    cmn = cm.astype(float)
    if normalizar:
        cmn = cmn / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    lado = max(5.0, min(0.45 * n, 18.0))
    fig, ax = plt.subplots(figsize=(lado + 1, lado))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1 if normalizar else None)
    tam = 9 if n <= 12 else 6
    ax.set_xticks(range(n))
    ax.set_xticklabels(clases, rotation=90, fontsize=tam)
    ax.set_yticks(range(n))
    ax.set_yticklabels(clases, fontsize=tam)
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Real")
    if n <= 12:  # anota conteos solo si la matriz es pequeña (técnicas)
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=8,
                        color="white" if cmn[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title("Matriz de confusión (filas normalizadas)" if normalizar else "Matriz de confusión")
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def graficar_curvas(dir_run: Union[str, Path]) -> None:
    """Grafica pérdida y precisión por época desde los historiales de cada etapa
    (historial_baseline/cabeza/ft.csv) y guarda curvas_aprendizaje.png en la corrida."""
    dir_run = Path(dir_run)
    etapas = [("baseline", "desde cero"), ("cabeza", "fase 1: cabeza"),
              ("ft", "fase 2: fine-tuning")]
    curvas = []
    for archivo, nombre in etapas:
        ruta = dir_run / f"historial_{archivo}.csv"
        if ruta.exists():
            h = pd.read_csv(ruta)
            if len(h):
                curvas.append((nombre, h))
    if not curvas:
        return
    fig, ejes = plt.subplots(1, 2, figsize=(11, 4))
    for nombre, h in curvas:
        ep = (h["epoch"] + 1) if "epoch" in h else range(1, len(h) + 1)
        if "loss" in h:
            ejes[0].plot(ep, h["loss"], marker=".", label=f"{nombre} · entreno")
        if "val_loss" in h:
            ejes[0].plot(ep, h["val_loss"], marker=".", linestyle="--", label=f"{nombre} · validación")
        if "accuracy" in h:
            ejes[1].plot(ep, h["accuracy"], marker=".", label=f"{nombre} · entreno")
        if "val_accuracy" in h:
            ejes[1].plot(ep, h["val_accuracy"], marker=".", linestyle="--", label=f"{nombre} · validación")
    ejes[0].set_title("Pérdida por época")
    ejes[0].set_ylabel("loss")
    ejes[1].set_title("Precisión por época")
    ejes[1].set_ylabel("accuracy")
    for ax in ejes:
        ax.set_xlabel("Época")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"Curvas de aprendizaje — {dir_run.name}")
    fig.tight_layout()
    fig.savefig(dir_run / "curvas_aprendizaje.png", dpi=150)
    plt.close(fig)


def evaluar_predicciones(df_pred: pd.DataFrame, clases: list, dir_out: Union[str, Path],
                         tarea: str) -> Dict[str, Any]:
    """Calcula top-1, top-3, macro-F1, exactitud balanceada y guarda reporte y matriz de confusión."""
    dir_out = Path(dir_out)
    dir_out.mkdir(parents=True, exist_ok=True)
    real, pred = df_pred["etiqueta_real"], df_pred["etiqueta_pred"]

    top3 = float(np.mean([r in str(t).split("|") for r, t in zip(real, df_pred["top3"])]))
    metricas = {
        "tarea": tarea,
        "n_prueba": int(len(df_pred)),
        "n_clases": len(clases),
        "top1": float((real == pred).mean()),
        "top3": top3,
        "macro_f1": float(f1_score(real, pred, average="macro", zero_division=0)),
        "exactitud_balanceada": float(balanced_accuracy_score(real, pred)),
        "baseline_clase_mayoritaria": float(real.value_counts(normalize=True).max()),
    }
    (dir_out / "metricas_test.json").write_text(
        json.dumps(metricas, indent=2, ensure_ascii=False), encoding="utf-8")

    reporte = classification_report(real, pred, labels=clases, output_dict=True, zero_division=0)
    pd.DataFrame(reporte).T.to_csv(dir_out / "reporte_por_clase.csv")

    cm = confusion_matrix(real, pred, labels=clases)
    pd.DataFrame(cm, index=clases, columns=clases).to_csv(dir_out / "matriz_confusion.csv")
    guardar_matriz_png(cm, clases, dir_out / "matriz_confusion.png", normalizar=True)
    return metricas


# ----------------------------------------------------------------------------
# Flujo completo de entrenamiento de una tarea
# ----------------------------------------------------------------------------
def entrenar_tarea(tarea: str, args: argparse.Namespace) -> None:
    """Flujo completo de una tarea: datos -> splits -> modelo -> evaluación -> guarda todo."""
    keras.utils.set_random_seed(args.semilla)
    col = COL_ETIQUETA[tarea]
    if args.split_por_artista and tarea != "tecnica":
        raise SystemExit(
            "--split-por-artista (experimento E7) solo aplica a la tarea «tecnica». "
            "Para pintor, quita la bandera: con pintor el propio punto del experimento es "
            "que el artista sea la etiqueta, no el grupo.")
    log.info("GPU: %s", tf.config.list_physical_devices("GPU") or "ninguna (será lento)")

    df = cargar_metadata(args.metadata, args.dir_datos)
    if df[col].notna().sum() == 0:
        raise SystemExit(f"No hay etiquetas de «{col}» en {args.metadata} "
                         "(¿fuente WikiArt, que no trae técnica?).")
    if tarea == "pintor":
        frecuencia = df[col].value_counts()
        elegibles = frecuencia[frecuencia >= 6].head(args.top_artistas).index
        df = df[df[col].isin(elegibles)].copy()
        if df[col].nunique() < 2:
            raise SystemExit("Después del filtro quedan menos de dos pintores con seis obras. "
                             "Descarga más datos o revisa --top-artistas.")
        log.info("Pintores seleccionados: %s", df[col].value_counts().to_dict())
    if args.split_por_artista and tarea == "tecnica":
        antes = len(df)
        df = df[df["artista_original"].notna()].copy()
        df = df[df["artista_original"].astype(str).str.strip().ne("")].copy()
        df = df[~df["artista_original"].astype(str).str.fullmatch(
            r"(?i)(French|German|Italian|Spanish|Dutch|British|American|English|Flemish|Belgian|"
            r"Austrian|Polish|Russian|Swiss|Danish|Norwegian|Swedish|Czech|Greek|Japanese|Chinese)")].copy()
        dudosas = df["artista_original"].astype(str).str.contains(
            r"(?i)\b(attributed|workshop|studio of|follower|circle of|school of|manner of|after|copyist|imitator)\b",
            regex=True)
        df = df[~dudosas].copy()
        log.info("E7: se quitaron %d obras sin artista individual identificable.", antes - len(df))
    if args.muestra:
        df = _muestra_estratificada(df, col, args.muestra)

    # --- splits (compartidos por todos los experimentos de la tarea) ---
    por_artista = args.split_por_artista and tarea == "tecnica"
    sufijo = ("_porartista" if por_artista else "") + ("_muestra" if args.muestra else "")
    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    splits = preparar_splits(df, tarea, salida / f"splits_{tarea}{sufijo}.csv",
                             por_artista, args.rehacer_splits or bool(args.muestra),
                             min_ejemplos=6, relajar=bool(args.muestra))
    clases = sorted(splits[col].unique())
    c2i = {c: i for i, c in enumerate(clases)}
    partes = {s: splits[splits["split"] == s] for s in ("train", "val", "test")}
    vacios = [s for s, p in partes.items() if len(p) == 0]
    if vacios:
        raise SystemExit(
            f"Splits vacíos: {', '.join(vacios)}. Con {len(splits)} filas no alcanza para repartir "
            "en train/val/test. Usa una muestra más grande, descarga más datos o borra "
            "salidas/splits_*.csv para rehacer la partición.")
    faltan = set(clases) - set(partes["train"][col])
    if faltan:
        if args.muestra:
            # Corrida de humo: con tan pocas filas alguna clase pudo quedar entera fuera de
            # train; se descarta para poder comprobar el pipeline (aviso, no silencio).
            log.warning("Corrida de humo: se descartan %d clases sin ejemplos de entrenamiento: %s",
                        len(faltan), sorted(faltan))
            splits = splits[~splits[col].isin(faltan)].reset_index(drop=True)
            partes = {s: splits[splits["split"] == s] for s in ("train", "val", "test")}
            clases = sorted(splits[col].unique())
            c2i = {c: i for i, c in enumerate(clases)}
        else:
            raise SystemExit(f"Clases sin ejemplos de entrenamiento: {sorted(faltan)}. "
                             "Sube los mínimos por clase en 01_preparar_datos.py.")
    log.info("tamaños %s | clases: %d", {s: len(p) for s, p in partes.items()}, len(clases))

    # --- carpeta de la corrida ---
    if args.nombre:
        nombre = args.nombre
    else:
        modo = "scratch" if args.modelo == "baseline" else ("congelado" if args.solo_congelado else "ft")
        nombre = "_".join([tarea, args.modelo, modo, "noaug" if args.sin_augment else "aug",
                           "gris" if args.gris else "rgb"])
    dir_run = salida / nombre
    dir_run.mkdir(parents=True, exist_ok=True)
    splits.to_csv(dir_run / "splits.csv", index=False)
    (dir_run / "clases.json").write_text(json.dumps(clases, ensure_ascii=False, indent=2), encoding="utf-8")
    config = dict(vars(args))
    config.update(tarea=tarea, n_clases=len(clases))
    (dir_run / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.crosstab(splits[col], splits["split"]).to_csv(dir_run / "distribucion_splits.csv")

    # --- datasets, pesos y modelo ---
    ds = {s: construir_dataset(p, col, c2i, args.dir_datos, args.lote, s == "train",
                               args.gris, args.semilla, args.sin_augment)
          for s, p in partes.items()}
    pesos = pesos_clases(partes["train"][col].map(c2i).values, len(clases))
    modelo, backbone = construir_modelo(args.modelo, len(clases), args.sin_augment, args.dropout)
    log.info("Modelo %s: %s parámetros", args.modelo, f"{modelo.count_params():,}")

    # --- entrenamiento ---
    if args.modelo == "baseline":
        compilar(modelo, args.lr_baseline, len(clases))
        modelo.fit(ds["train"], validation_data=ds["val"], epochs=args.epocas_baseline,
                   class_weight=pesos, callbacks=callbacks_entrenamiento(dir_run, "baseline"), verbose=2)
    else:
        compilar(modelo, args.lr_cabeza, len(clases))           # fase 1: solo la cabeza
        modelo.fit(ds["train"], validation_data=ds["val"], epochs=args.epocas_cabeza,
                   class_weight=pesos, callbacks=callbacks_entrenamiento(dir_run, "cabeza"), verbose=2)
        if not args.solo_congelado:
            descongelar(backbone, args.descongelar)             # fase 2: fine-tuning
            compilar(modelo, args.lr_ft, len(clases))           # recompilar tras cambiar trainable
            modelo.fit(ds["train"], validation_data=ds["val"], epochs=args.epocas_ft,
                       class_weight=pesos, callbacks=callbacks_entrenamiento(dir_run, "ft"), verbose=2)

    modelo.save(dir_run / "modelo_final.keras")
    graficar_curvas(dir_run)   # gráfica del experimento (curvas de aprendizaje)

    # --- evaluación (la prueba se usa UNA vez, al final) ---
    val = modelo.evaluate(ds["val"], verbose=0, return_dict=True)
    df_pred = predecir(modelo, ds["test"], partes["test"], col, clases)
    df_pred.to_csv(dir_run / "predicciones_test.csv", index=False)
    met = evaluar_predicciones(df_pred, clases, dir_run, tarea)
    resumen = {"validacion": {k: float(v) for k, v in val.items()}, "prueba": met}
    (dir_run / "metricas.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("Resultados:\n%s", json.dumps(resumen, indent=2, ensure_ascii=False))
    log.info("¡Listo! Todo quedó guardado en: %s", dir_run)
    log.info("Siguiente paso: arma la galería de aciertos y errores con\n"
             "  python src/04_galeria_y_evaluacion.py --run %s", dir_run)
