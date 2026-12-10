# -*- coding: utf-8 -*-
"""
04_galeria_y_evaluacion.py — Evaluación final y galería de aciertos y errores comentados.

Lee salidas/<corrida>/predicciones_test.csv (generado por 02/03) y produce:
  metricas_test.json, reporte_por_clase.csv, matriz_confusion.csv/.png  (top-1, top-3, macro-F1)
  galeria_aciertos.png, galeria_errores.png
  galeria.csv  -> columnas `causa_fallo` y `comentario_manual` para COMPLETAR A MANO

Selección (para no elegir solo casos que favorezcan la narrativa):
  * aciertos: muestra aleatoria;
  * errores: mitad los de MAYOR confianza, mitad aleatorios.
`comentario_auto` es solo una pista heurística; la explicación de la causa es trabajo del estudiante.

Uso:  python src/04_galeria_y_evaluacion.py --run salidas/E3_pintor --n-aciertos 6 --n-errores 10
"""
import argparse
import json
import logging
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from common import SEMILLA_SPLIT, evaluar_predicciones

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("arte_ia.04")

COLUMNAS_REQUERIDAS = ["etiqueta_real", "etiqueta_pred", "p_top1", "top3"]


def comentario_auto(fila, tarea="pintor"):
    """Pista heurística; la causa real del fallo la escribe el/la estudiante en causa_fallo."""
    en_top3 = bool(fila["en_top3"])
    if fila["etiqueta_real"] == fila["etiqueta_pred"]:
        return ("Acierto con confianza alta." if fila["p_top1"] >= 0.8
                else "Acierto con confianza baja o moderada: la red dudó.")
    if en_top3:
        return "Error en top-1 pero la clase real está en el top-3: clases visualmente cercanas."
    if fila["p_top1"] >= 0.8:
        # Los atajos (variables espurias) no son los mismos para las dos tareas.
        atajos = ("época, soporte, escuela" if tarea == "pintor"
                  else "época, soporte, artista")
        return (f"Error con confianza alta: sospechar ruido de etiqueta, atajo del dataset "
                f"({atajos}) u obra atípica.")
    return "Error con confianza baja: ambigüedad visual; revisar resolución, recorte o detalle."


def dibujar_galeria(df_sel, dir_datos, ruta_png, titulo, columnas=4):
    n = len(df_sel)
    if n == 0:
        log.warning("Sin imágenes para la galería %s.", titulo)
        return
    filas = int(np.ceil(n / columnas))
    fig, ejes = plt.subplots(filas, columnas, figsize=(3.4 * columnas, 4.0 * filas))
    ejes = np.atleast_1d(ejes).ravel()
    for ax in ejes:
        ax.axis("off")
    dibujadas = 0
    for ax, (_, f) in zip(ejes, df_sel.iterrows()):
        try:
            imagen = Image.open(Path(dir_datos) / f["ruta"]).convert("RGB")
        except (FileNotFoundError, OSError) as e:  # imagen borrada/corrupta: no rompe la galería
            log.warning("No se pudo abrir %s (%s); se omite.", f["ruta"], e)
            ax.set_title("imagen no disponible", fontsize=7, color="gray")
            continue
        ax.imshow(imagen)
        dibujadas += 1
        ok = f["etiqueta_real"] == f["etiqueta_pred"]
        txt = f"Real: {f['etiqueta_real']}\nPred: {f['etiqueta_pred']} (p={f['p_top1']:.2f})"
        if "medium_original" in f and isinstance(f["medium_original"], str):
            txt += f"\n[{f['medium_original']}]"
        ax.set_title(textwrap.fill(txt.replace("\n", " | "), 38), fontsize=7,
                     color="green" if ok else "red")
    if dibujadas == 0:
        plt.close(fig)
        log.warning("Ninguna imagen de %s pudo abrirse; no se guarda %s.", titulo, ruta_png)
        return
    fig.suptitle(titulo)
    fig.tight_layout()
    fig.savefig(ruta_png, dpi=130)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Evaluación y galería de aciertos/errores")
    p.add_argument("--run", required=True, help="carpeta de la corrida, p. ej. salidas/E3_pintor")
    p.add_argument("--dir-datos", default=None, help="por defecto, el usado en el entrenamiento")
    p.add_argument("--n-aciertos", type=int, default=6)
    p.add_argument("--n-errores", type=int, default=10)
    a = p.parse_args()

    run = Path(a.run)
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    clases = json.loads((run / "clases.json").read_text(encoding="utf-8"))
    dir_datos = a.dir_datos or config["dir_datos"]
    df = pd.read_csv(run / "predicciones_test.csv")

    faltan = [c for c in COLUMNAS_REQUERIDAS if c not in df.columns]
    if faltan:
        raise SystemExit(
            f"{run / 'predicciones_test.csv'} no tiene las columnas {faltan} "
            f"(tiene {list(df.columns)}). Vuelve a ejecutar 02/03 para regenerarlo.")
    if len(df) == 0:
        raise SystemExit(f"{run / 'predicciones_test.csv'} está vacío: no hay nada que evaluar.")

    met = evaluar_predicciones(df, clases, run, config["tarea"])
    log.info("%s", json.dumps(met, indent=2, ensure_ascii=False))

    df["en_top3"] = [r in str(t).split("|") for r, t in zip(df["etiqueta_real"], df["top3"])]
    ok = df["etiqueta_real"] == df["etiqueta_pred"]

    aciertos = df[ok].sample(min(a.n_aciertos, int(ok.sum())), random_state=SEMILLA_SPLIT)
    aciertos = aciertos.assign(criterio="acierto_aleatorio")
    errores = df[~ok].sort_values("p_top1", ascending=False)
    k = a.n_errores // 2
    masconf = errores.head(k).assign(criterio="error_mas_confiado")
    resto = errores.iloc[k:]
    alea = resto.sample(min(a.n_errores - k, len(resto)), random_state=SEMILLA_SPLIT)
    alea = alea.assign(criterio="error_aleatorio")
    err_sel = pd.concat([masconf, alea])

    sel = pd.concat([aciertos, err_sel]).copy()
    sel["comentario_auto"] = sel.apply(lambda f: comentario_auto(f, config["tarea"]), axis=1)
    sel["causa_fallo"] = ""        # <- completar: ambigüedad visual / ruido de etiqueta / atajo / ...
    sel["comentario_manual"] = ""  # <- completar con la explicación y la evidencia
    columnas = ["criterio", "obra_id", "titulo", "ruta", "medium_original", "etiqueta_real",
                "etiqueta_pred", "p_top1", "top3", "en_top3", "comentario_auto",
                "causa_fallo", "comentario_manual"]
    columnas = [c for c in columnas if c in sel.columns]
    sel[columnas].to_csv(run / "galeria.csv", index=False)

    dibujar_galeria(aciertos, dir_datos, run / "galeria_aciertos.png",
                    f"Aciertos ({config['tarea']})")
    dibujar_galeria(err_sel, dir_datos, run / "galeria_errores.png",
                    f"Errores ({config['tarea']}): mitad más confiados, mitad al azar")
    log.info("Galería guardada en %s. Completa 'causa_fallo' y 'comentario_manual' en galeria.csv.", run)


if __name__ == "__main__":
    main()
