#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
01_preparar_datos.py — Plan de datos: obtención, taxonomía de técnicas, limpieza y selección.

Fuentes:
  --fuente artic    (RECOMENDADA, Ruta A) API pública del Art Institute of Chicago:
                    obras de dominio público con artista y medio -> pintor Y técnica.
  --fuente wikiart  (Ruta B, EXPERIMENTAL) dataset de Hugging Face. WikiArt NO trae técnica:
                    solo sirve para la tarea de pintor. Columnas verificadas en su ficha: title, artist, image.

Salida (en --dir-datos, por defecto «datos/»):
  imagenes/*.jpg, metadata.csv, resumen_datos.json, cache_artic.jsonl (reanudable)

metadata.csv: obra_id, titulo, artista, artista_original, tecnica, medium_original, fecha,
              reseña, ruta, fuente, image_id
  - artista: solo si el artista pasa los mínimos/topes (tarea de pintor); si no, vacío.
  - tecnica: solo si la clase pasa los mínimos/topes (tarea de técnica); si no, vacío.
  - reseña: descripción de la obra que trae el museo (texto libre, sin HTML); vacío si no hay.

NOTA: los campos de la API se verificaron con consultas reales, pero la descarga completa no se ha
ejecutado de punta a punta. Prueba primero con --max-paginas 3.
"""
import argparse
import datetime
import hashlib
import io
import json
import logging
import random
import re
import time
from pathlib import Path

import pandas as pd
import requests
from PIL import Image

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("arte_ia.01")

API = "https://api.artic.edu/api/v1/artworks"
IIIF = "https://www.artic.edu/iiif/2/{image_id}/full/{ancho},/0/default.jpg"
CAMPOS = ("id,title,artist_title,artist_display,date_display,medium_display,description,"
          "is_public_domain,image_id")
SEMILLA = 42
COLUMNAS = ["obra_id", "titulo", "artista", "artista_original", "tecnica", "medium_original",
            "fecha", "reseña", "ruta", "fuente", "image_id"]  # columnas de metadata.csv

# Longitud máxima de la reseña guardada (el museo a veces trate textos larguísimos)
LARGO_RESENA = 600


def limpiar_reseña(texto):
    """Quita etiquetas HTML, colapsa espacios y recorta a LARGO_RESENA caracteres."""
    if not isinstance(texto, str) or not texto.strip():
        return ""
    t = re.sub(r"<[^>]+>", " ", texto)          # <p>, <em>… -> espacio
    t = re.sub(r"\s+", " ", t).strip()
    return t[:LARGO_RESENA]

# ---------------------------------------------------------------------------
# Taxonomía de técnicas: clase -> patrones (regex, minúsculas) sobre medium_display
# ---------------------------------------------------------------------------
TAXONOMIA = {
    "oleo": [r"\boil\b"],
    "temple": [r"\btempera\b", r"\bdistemper\b"],
    "acuarela": [r"\bwatercolou?r\b", r"\bgouache\b"],      # gouache = acuarela opaca
    "acrilico": [r"\bacrylic\b", r"\bpolymer\b"],
    "pastel": [r"\bpastel\b"],
}
# No son pintura: grabados, fotografía, etc.
EXCLUIR = [r"\bprints?\b", r"\bprinted\b", r"lithograph", r"etching", r"engraving", r"woodcut",
           r"woodblock", r"screenprint", r"aquatint", r"mezzotint", r"photograph", r"gelatin silver"]
# Atribuciones dudosas (en artist_display): se excluyen de la tarea de pintor
DUDOSAS = (r"\b(?:attributed|attrib|workshop|studio of|follower|circle of|school of|"
           r"manner of|after|copy|copyist|imitator)\b")


def normalizar_tecnica(medium):
    """Devuelve la clase única de técnica, 'mixta' si coinciden >=2 clases,
    o None si no es una técnica pictórica reconocida (o es un grabado/fotografía)."""
    m = str(medium).lower()
    if any(re.search(p, m) for p in EXCLUIR):
        return None
    clases = {c for c, pats in TAXONOMIA.items() if any(re.search(p, m) for p in pats)}
    if not clases:
        return None
    return next(iter(clases)) if len(clases) == 1 else "mixta"


# ---------------------------------------------------------------------------
# Ruta A: Art Institute of Chicago
# ---------------------------------------------------------------------------
def descargar_metadatos(dir_datos, max_paginas, pausa, contacto):
    """Recorre /artworks por páginas de 100 y guarda cada registro en un JSONL (reanudable)."""
    cache = dir_datos / "cache_artic.jsonl"
    estado = dir_datos / "cache_artic_pagina.txt"
    pagina = int(estado.read_text()) + 1 if estado.exists() else 1
    cabecera = {"AIC-User-Agent": f"proyecto-academico-ia ({contacto})"}
    with open(cache, "a", encoding="utf-8") as f:
        while pagina <= max_paginas:
            for intento in range(4):
                try:
                    r = requests.get(API, params={"page": pagina, "limit": 100, "fields": CAMPOS},
                                     headers=cabecera, timeout=60)
                    r.raise_for_status()
                    break
                except requests.RequestException as e:
                    log.warning("página %d, intento %d falló: %s", pagina, intento + 1, e)
                    time.sleep(2 ** intento)
            else:
                raise SystemExit(f"No se pudo descargar la página {pagina}. Vuelve a ejecutar el mismo comando: la descarga continúa donde quedó.")
            js = r.json()
            if not js.get("data"):
                break
            for obra in js["data"]:
                f.write(json.dumps(obra, ensure_ascii=False) + "\n")
            f.flush()
            estado.write_text(str(pagina))
            total = js.get("pagination", {}).get("total_pages", max_paginas)
            if pagina % 25 == 0 or pagina == 1:
                log.info("página %d/%d", pagina, min(total, max_paginas))
            if pagina >= total:
                break
            pagina += 1
            time.sleep(pausa)
    return cache


def seleccionar_artic(cache, args):
    """Filtra, normaliza técnica y aplica mínimos/topes. Devuelve (df, info)."""
    filas = [json.loads(l) for l in open(cache, encoding="utf-8")]
    df = pd.DataFrame(filas)
    info = {"registros_descargados": int(len(df))}

    # is_public_domain llega a veces como bool y a veces como texto: se normaliza a texto
    # en minúsculas antes de comparar, para no dejar pasar "false"/None por un bool extraño.
    es_publico = df["is_public_domain"].astype(str).str.strip().str.lower().eq("true")
    df = df[es_publico]
    # image_id vacío o ausente no produce URL IIIF: se elimina antes de seleccionar.
    df = df[df["image_id"].notna() & (df["image_id"].astype(str).str.strip().str.len() > 0)]
    df = df.dropna(subset=["medium_display"]).drop_duplicates("image_id")
    info["dominio_publico_con_imagen"] = int(len(df))

    df["tecnica_norm"] = df["medium_display"].map(normalizar_tecnica)
    info["no_pictoricas_o_grabados"] = int(df["tecnica_norm"].isna().sum())
    df = df[df["tecnica_norm"].notna()].copy()
    info["pictoricas"] = int(len(df))
    info["mixtas"] = int((df["tecnica_norm"] == "mixta").sum())

    df = df.rename(columns={"id": "obra_id", "title": "titulo", "artist_title": "artista_original",
                            "date_display": "fecha", "medium_display": "medium_original",
                            "description": "reseña"})
    if "reseña" not in df.columns:   # por si el museo omite el campo en alguna página
        df["reseña"] = ""
    df["reseña"] = df["reseña"].fillna("").map(limpiar_reseña)
    df = df.sample(frac=1, random_state=SEMILLA)  # barajar antes de aplicar topes

    # --- Tarea de PINTOR: artistas con >= mínimo de obras (sin atribuciones dudosas), top-N, con tope ---
    dudosa = df["artist_display"].fillna("").str.contains(DUDOSAS, case=False, regex=True)
    df["artista_valida"] = df["artista_original"].where(~dudosa)
    cuenta = df["artista_valida"].value_counts()
    elegidos = cuenta[cuenta >= args.min_obras_artista].head(args.max_artistas).index
    df["artista"] = df["artista_valida"].where(df["artista_valida"].isin(elegidos))
    m = df["artista"].notna()
    orden = df[m].groupby("artista").cumcount()
    df.loc[orden[orden >= args.max_por_artista].index, "artista"] = None

    # --- Tarea de TÉCNICA: clases (sin 'mixta') con >= mínimo, con tope por clase ---
    t = df["tecnica_norm"]
    cuenta_t = t[t != "mixta"].value_counts()
    aceptadas = cuenta_t[cuenta_t >= args.min_por_tecnica].index.tolist()
    info["tecnicas_conteo_inicial"] = {k: int(v) for k, v in cuenta_t.items()}
    info["tecnicas_descartadas_por_minimo"] = [k for k in cuenta_t.index if k not in aceptadas]
    df["tecnica"] = t.where(t.isin(aceptadas))
    m = df["tecnica"].notna()
    orden = df[m].groupby("tecnica").cumcount()
    df.loc[orden[orden >= args.max_por_tecnica].index, "tecnica"] = None

    df = df[df["artista"].notna() | df["tecnica"].notna()].copy()
    df["fuente"] = "artic"
    return df, info


def descargar_imagenes(df, dir_img, lado_max, pausa, contacto):
    """Descarga por IIIF, reduce a lado_max y guarda JPEG. Devuelve el conjunto de obra_id correctos.

    El ancho pedido a IIIF es el mismo que se va a guardar (antes estaba fijo en 843, un valor
    particular de AIC): así el servidor hace el muestreo y no se pierde detalle.
    """
    dir_img.mkdir(parents=True, exist_ok=True)
    cabecera = {"AIC-User-Agent": f"proyecto-academico-ia ({contacto})"}
    ok = set()
    for i, fila in enumerate(df.itertuples(), 1):
        destino = dir_img / f"{fila.obra_id}.jpg"
        if destino.exists():
            ok.add(fila.obra_id)
            continue
        try:
            r = requests.get(IIIF.format(image_id=fila.image_id, ancho=lado_max),
                             headers=cabecera, timeout=60)
            if r.status_code >= 400:
                # Algunos servidores IIIF solo aceptan ciertos anchos: se reintenta con el
                # 843 clásico de AIC y se reduce luego con thumbnail().
                log.warning("IIIF rechazó el ancho %d (HTTP %d) en la obra %s; reintento con 843.",
                            lado_max, r.status_code, fila.obra_id)
                r = requests.get(IIIF.format(image_id=fila.image_id, ancho=843),
                                headers=cabecera, timeout=60)
            r.raise_for_status()
            img = Image.open(io.BytesIO(r.content)).convert("RGB")
            if min(img.size) < 128:  # criterio de exclusión: imágenes demasiado pequeñas
                continue
            img.thumbnail((lado_max, lado_max))
            img.save(destino, quality=92)
            ok.add(fila.obra_id)
        except Exception as e:  # noqa: BLE001 — se registra y se sigue
            log.warning("fallo en obra %s: %s", fila.obra_id, e)
        if i % 100 == 0:
            log.info("imágenes %d/%d", i, len(df))
        time.sleep(pausa)
    return ok


# ---------------------------------------------------------------------------
# Ruta B: WikiArt (Hugging Face) — solo pintor. EXPERIMENTAL.
# ---------------------------------------------------------------------------
def preparar_wikiart(args, dir_datos):
    """Ruta B con streaming=True: nunca se carga el dataset completo en memoria
    (WikiArt_Full pesa decenas de GB como Arrow). Dos pasadas: 1) solo textos, para
    elegir artistas y barajar; 2) imágenes, descargando únicamente las elegidas."""
    from datasets import load_dataset

    ds = load_dataset(args.hf_dataset, split="train", streaming=True)
    features = ds.features
    col_img = next((k for k, v in features.items() if type(v).__name__ == "Image"), None)
    if col_img is None or "artist" not in features:
        raise SystemExit("No encuentro columnas de imagen/artist: revisa ds.features y adapta el script.")
    log.info("Columnas del dataset: %s", list(features))

    def texto(col, valor):
        feat = features[col]
        return feat.int2str(valor) if hasattr(feat, "int2str") else str(valor)

    # --- pasada 1: solo texto (artist/títulos), sin imágenes en memoria ---
    cols_texto = [c for c in ("artist", "title") if c in features]
    por_artista = {}   # artista -> [(idx, titulo)] en orden del dataset
    for idx, ej in enumerate(ds.select_columns(cols_texto)):
        artista = texto("artist", ej["artist"])
        if "unknown" in artista.lower():
            continue
        titulo = texto("title", ej["title"]) if "title" in features else ""
        por_artista.setdefault(artista, []).append((idx, titulo))

    # Misma regla que en Ruta A: >= mínimo de obras, top-N de artistas, tope por artista.
    # value_counts ordena por frecuencia; aquí se replica con desempate por orden de aparición.
    orden = sorted(por_artista, key=lambda a: (-len(por_artista[a]), por_artista[a][0][0]))
    elegidos = [a for a in orden if len(por_artista[a]) >= args.min_obras_artista][:args.max_artistas]
    azar = random.Random(SEMILLA)
    elegidas = {}      # idx -> (artista, titulo); el muestreo se decide ANTES de la pasada 2
    for a in elegidos:
        copia = list(por_artista[a])
        azar.shuffle(copia)
        for idx, titulo in copia[:args.max_por_artista]:
            elegidas[idx] = (a, titulo)
    if not elegidas:
        return pd.DataFrame(), {"nota": "WikiArt: ningún artista supera los mínimos."}

    # --- pasada 2: imágenes de las obras elegidas; se corta al encontrarlas todas ---
    dir_img = dir_datos / "imagenes"
    dir_img.mkdir(parents=True, exist_ok=True)
    cols_img = [c for c in (col_img, "artist", "title") if c in features]
    faltantes = set(elegidas)
    filas = []
    for idx, ej in enumerate(ds.select_columns(cols_img)):
        if idx not in faltantes:
            continue
        artista, titulo = elegidas[idx]
        faltantes.discard(idx)
        destino = dir_img / f"wa_{idx}.jpg"
        try:
            if not destino.exists():
                img = ej[col_img].convert("RGB")
                if min(img.size) < 128:
                    continue
                img.thumbnail((args.lado_max, args.lado_max))
                img.save(destino, quality=92)
        except Exception as e:  # noqa: BLE001 — una imagen mala no corta la descarga
            log.warning("fallo en la imagen %d de %s: %s", idx, artista, e)
            continue
        # Copias de la misma obra (mismo artista+título) comparten obra_id -> mismo split
        obra_id = hashlib.md5(f"{artista}|{titulo}".lower().encode()).hexdigest()[:12]
        filas.append(dict(obra_id=obra_id, titulo=titulo, artista=artista,
                          artista_original=artista, tecnica=None, medium_original=None,
                          fecha=None, reseña=None, ruta=f"imagenes/wa_{idx}.jpg",
                          fuente="wikiart_hf", image_id=None))
        if not faltantes:
            break
    if faltantes:
        log.warning("No se encontraron %d/%d imágenes en el stream (¿archivo truncado?).",
                    len(faltantes), len(elegidas))
    return pd.DataFrame(filas), {"nota": "WikiArt no incluye técnica: solo tarea de pintor."}


# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="Prepara el dataset (metadata.csv + imágenes)")
    p.add_argument("--fuente", choices=["artic", "wikiart"], default="artic")
    p.add_argument("--dir-datos", default="datos")
    p.add_argument("--max-paginas", type=int, default=1500, help="páginas de 100 registros (prueba: 3)")
    p.add_argument("--pausa", type=float, default=0.2, help="segundos entre peticiones")
    p.add_argument("--contacto", default="anonimo@ejemplo.edu", help="correo en la cabecera de la API")
    p.add_argument("--min-obras-artista", type=int, default=30)
    p.add_argument("--max-artistas", type=int, default=25)
    p.add_argument("--max-por-artista", type=int, default=200)
    p.add_argument("--min-por-tecnica", type=int, default=60)
    p.add_argument("--max-por-tecnica", type=int, default=1500)
    p.add_argument("--lado-max", type=int, default=512, help="lado máximo (px) de las imágenes guardadas")
    p.add_argument("--hf-dataset", default="Artificio/WikiArt_Full", help="solo --fuente wikiart")
    args = p.parse_args()

    if args.max_paginas <= 20:
        log.info("Modo prueba: se reducen los mínimos por clase para ver el flujo completo.")
        args.min_obras_artista, args.min_por_tecnica = 2, 3

    dir_datos = Path(args.dir_datos)
    dir_datos.mkdir(parents=True, exist_ok=True)

    if args.fuente == "artic":
        log.info("1) Descargando metadatos (reanudable)...")
        cache = descargar_metadatos(dir_datos, args.max_paginas, args.pausa, args.contacto)
        log.info("2) Filtrando, normalizando técnica y seleccionando...")
        df, info = seleccionar_artic(cache, args)
        if df.empty:
            raise SystemExit("Nada supera los mínimos. Descarga más páginas o baja los --min-*.")
        log.info("3) Descargando %d imágenes...", len(df))
        ok = descargar_imagenes(df, dir_datos / "imagenes", args.lado_max, args.pausa, args.contacto)
        df = df[df["obra_id"].isin(ok)].copy()
        df["ruta"] = "imagenes/" + df["obra_id"].astype(str) + ".jpg"
    else:
        df, info = preparar_wikiart(args, dir_datos)
        if df.empty:
            raise SystemExit("WikiArt: no se seleccionó ninguna obra. Revisa los --min-* o el --hf-dataset.")

    df[COLUMNAS].to_csv(dir_datos / "metadata.csv", index=False)

    resumen = dict(info)
    resumen.update(
        fuente=args.fuente,
        fecha_descarga=datetime.date.today().isoformat(),
        n_imagenes=int(len(df)),
        n_pintor=int(df["artista"].notna().sum()),
        n_tecnica=int(df["tecnica"].notna().sum()),
        artistas={k: int(v) for k, v in df["artista"].value_counts().items()},
        tecnicas={k: int(v) for k, v in df["tecnica"].value_counts().items()},
        parametros={k: v for k, v in vars(args).items() if k != "contacto"},
    )
    (dir_datos / "resumen_datos.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("%s", json.dumps({k: resumen[k] for k in ("n_imagenes", "n_pintor", "n_tecnica", "tecnicas")},
                              indent=2, ensure_ascii=False))
    log.info("¡Listo! Los datos quedaron en %s/ (metadata.csv + carpeta imagenes/).", dir_datos)
    log.info("Guarda resumen_datos.json: te sirve para completar la dataset card.")
    log.info("Siguiente paso: python src/02_entrenar_pintor.py --modelo mobilenetv2 --nombre E3_pintor")
    log.info("Si vuelves a generar metadata.csv, borra salidas/splits_*.csv para rehacer los splits.")


if __name__ == "__main__":
    main()
