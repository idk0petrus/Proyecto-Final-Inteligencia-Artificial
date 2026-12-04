# -*- coding: utf-8 -*-
"""
03_entrenar_tecnica.py — Clasificador de TÉCNICA (tarea 2, evaluación independiente).

Mismas banderas que 02_entrenar_pintor.py (E1–E6) y, además:
  E7  --modelo mobilenetv2 --split-por-artista
      Splits disjuntos por artista: mide si la técnica se «aprende» reconociendo al artista.
Genera la matriz de confusión de técnicas (matriz_confusion.png / .csv) en la carpeta de salida.
"""
from common import entrenar_tarea, parser_entrenamiento

if __name__ == "__main__":
    args = parser_entrenamiento("tecnica").parse_args()
    entrenar_tarea("tecnica", args)
