# -*- coding: utf-8 -*-
"""
02_entrenar_pintor.py — Clasificador de PINTOR (tarea 1, evaluación independiente).

Los experimentos E1–E6 se obtienen cambiando banderas (ver sección 4.2 del documento):
  E1  --modelo baseline
  E2  --modelo mobilenetv2 --solo-congelado
  E3  --modelo mobilenetv2
  E4  --modelo mobilenetv2 --sin-augment
  E5  --modelo efficientnetb0
  E6  --modelo mobilenetv2 --gris
Añada --nombre E3_pintor para nombrar la carpeta de salida (salidas/E3_pintor).
"""
from common import entrenar_tarea, parser_entrenamiento

if __name__ == "__main__":
    args = parser_entrenamiento("pintor").parse_args()
    entrenar_tarea("pintor", args)
