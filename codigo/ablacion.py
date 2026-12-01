#!/usr/bin/env python
"""Tabla de ablacion sobre un video propio.
Uso: python ablacion.py --entrada video1.mp4 --gt eventos_video1.csv --nombre video1
Genera ablacion_<nombre>.csv y la imprime en formato Markdown.
"""
import argparse
import csv

from correr import procesar, TODAS, Q_DEF, R_DEF
from metricas import cargar_eventos, evaluar

ap = argparse.ArgumentParser()
ap.add_argument("--entrada", required=True)
ap.add_argument("--gt", required=True)
ap.add_argument("--nombre", default="video")
ap.add_argument("--q", type=float, default=Q_DEF)
ap.add_argument("--r", type=float, default=R_DEF)
a = ap.parse_args()

gt = cargar_eventos(a.gt)
configs = [("MediaPipe solo", set(TODAS)), ("Sistema completo", set())]
configs += [(f"sin {t}", {t}) for t in TODAS]

filas = []
for nombre, des in configs:
    print("Corriendo:", nombre)
    res = procesar(a.entrada, des, a.q, a.r)
    m = evaluar(res["pts"], res["eventos"], gt)
    filas.append({"configuracion": nombre, **m})

cols = ["configuracion", "deteccion_%", "temblor_px_cuadro2", "F1_eventos_%"]
with open(f"ablacion_{a.nombre}.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(filas)

print("\n| " + " | ".join(cols) + " |")
print("|" + "---|" * len(cols))
for fl in filas:
    print(f"| {fl['configuracion']} | {fl['deteccion_%']:.1f} | "
          f"{fl['temblor_px_cuadro2']:.2f} | {fl['F1_eventos_%']:.1f} |")
