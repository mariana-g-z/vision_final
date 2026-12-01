#!/usr/bin/env python
"""Metricas para tus videos propios.
Uso: python metricas.py --salida <carpeta con puntos.csv y eventos.csv> --gt eventos_gt.csv
eventos_gt.csv: cuadro,evento  (evento = agarrar | soltar)
"""
import argparse
import csv
import os

import numpy as np


def cargar_puntos(ruta):
    pts = []
    with open(ruta) as f:
        rd = csv.reader(f)
        next(rd)
        for fila in rd:
            v = fila[1:]
            if len(v) < 42 or any(x == "" for x in v):
                pts.append(None)
            else:
                pts.append(np.array(v, dtype=np.float32).reshape(21, 2))
    return pts


def cargar_eventos(ruta):
    ev = []
    with open(ruta) as f:
        for fila in csv.DictReader(f):
            ev.append((int(fila["cuadro"]), fila["evento"].strip()))
    return ev


def tasa_deteccion(pts):
    """Con manos visibles en todo el video: % de cuadros con salida."""
    return 100.0 * sum(p is not None for p in pts) / max(len(pts), 1)


def temblor(pts):
    acc = []
    for a, b, c in zip(pts, pts[1:], pts[2:]):
        if a is None or b is None or c is None:
            continue
        acc.append(np.linalg.norm(a - 2 * b + c, axis=1).mean())
    return float(np.mean(acc)) if acc else float("nan")


def f1_eventos(pred, gt, tol=5, tipos=("agarrar", "soltar")):
    tp = fp = fn = 0
    for tipo in tipos:
        P = sorted(c for c, e in pred if e == tipo)
        G = sorted(c for c, e in gt if e == tipo)
        usados = set()
        for g in G:
            mejor = None
            for i, p in enumerate(P):
                if i in usados or abs(p - g) > tol:
                    continue
                if mejor is None or abs(p - g) < abs(P[mejor] - g):
                    mejor = i
            if mejor is None:
                fn += 1
            else:
                usados.add(mejor)
                tp += 1
        fp += len(P) - len(usados)
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return 100.0 * 2 * pr * rc / (pr + rc) if pr + rc else 0.0


def evaluar(pts, eventos, gt, tipos=("agarrar", "soltar")):
    return {"deteccion_%": tasa_deteccion(pts),
            "temblor_px_cuadro2": temblor(pts),
            "F1_eventos_%": f1_eventos(eventos, gt, 5, tipos)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--solo_agarrar", action="store_true")
    a = ap.parse_args()
    pts = cargar_puntos(os.path.join(a.salida, "puntos.csv"))
    ev = cargar_eventos(os.path.join(a.salida, "eventos.csv"))
    gt = cargar_eventos(a.gt)
    tipos = ("agarrar",) if a.solo_agarrar else ("agarrar", "soltar")
    for k, v in evaluar(pts, ev, gt, tipos).items():
        print(f"{k}: {v:.2f}")
