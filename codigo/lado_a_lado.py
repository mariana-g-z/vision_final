#!/usr/bin/env python
"""Video lado a lado: MediaPipe solo (izq) vs sistema completo (der).
Uso: python lado_a_lado.py --entrada video1.mp4 --salida lado_a_lado_1.mp4
"""
import argparse

import cv2
import mediapipe as mp

from correr import procesar, leer_cuadros, fps_de, TODAS

CONEX = mp.solutions.hands.HAND_CONNECTIONS


def dibujar(img, p, titulo, eventos, i):
    out = img.copy()
    if p is not None:
        for a, b in CONEX:
            cv2.line(out, tuple(map(int, p[a])), tuple(map(int, p[b])), (0, 255, 0), 2)
        for x, y in p:
            cv2.circle(out, (int(x), int(y)), 3, (0, 0, 255), -1)
    cv2.putText(out, titulo, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 3)
    cv2.putText(out, titulo, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 1)
    for c, e in eventos:
        if c <= i < c + 15:
            cv2.putText(out, e.upper(), (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                        (0, 215, 255), 3)
    if p is None:
        cv2.putText(out, "SIN MANO", (10, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (0, 0, 255), 2)
    return out


ap = argparse.ArgumentParser()
ap.add_argument("--entrada", required=True)
ap.add_argument("--salida", default="lado_a_lado.mp4")
a = ap.parse_args()

base = procesar(a.entrada, set(TODAS))
full = procesar(a.entrada, set())
fps = fps_de(a.entrada)
vw = None
for i, img in enumerate(leer_cuadros(a.entrada)):
    izq = dibujar(img, base["pts"][i], "MediaPipe solo", base["eventos"], i)
    der = dibujar(img, full["pts"][i], "Nuestro sistema", full["eventos"], i)
    fr = cv2.hconcat([izq, der])
    if vw is None:
        vw = cv2.VideoWriter(a.salida, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                             (fr.shape[1], fr.shape[0]))
    vw.write(fr)
vw.release()
print("Video guardado en", a.salida)
