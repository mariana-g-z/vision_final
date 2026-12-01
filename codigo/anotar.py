#!/usr/bin/env python
"""Anotador de eventos de agarre/suelta, cuadro por cuadro.

Uso (desde codigo/, con el entorno activo):
  python anotar.py --video ../videos/video1_buena_luz.mp4 --salida ../anotaciones/eventos_video1.csv

El numero de cuadro es exactamente el mismo que usa correr.py (empieza en 0).
Teclas (con la ventana del video seleccionada):
  d / a : cuadro siguiente / anterior        w / s : avanzar / retroceder 10 cuadros
  espacio : reproducir / pausar              e / r : ir 1 s adelante / atras
  g : marcar AGARRAR en este cuadro          h : marcar SOLTAR en este cuadro
  u : deshacer la ultima marca               q : guardar y salir
Se guarda solo cada vez que marcas; si cierras sin querer, retomas el mismo archivo.
Un video debe tener 10 eventos (5 agarrar y 5 soltar).
"""
import argparse
import csv
import os

import cv2
import numpy as np


def cargar(ruta):
    ev = []
    if os.path.exists(ruta):
        with open(ruta) as f:
            for fila in csv.DictReader(f):
                ev.append((int(fila["cuadro"]), fila["evento"].strip()))
    return sorted(ev)


def guardar(ruta, ev):
    os.makedirs(os.path.dirname(os.path.abspath(ruta)), exist_ok=True)
    with open(ruta, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cuadro", "evento"])
        for c, e in sorted(ev):
            w.writerow([c, e])


def leer_todo(ruta, ancho=960):
    """Lee el video en orden (igual que correr.py) y guarda cada cuadro comprimido en memoria."""
    cap = cv2.VideoCapture(ruta)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cuadros = []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if img.shape[1] > ancho:
            esc = ancho / img.shape[1]
            img = cv2.resize(img, None, fx=esc, fy=esc, interpolation=cv2.INTER_AREA)
        cuadros.append(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1])
    cap.release()
    return cuadros, fps


def dibujar(buf, i, n, fps, ev, msg):
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    txt = f"cuadro {i}/{n - 1}  ({i / fps:.2f} s)"
    cv2.rectangle(img, (0, 0), (img.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(img, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    na, ns = sum(e == "agarrar" for _, e in ev), sum(e == "soltar" for _, e in ev)
    cv2.putText(img, f"agarrar: {na}  soltar: {ns}", (img.shape[1] - 260, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 215, 255), 2)
    for c, e in ev:
        if c == i:
            cv2.putText(img, f"** {e.upper()} marcado **", (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)
    if msg:
        cv2.putText(img, msg, (10, img.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 255), 2)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--salida", required=True)
    a = ap.parse_args()

    print("Leyendo video...")
    cuadros, fps = leer_todo(a.video)
    n = len(cuadros)
    if n == 0:
        raise SystemExit("No pude leer el video: " + a.video)
    print(f"{n} cuadros a {fps:.1f} fps. {__doc__.split('Teclas')[1].split('Se guarda')[0]}")
    ev = cargar(a.salida)
    i, play, msg = 0, False, "d/a: cuadro | g: agarrar | h: soltar | q: salir"
    cv2.namedWindow("anotar", cv2.WINDOW_NORMAL)
    while True:
        cv2.imshow("anotar", dibujar(cuadros[i], i, n, fps, ev, msg))
        k = cv2.waitKey(int(1000 / fps) if play else 0) & 0xFF
        if play and k == 255:          # sin tecla: avanzar durante la reproduccion
            i = min(i + 1, n - 1)
            if i == n - 1:
                play = False
            continue
        msg = ""
        if k == ord("q"):
            break
        elif k == ord("d"):
            i = min(i + 1, n - 1)
        elif k == ord("a"):
            i = max(i - 1, 0)
        elif k == ord("w"):
            i = min(i + 10, n - 1)
        elif k == ord("s"):
            i = max(i - 10, 0)
        elif k == ord("e"):
            i = min(i + int(fps), n - 1)
        elif k == ord("r"):
            i = max(i - int(fps), 0)
        elif k == ord(" "):
            play = not play
        elif k in (ord("g"), ord("h")):
            tipo = "agarrar" if k == ord("g") else "soltar"
            if (i, tipo) not in ev:
                ev.append((i, tipo))
                ev.sort()
                guardar(a.salida, ev)
                msg = f"{tipo} marcado en cuadro {i}"
            play = False
        elif k == ord("u") and ev:
            c, e = ev.pop()
            guardar(a.salida, ev)
            msg = f"deshecho: {e} en {c}"
    cv2.destroyAllWindows()
    guardar(a.salida, ev)
    na, ns = sum(e == "agarrar" for _, e in ev), sum(e == "soltar" for _, e in ev)
    print(f"Guardado en {a.salida}: {na} agarrar, {ns} soltar" +
          ("" if (na, ns) == (5, 5) else "  <-- OJO: deberian ser 5 y 5"))


if __name__ == "__main__":
    main()
