#!/usr/bin/env python
"""Entrena el clasificador de agarre (k-NN) con las series exportadas de DexYCB.

Uso (desde codigo/):
  python entrenar_agarre.py --series ../salidas/series_dexycb.npz --salida modelo_agarre.npz

Genera modelo_agarre.npz (junto a correr.py) y reporta la exactitud por validacion cruzada:
  A) 5-fold por SECUENCIA (el modelo nunca ve la secuencia con que se prueba)
  B) entrenar con una camara y probar con la otra (otro angulo de vista)
Exactitud = % de secuencias en que el cuadro predicho cae a +-5 cuadros del agarre real.
"""
import argparse

import numpy as np

import correr

VENTANA = 2   # cuadros alrededor del agarre real que se etiquetan como positivos
TOL = 5


def cargar(ruta):
    d = np.load(ruta)
    runs = []
    for k, nombre in enumerate(d["nombres"]):
        nok = d[f"r{k:03d}_nok"]
        orig = d[f"r{k:03d}_orig"]
        g = int(d[f"r{k:03d}_g"])
        if g < 0:
            continue
        S = correr.suavizar_kalman(nok, orig)          # mismo post-proceso que correr.py
        pts = [None if np.isnan(S[i, 0, 0]) else S[i] for i in range(len(S))]
        X = correr.rasgos_agarre(pts)
        if X is None:
            continue
        y = (np.abs(np.arange(len(X)) - g) <= VENTANA).astype(np.float32)
        seq, cam = str(nombre).split("/")
        runs.append({"seq": seq, "cam": cam, "g": g, "X": X, "y": y})
    return runs


def ajustar(runs):
    X = np.vstack([r["X"] for r in runs])
    y = np.concatenate([r["y"] for r in runs])
    mu, sd = X.mean(0), X.std(0) + 1e-6
    return {"mu": mu.astype(np.float32), "sd": sd.astype(np.float32),
            "X": ((X - mu) / sd).astype(np.float32), "y": y}


def predecir(modelo, k, X):
    Z = ((X - modelo["mu"]) / modelo["sd"]).astype(np.float32)
    T = modelo["X"]
    d2 = (Z ** 2).sum(1)[:, None] + (T ** 2).sum(1)[None, :] - 2 * Z @ T.T
    vec = np.argpartition(d2, k, axis=1)[:, :k]
    sc = modelo["y"][vec].mean(axis=1)
    sc = np.convolve(np.pad(sc, 3, mode="edge"), np.ones(7) / 7, "valid")
    return int(np.argmax(sc))


def exactitud(tr, te, k):
    # el modelo guarda X ya estandarizado; se re-estandariza dentro de ajustar()
    m = ajustar(tr)
    m_pred = {"mu": m["mu"], "sd": m["sd"], "X": m["X"], "y": m["y"]}
    ok = [abs(predecir(m_pred, k, r["X"]) - r["g"]) <= TOL for r in te]
    return 100.0 * np.mean(ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", required=True)
    ap.add_argument("--salida", default="modelo_agarre.npz")
    ap.add_argument("--k", type=int, default=0, help="vecinos (0 = elegir con validacion cruzada)")
    a = ap.parse_args()

    runs = cargar(a.series)
    seqs = sorted({r["seq"] for r in runs})
    cams = sorted({r["cam"] for r in runs})
    fold = {s: i % 5 for i, s in enumerate(seqs)}
    print(f"{len(runs)} corridas, {len(seqs)} secuencias, camaras: {cams}")

    ks = [5, 10, 15, 25, 40]
    print("\n k  | A) por secuencias | B) cam1->cam2 | B) cam2->cam1")
    mejor = (-1, 15)
    for k in ks:
        aciertos, total = 0.0, 0
        for f in range(5):
            tr = [r for r in runs if fold[r["seq"]] != f]
            te = [r for r in runs if fold[r["seq"]] == f]
            if te:
                aciertos += exactitud(tr, te, k) * len(te)
                total += len(te)
        a_cv = aciertos / total
        b = [exactitud([r for r in runs if r["cam"] == c], [r for r in runs if r["cam"] != c], k)
             for c in cams]
        print(f"{k:3d} | {a_cv:15.1f}   | {b[0]:11.1f}   | {b[1]:11.1f}")
        if a_cv > mejor[0]:
            mejor = (a_cv, k)

    k = a.k or mejor[1]
    m = ajustar(runs)
    np.savez_compressed(a.salida, mu=m["mu"], sd=m["sd"], X=m["X"], y=m["y"], k=np.array(k))
    print(f"\nModelo guardado en {a.salida} (k={k}, {len(m['y'])} cuadros de entrenamiento).")
    print("OJO: el modelo final usa TODAS las secuencias; para una cifra honesta usa la")
    print("validacion cruzada de arriba (columna A), no el evaluador sobre las mismas secuencias.")


if __name__ == "__main__":
    main()
