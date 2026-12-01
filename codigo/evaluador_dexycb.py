#!/usr/bin/env python
"""Evaluador propio para DexYCB (aproximacion al evaluador oficial).

Uso (desde la carpeta codigo/, con el entorno activo):
  python evaluador_dexycb.py --raiz ../datos/dexycb
  python evaluador_dexycb.py --raiz ../datos/dexycb --cada 3 --camaras 836212060125,932122060857

Para cada secuencia y camara corre (a) MediaPipe sin cambios y (b) tu sistema, y compara
contra las etiquetas de DexYCB:
  - Tasa de deteccion (%): cuadros con mano visible en que se encontro la mano.
  - PCK@10 px (%): puntos a <=10 px del joint_2d real. Cuadro visible NO detectado = todos
    los puntos fallan. Tambien se imprime el PCK solo sobre cuadros detectados.
  - Temblor (px/cuadro^2): aceleracion media de los puntos (menor es mejor).
  - F1 de agarre (%): evento 'agarrar' a +-5 cuadros del cuadro en que el objeto
    agarrado empieza a moverse (pose_y de pose.npz).
"""
import argparse
import csv
import glob
import os
import re
import time

import numpy as np

import correr
from correr import TODAS, Q_DEF, R_DEF, detectar_eventos, series_movimiento

SERIALES_DEFECTO = ["836212060125", "932122060857"]


# ------------------------------------------------------------ etiquetas GT
def leer_meta(ruta):
    txt = open(ruta).read()
    grasp = int(re.search(r"ycb_grasp_ind:\s*(\d+)", txt).group(1))
    n = int(re.search(r"num_frames:\s*(\d+)", txt).group(1))
    return grasp, n


def cuadro_agarre(seq_dir, umbral):
    """Primer cuadro en que el objeto agarrado se mueve > umbral (m) respecto al cuadro 0.
    pose.npz: pose_y (N, n_objetos, 7) = cuaternion(4) + traslacion(3)."""
    grasp, _ = leer_meta(os.path.join(seq_dir, "meta.yml"))
    py = np.load(os.path.join(seq_dir, "pose.npz"))["pose_y"]
    t = py[:, grasp, 4:7]
    d = np.linalg.norm(t - t[0], axis=1)
    mov = np.where(d > umbral)[0]
    return int(mov[0]) if len(mov) else None


def leer_joint2d(cam_dir, n):
    gt = []
    for i in range(n):
        f = os.path.join(cam_dir, f"labels_{i:06d}.npz")
        if not os.path.exists(f):
            gt.append(None)
            continue
        j = np.load(f)["joint_2d"].reshape(-1, 2)
        gt.append(None if (j == -1).all() else j.astype(np.float32))
    return gt


# ----------------------------------------------------------------- metricas
def acel(pts):
    out = []
    for a, b, c in zip(pts, pts[1:], pts[2:]):
        if a is None or b is None or c is None:
            continue
        out.append(np.linalg.norm(a - 2 * b + c, axis=1).mean())
    return out


class Acum:
    def __init__(self):
        self.vis = self.det = self.pk_ok = self.pk_n = self.pkd_ok = self.pkd_n = 0
        self.ac = []

    def agregar(self, pred, gt):
        n = min(len(pred), len(gt))
        for i in range(n):
            if gt[i] is None:
                continue
            self.vis += 1
            self.pk_n += 21
            if pred[i] is None:
                continue
            self.det += 1
            ok = int((np.linalg.norm(pred[i] - gt[i], axis=1) <= 10).sum())
            self.pk_ok += ok
            self.pkd_ok += ok
            self.pkd_n += 21
        self.ac += acel(pred[:n])

    def resumen(self):
        return {
            "deteccion_%": 100 * self.det / max(self.vis, 1),
            "PCK10_%": 100 * self.pk_ok / max(self.pk_n, 1),
            "PCK10_solo_detectados_%": 100 * self.pkd_ok / max(self.pkd_n, 1),
            "temblor": float(np.mean(self.ac)) if self.ac else float("nan"),
        }


def a_arr(pts):
    return np.array([np.full((21, 2), np.nan, np.float32) if p is None else p for p in pts])


def agarre_simple(pts):
    """Proxy PROPIO del 'detector sencillo' (la mano se detiene junto al objeto):
    cuadro de velocidad minima de la mano. No es el detector oficial."""
    S = series_movimiento(pts)
    if S is None:
        return []
    n = S["n"]
    v = np.where((np.arange(n) > 8) & (np.arange(n) < n - 8), S["vmag"], 9.0)
    return [(int(np.argmin(v)), "agarrar")]


def eventos_agarre(pts, desf):
    return [(c, e) for c, e in detectar_eventos(pts, desf, 0, modo="un_agarre") if e == "agarrar"]


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raiz", required=True, help="carpeta dexycb (la que contiene 20200709-subject-01)")
    ap.add_argument("--cada", type=int, default=1, help="usar 1 de cada N secuencias (para ir rapido)")
    ap.add_argument("--inicio", type=int, default=0,
                    help="primera secuencia a usar. El modelo de agarre se entreno con --cada 2 --inicio 0; "
                         "para una cifra honesta evalua con --cada 2 --inicio 1")
    ap.add_argument("--camaras", default=",".join(SERIALES_DEFECTO),
                    help="seriales separados por coma, o 'todas'")
    ap.add_argument("--umbral_mov", type=float, default=0.005,
                    help="metros que se debe mover el objeto para marcar el agarre (defecto 5 mm)")
    ap.add_argument("--desfase_agarrar", type=int, default=None, help="ajuste fino; defecto automatico")
    ap.add_argument("--exportar", default=None,
                    help="guarda las series por cuadro en un .npz para analizarlas despues")
    ap.add_argument("--detalle", action="store_true", help="imprime el agarre real y el predicho por corrida")
    ap.add_argument("--q", type=float, default=Q_DEF)
    ap.add_argument("--r", type=float, default=R_DEF)
    ap.add_argument("--csv", default="../salidas/eval_dexycb.csv")
    ap.add_argument("--ablacion", action="store_true",
                    help="ademas corre el sistema con cada etapa apagada (tarda ~%d veces mas)" % (len(TODAS) + 2))
    a = ap.parse_args()

    metas = sorted(set(glob.glob(os.path.join(a.raiz, "*", "*", "meta.yml")) +
                       glob.glob(os.path.join(a.raiz, "*", "meta.yml"))))
    seqs = [os.path.dirname(m) for m in metas][a.inicio::max(a.cada, 1)]
    if not seqs:
        raise SystemExit("No encontre secuencias (meta.yml) en " + a.raiz)
    print(f"{len(seqs)} secuencias")

    base, sis = Acum(), Acum()
    abl = {t: Acum() for t in TODAS}
    abl_pts = {t: [] for t in TODAS}
    ac_gt = []
    exp, nombres = {}, []
    gts_ag, pts_sis, pts_base, filas = [], [], [], []
    t0 = time.time()
    saltadas = []
    for si, seq in enumerate(seqs):
        if not (os.path.exists(os.path.join(seq, "pose.npz")) and
                os.path.exists(os.path.join(seq, "meta.yml"))):
            saltadas.append(os.path.basename(seq))
            print(f"[{si + 1}/{len(seqs)}] SALTADA (falta pose.npz o meta.yml): {os.path.basename(seq)}", flush=True)
            continue
        g = cuadro_agarre(seq, a.umbral_mov)
        _, n = leer_meta(os.path.join(seq, "meta.yml"))
        if a.camaras == "todas":
            cams = sorted(d for d in os.listdir(seq) if os.path.isdir(os.path.join(seq, d)))
        else:
            cams = a.camaras.split(",")
        for cam in cams:
            cdir = os.path.join(seq, cam)
            if not os.path.isdir(cdir):
                continue
            gt = leer_joint2d(cdir, n)
            rb = correr.procesar(cdir, set(TODAS), a.q, a.r)
            rs = correr.procesar(cdir, set(), a.q, a.r)
            base.agregar(rb["pts"], gt)
            sis.agregar(rs["pts"], gt)
            ac_gt += acel(gt)
            if a.exportar:
                rn = correr.procesar(cdir, {"kalman"}, a.q, a.r)
                k = len(nombres)
                nombres.append(f"{os.path.basename(seq)}/{cam}")
                exp[f"r{k:03d}_gt"] = a_arr(gt)
                exp[f"r{k:03d}_g"] = np.array(-1 if g is None else g)
                exp[f"r{k:03d}_base"] = a_arr(rb["pts"])
                exp[f"r{k:03d}_sis"] = a_arr(rs["pts"])
                exp[f"r{k:03d}_nok"] = a_arr(rn["pts"])
                exp[f"r{k:03d}_orig"] = np.array(rn.get("origenes", []), dtype="<U8")
            if a.detalle and g is not None:
                print(f"   {os.path.basename(seq)} {cam}: real={g} sistema={eventos_agarre(rs['pts'], a.desfase_agarrar)}")
            if a.ablacion:
                for t in TODAS:
                    rt = correr.procesar(cdir, {t}, a.q, a.r)
                    abl[t].agregar(rt["pts"], gt)
                    if g is not None:
                        abl_pts[t].append(rt["pts"])
            if g is not None:
                gts_ag.append(g)
                pts_base.append(rb["pts"])
                pts_sis.append(rs["pts"])
            filas.append({"secuencia": os.path.basename(seq), "camara": cam, "cuadro_agarre": g})
        print(f"[{si + 1}/{len(seqs)}] {os.path.basename(seq)}  ({time.time() - t0:.0f}s)", flush=True)

    def f1_con(pts_lista, desf, simple=False):
        tp = fp = fn = 0  # un agarre real por corrida; agarres extra predichos = falsos positivos
        for pts, g in zip(pts_lista, gts_ag):
            ev = agarre_simple(pts) if simple else eventos_agarre(pts, desf)
            P = [c for c, _ in ev]
            usados = [p for p in P if abs(p - g) <= 5]
            if usados:
                tp += 1
                fp += len(P) - 1
            else:
                fn += 1
                fp += len(P)
        pr = tp / (tp + fp) if tp + fp else 0
        rc = tp / (tp + fn) if tp + fn else 0
        return 100 * 2 * pr * rc / (pr + rc) if pr + rc else 0.0

    rb, rs = base.resumen(), sis.resumen()
    f1b = f1_con(pts_base, None, simple=True)
    f1s = f1_con(pts_sis, a.desfase_agarrar)

    if a.exportar:
        os.makedirs(os.path.dirname(os.path.abspath(a.exportar)), exist_ok=True)
        np.savez_compressed(a.exportar, nombres=np.array(nombres), **exp)
        print(f"Series exportadas ({len(nombres)} corridas) en {a.exportar}")
    if saltadas:
        print(f"\nOJO: {len(saltadas)} secuencias saltadas por archivos faltantes: {saltadas}")
    print("\n=== RESULTADOS DexYCB (subject-01) ===")
    print(f"{'metrica':32s} {'MediaPipe':>10s} {'Sistema':>10s}")
    for k in ["deteccion_%", "PCK10_%", "PCK10_solo_detectados_%", "temblor"]:
        print(f"{k:32s} {rb[k]:10.2f} {rs[k]:10.2f}")
    print(f"{'F1_agarre_% (simple | k-NN)':32s} {f1b:10.2f} {f1s:10.2f}")
    if ac_gt:
        print(f"(referencia: el temblor de las etiquetas reales es {np.mean(ac_gt):.2f})")
    if a.ablacion:
        print("\n=== ABLACION (sistema completo vs sistema SIN cada etapa) ===")
        print(f"{'configuracion':20s} {'deteccion':>9s} {'PCK10':>7s} {'PCK10 det':>9s} {'temblor':>8s} {'F1':>6s}")
        filas_ab = [("MediaPipe solo", rb, f1b), ("Sistema completo", rs, f1s)]
        for t in TODAS:
            filas_ab.append((f"sin {t}", abl[t].resumen(), f1_con(abl_pts[t], a.desfase_agarrar)))
        for nom, r_, f_ in filas_ab:
            print(f"{nom:20s} {r_['deteccion_%']:9.2f} {r_['PCK10_%']:7.2f} "
                  f"{r_['PCK10_solo_detectados_%']:9.2f} {r_['temblor']:8.2f} {f_:6.1f}")

    print("\nF1 de agarre del sistema segun el desfase (cuadros) sumado a cada agarre:")
    todos = {d: f1_con(pts_sis, d) for d in range(-15, 16)}
    for d in range(-15, 16, 3):
        print(f"  desfase {d:+3d}: F1 = {todos[d]:.1f}")
    f, d = max(((v, k) for k, v in todos.items()), key=lambda t: (t[0], -abs(t[1])))
    print(f"Mejor desfase (paso 1): {d:+d} (F1 {f:.1f}). Usalo con --desfase_agarrar {d}.")

    os.makedirs(os.path.dirname(os.path.abspath(a.csv)), exist_ok=True)
    with open(a.csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["metrica", "MediaPipe", "Sistema"])
        for k in ["deteccion_%", "PCK10_%", "PCK10_solo_detectados_%", "temblor"]:
            w.writerow([k, f"{rb[k]:.3f}", f"{rs[k]:.3f}"])
        w.writerow(["F1_agarre_%", f"{f1b:.3f}", f"{f1s:.3f}"])
    print("Guardado en", a.csv)


if __name__ == "__main__":
    main()
