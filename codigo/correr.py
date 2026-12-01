#!/usr/bin/env python
"""Proyecto Final - Vision Artificial.
Uso: python correr.py --entrada <video o carpeta> --salida <carpeta>

Pipeline (cada etapa se puede apagar con --desactivar para la ablacion):
  clahe   : correccion de iluminacion (gamma adaptativa + CLAHE)      [2.4]
  recorte : recortar/ampliar la mano y reintentar MediaPipe           [2.6]
  piel    : segmentacion de piel (YCrCb) + morfologia para el recorte [1.5, 4.3-4.5]
  flujo   : flujo optico (Lucas-Kanade) para rellenar cuadros perdidos [6.5]
  kalman  : suavizador de Kalman (RTS) para quitar temblor sin retraso [6.1]
Eventos: carpeta de imagenes (DexYCB) -> clasificador k-NN de movimiento (modelo_agarre.npz,
         respaldo: cierre de la mano); video -> cierre de la mano con histeresis.
"""
import argparse
import csv
import glob
import os

import cv2
import numpy as np
import mediapipe as mp

TODAS = ["clahe", "recorte", "piel", "flujo", "kalman"]
# En DexYCB el agarre "real" es cuando el objeto empieza a moverse, ~8 cuadros despues
# de que los dedos se cierran (calibrado con subject-01 en evaluador_dexycb.py).
DESFASE_UN_AGARRE = 8   # solo para el detector de respaldo (cierre de la mano)
# Suavizador de Kalman (parametros elegidos con las series de DexYCB subject-01)
Q_DEF, R_DEF = 0.3, 4.0          # ruido de proceso / de medicion (px)
F_RECORTE, F_FLUJO = 2.0, 50.0   # el ruido de medicion se multiplica segun la fuente
MAX_HUECO = 8                    # cuadros maximos sin medicion que se rellenan
RUTA_MODELO_AGARRE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "modelo_agarre.npz")


# ----------------------------------------------------------------- entrada
def leer_cuadros(entrada):
    if os.path.isdir(entrada):
        exts = (".jpg", ".jpeg", ".png", ".bmp")
        archivos = sorted(f for f in glob.glob(os.path.join(entrada, "*"))
                          if f.lower().endswith(exts))
        # DexYCB mezcla color_XXXXXX.jpg con aligned_depth_to_color_XXXXXX.png:
        # si hay imagenes "color_*", usar solo esas (nunca los mapas de profundidad)
        color = [f for f in archivos if os.path.basename(f).lower().startswith("color")]
        if color:
            archivos = color
        for f in archivos:
            img = cv2.imread(f)
            if img is not None:
                yield img
    else:
        cap = cv2.VideoCapture(entrada)
        while True:
            ok, img = cap.read()
            if not ok:
                break
            yield img
        cap.release()


def fps_de(entrada):
    if os.path.isdir(entrada):
        return 30.0
    cap = cv2.VideoCapture(entrada)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    return fps


# ---------------------------------------------------------- preprocesamiento
def mejorar(bgr):
    """Gamma adaptativa segun brillo medio + CLAHE sobre el canal L."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    media = max(float(l.mean()) / 255.0, 1e-3)
    gamma = 1.0
    if media < 0.35:
        gamma = float(np.clip(np.log(0.45) / np.log(media), 0.4, 1.0))
    elif media > 0.70:
        gamma = float(np.clip(np.log(0.55) / np.log(media), 1.0, 2.0))
    if abs(gamma - 1.0) > 1e-3:
        lut = (np.linspace(0, 1, 256) ** gamma * 255).astype(np.uint8)
        l = cv2.LUT(l, lut)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def caja_piel(bgr):
    """Caja de la region de piel mas grande (umbral YCrCb + morfologia)."""
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    m = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 0.002 * bgr.shape[0] * bgr.shape[1]:
        return None
    x, y, w, h = cv2.boundingRect(c)
    return (x, y, x + w, y + h)


def expandir(caja, shape, f=1.8, minlado=160):
    x0, y0, x1, y1 = caja
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    lado = max(max(x1 - x0, y1 - y0) * f, minlado)
    H, W = shape[:2]
    return (int(max(0, cx - lado / 2)), int(max(0, cy - lado / 2)),
            int(min(W, cx + lado / 2)), int(min(H, cy + lado / 2)))


# ---------------------------------------------------------------- deteccion
def detectar(hands, bgr):
    h, w = bgr.shape[:2]
    res = hands.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    if not res.multi_hand_landmarks:
        return None
    lm = res.multi_hand_landmarks[0].landmark
    return np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32)


def detectar_en_recorte(hands_est, img, caja):
    x0, y0, x1, y1 = caja
    crop = img[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    esc = 384.0 / max(crop.shape[:2])
    crop = cv2.resize(crop, None, fx=esc, fy=esc, interpolation=cv2.INTER_CUBIC)
    p = detectar(hands_est, crop)
    if p is None:
        return None
    return p / esc + np.array([x0, y0], dtype=np.float32)


def rellenar_flujo(gray_ref, gray, pts_ref):
    p0 = pts_ref.reshape(-1, 1, 2).astype(np.float32)
    p1, st, _ = cv2.calcOpticalFlowPyrLK(gray_ref, gray, p0, None,
                                         winSize=(21, 21), maxLevel=3)
    if p1 is None:
        return None
    st = st.ravel() == 1
    if st.sum() < 12:
        return None
    p1 = p1.reshape(-1, 2)
    d = p1 - pts_ref
    med = np.median(d[st], axis=0)
    out = np.where(st[:, None], p1, pts_ref + med)
    atip = np.linalg.norm(d - med, axis=1) > 25
    out[atip] = (pts_ref + med)[atip]
    return out.astype(np.float32)


def a_matriz(pts):
    """lista de (21,2) o None -> arreglo (n,21,2) con NaN donde no hay mano."""
    return np.array([np.full((21, 2), np.nan, np.float32) if p is None else p for p in pts],
                    dtype=np.float32).reshape(len(pts), 21, 2)


def suavizar_kalman(P, origs, q=Q_DEF, r=R_DEF, maxgap=MAX_HUECO):
    """Suavizador de Kalman (Rauch-Tung-Striebel), modelo de velocidad constante.
    Usa cuadros pasados y futuros, asi que quita el temblor SIN atrasar los puntos.
    P: (n,21,2) con NaN donde no hubo medicion. El ruido de medicion depende de la fuente
    (MediaPipe < recorte < flujo optico). Los huecos de <= maxgap cuadros se rellenan."""
    n = len(P)
    has = ~np.isnan(P[:, 0, 0])
    if not has.any():
        return P.copy()
    Z = np.nan_to_num(P.reshape(n, 42)).astype(np.float64)
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    Q = q * np.array([[0.25, 0.5], [0.5, 1.0]])
    rv = np.array([r * (F_FLUJO if o == "flujo" else F_RECORTE if o == "recorte" else 1.0)
                   for o in origs[:n]])
    xs, xp = np.zeros((n, 42, 2)), np.zeros((n, 42, 2))
    Ps, Pp = np.zeros((n, 2, 2)), np.zeros((n, 2, 2))
    first = int(np.argmax(has))
    x = np.zeros((42, 2))
    x[:, 0] = Z[first]
    Pk = np.diag([rv[first], 10.0])
    for t in range(first, n):
        if t > first:
            x = x @ F.T
            Pk = F @ Pk @ F.T + Q
        xp[t], Pp[t] = x, Pk
        if has[t]:
            K = Pk[:, 0] / (Pk[0, 0] + rv[t])
            x = x + (Z[t] - x[:, 0])[:, None] * K[None, :]
            Pk = Pk - np.outer(K, Pk[0, :])
        xs[t], Ps[t] = x, Pk
    xm = xs.copy()
    for t in range(n - 2, first - 1, -1):
        C = Ps[t] @ F.T @ np.linalg.inv(Pp[t + 1])
        xm[t] = xs[t] + (xm[t + 1] - xp[t + 1]) @ C.T
    out = xm[:, :, 0].reshape(n, 21, 2).astype(np.float32)
    idx = np.where(has)[0]
    for t in range(n):
        if t < first or np.min(np.abs(idx - t)) > maxgap:
            out[t] = np.nan
    return out


# ------------------------------------------------------------------ eventos
def cierre(p):
    """Distancia media punta-centro de palma / tamano de palma (grande=abierta)."""
    palma = np.linalg.norm(p[9] - p[0]) + 1e-6
    centro = p[[0, 5, 9, 13, 17]].mean(axis=0)
    puntas = p[[4, 8, 12, 16, 20]]
    return float(np.linalg.norm(puntas - centro, axis=1).mean() / palma)


def detectar_eventos(pts, desf_agarrar=None, desf_soltar=0, persist=3, modo="multiple",
                     usar_modelo=True):
    """modo 'multiple': todos los agarres/sueltas (videos propios).
    modo 'un_agarre': una sola tarea tomar-y-levantar (DexYCB); emite solo el 'agarrar'
    de la fase con la mano cerrada mas larga."""
    n = len(pts)
    if modo == "un_agarre" and usar_modelo:
        modelo = cargar_modelo_agarre()
        sc = puntaje_agarre(pts, modelo) if modelo is not None else None
        if sc is not None:
            return [(max(0, int(np.argmax(sc)) + (desf_agarrar or 0)), "agarrar")]
    if desf_agarrar is None:
        desf_agarrar = DESFASE_UN_AGARRE if modo == "un_agarre" else 0
    c = np.full(n, np.nan)
    for i, p in enumerate(pts):
        if p is not None:
            c[i] = cierre(p)
    ok = ~np.isnan(c)
    if ok.sum() < 10:
        return []
    idx = np.arange(n)
    c = np.interp(idx, idx[ok], c[ok])
    k = 5
    c = np.convolve(np.pad(c, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")
    lo, hi = np.percentile(c, 5), np.percentile(c, 95)
    if hi - lo < 0.05:
        return []
    t_cerrar = lo + 0.35 * (hi - lo)
    t_abrir = lo + 0.60 * (hi - lo)
    mid = (t_cerrar + t_abrir) / 2
    eventos = []  # (cuadro_sin_desfase, tipo)
    cerrada = c[0] < t_cerrar
    i = 1
    while i < n:
        if not cerrada and np.all(c[i:i + persist] < t_cerrar) and c[i] < t_cerrar:
            j = i
            while j > 0 and c[j - 1] < mid:
                j -= 1
            eventos.append((j, "agarrar"))
            cerrada = True
        elif cerrada and np.all(c[i:i + persist] > t_abrir) and c[i] > t_abrir:
            j = i
            while j > 0 and c[j - 1] > mid:
                j -= 1
            eventos.append((j, "soltar"))
            cerrada = False
        i += 1

    if modo == "un_agarre":
        segs, ini = [], None
        for f, e in sorted(eventos):
            if e == "agarrar":
                ini = f
            elif ini is not None:
                segs.append((f - ini, ini))
                ini = None
        if ini is not None:
            segs.append((n - ini, ini))
        f = max(segs)[1] if segs else int(np.argmin(np.gradient(c)))
        return [(max(0, f + desf_agarrar), "agarrar")]

    if not any(e == "agarrar" for _, e in eventos):  # respaldo
        eventos.append((int(np.argmin(np.gradient(c))), "agarrar"))
    return sorted((max(0, f + (desf_agarrar if e == "agarrar" else desf_soltar)), e)
                  for f, e in eventos)


# ------------------------------------------------ clasificador de agarre (k-NN)
OFFS_AGARRE = list(range(-12, 13, 3))


def _suave(x, sigma=1.5):
    r = int(np.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    return np.convolve(np.pad(x, r, mode="edge"), k / k.sum(), "valid")


def _rellenar_corto(P, maxgap):
    P = P.copy()
    ok = ~np.isnan(P[:, 0, 0])
    n, i = len(P), 0
    while i < n:
        if ok[i]:
            i += 1
            continue
        j = i
        while j < n and not ok[j]:
            j += 1
        if i > 0 and j < n and (j - i) <= maxgap:
            for t in range(i, j):
                w = (t - i + 1) / (j - i + 1)
                P[t] = P[i - 1] * (1 - w) + P[j] * w
        i = j
    return P


def series_movimiento(pts):
    """Velocidad (normalizada por el tamano de la palma) y cierre de la mano por cuadro."""
    P = _rellenar_corto(a_matriz(pts), MAX_HUECO)
    ok = ~np.isnan(P[:, 0, 0])
    if ok.sum() < 10:
        return None
    pal = np.linalg.norm(P[:, 9] - P[:, 0], axis=1)
    cen = P[:, [0, 5, 9, 13, 17]].mean(axis=1)
    cie = np.linalg.norm(P[:, [4, 8, 12, 16, 20]] - cen[:, None], axis=2).mean(axis=1) / pal
    vel = np.vstack([[np.nan, np.nan], np.diff(cen, axis=0)]) / pal[:, None]
    idx = np.arange(len(P))

    def llenar(x):
        v = ~np.isnan(x)
        return np.interp(idx, idx[v], x[v])
    vx, vy, cie = llenar(vel[:, 0]), llenar(vel[:, 1]), llenar(cie)
    vm = llenar(np.linalg.norm(vel, axis=1))
    return {"vmag": _suave(vm), "vy": _suave(vy), "vx": _suave(vx), "cie": _suave(cie), "n": len(P)}


def rasgos_agarre(pts):
    S = series_movimiento(pts)
    if S is None:
        return None
    n = S["n"]
    cols = []
    for k in ("vmag", "vy", "vx", "cie"):
        for d in OFFS_AGARRE:
            cols.append(S[k][np.clip(np.arange(n) + d, 0, n - 1)])
    cols.append(S["vmag"] / (S["vmag"].max() + 1e-6))
    return np.stack(cols, axis=1).astype(np.float32)


_MODELO = {}


def cargar_modelo_agarre(ruta=None):
    ruta = ruta or RUTA_MODELO_AGARRE
    if ruta not in _MODELO:
        try:
            d = np.load(ruta)
            _MODELO[ruta] = {k: d[k] for k in d.files}
        except Exception:
            _MODELO[ruta] = None
    return _MODELO[ruta]


def puntaje_agarre(pts, modelo):
    """Puntaje por cuadro (k-NN): fraccion de vecinos de entrenamiento que son 'momento de agarre'."""
    X = rasgos_agarre(pts)
    if X is None:
        return None
    Z = ((X - modelo["mu"]) / modelo["sd"]).astype(np.float32)
    T = modelo["X"].astype(np.float32)
    d2 = (Z ** 2).sum(1)[:, None] + (T ** 2).sum(1)[None, :] - 2 * Z @ T.T
    k = int(modelo["k"])
    vec = np.argpartition(d2, k, axis=1)[:, :k]
    sc = modelo["y"][vec].mean(axis=1)
    return np.convolve(np.pad(sc, 3, mode="edge"), np.ones(7) / 7, "valid")


# ----------------------------------------------------------------- pipeline
def procesar(entrada, desactivar=(), q=Q_DEF, r=R_DEF, max_flujo=15,
             desf_agarrar=None, desf_soltar=0, verbose=False, modo="auto", progreso=None):
    des = set(desactivar)
    if modo == "auto":  # carpeta de imagenes (DexYCB) = un agarre; video = varios
        modo = "un_agarre" if os.path.isdir(entrada) else "multiple"
    mph = mp.solutions.hands
    seg = mph.Hands(static_image_mode=False, max_num_hands=1,
                    min_detection_confidence=0.5, min_tracking_confidence=0.5)
    est = mph.Hands(static_image_mode=True, max_num_hands=1,
                    min_detection_confidence=0.3)
    pts, ultimo, gray_ult, perdidos, origs = [], None, None, 0, []
    cuenta = {"mp": 0, "recorte": 0, "flujo": 0, "kalman": 0, "nada": 0}

    for img in leer_cuadros(entrada):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mej = img if "clahe" in des else mejorar(img)
        p = detectar(seg, mej)
        origen = "mp" if p is not None else None

        if perdidos > max_flujo:
            ultimo = None

        if p is None and "recorte" not in des:
            cajas = []
            if ultimo is not None:
                x0, y0 = ultimo.min(0)
                x1, y1 = ultimo.max(0)
                cajas.append((x0, y0, x1, y1))
            if "piel" not in des:
                cb = caja_piel(img)
                if cb:
                    cajas.append(cb)
            for cb in cajas:
                caja = expandir(cb, img.shape)
                bases = (mej, img) if mej is not img else (img,)
                for base in bases:
                    p = detectar_en_recorte(est, base, caja)
                    if p is not None:
                        break
                if p is not None:
                    origen = "recorte"
                    break

        medido = p is not None
        if (p is None and "flujo" not in des and ultimo is not None
                and gray_ult is not None):
            p = rellenar_flujo(gray_ult, gray, ultimo)
            if p is not None:
                origen = "flujo"

        perdidos = 0 if medido else perdidos + 1
        if p is not None:
            ultimo, gray_ult = p, gray
            pts.append(p.copy())
            cuenta[origen] += 1
            origs.append(origen)
        else:
            pts.append(None)
            cuenta["nada"] += 1
            origs.append("nada")
        if progreso is not None:
            progreso(len(pts))

    seg.close()
    est.close()
    if "kalman" not in des and any(p is not None for p in pts):
        S = suavizar_kalman(a_matriz(pts), origs, q, r)
        pts = [None if np.isnan(S[i, 0, 0]) else S[i] for i in range(len(pts))]
        origs = [("nada" if pts[i] is None else ("kalman" if o == "nada" else o))
                 for i, o in enumerate(origs)]
        cuenta = {k: 0 for k in cuenta}
        for o in origs:
            cuenta[o] += 1
    eventos = detectar_eventos(pts, desf_agarrar, desf_soltar, modo=modo)
    if verbose:
        print("Cuadros:", len(pts), "| origen:", cuenta)
        print("Eventos:", eventos)
    return {"pts": pts, "eventos": eventos, "cuenta": cuenta, "origenes": origs}


def escribir(salida, res):
    os.makedirs(salida, exist_ok=True)
    with open(os.path.join(salida, "puntos.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cuadro"] + [f"{a}{i}" for i in range(21) for a in "xy"])
        for i, p in enumerate(res["pts"]):
            if p is None:
                w.writerow([i] + [""] * 42)
            else:
                w.writerow([i] + [f"{v:.2f}" for v in p.reshape(-1)])
    with open(os.path.join(salida, "eventos.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cuadro", "evento"])
        for c, e in res["eventos"]:
            w.writerow([c, e])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entrada", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--desactivar", default="",
                    help="etapas a apagar separadas por coma: " + ",".join(TODAS))
    ap.add_argument("--q", type=float, default=Q_DEF, help="ruido de proceso Kalman")
    ap.add_argument("--r", type=float, default=R_DEF, help="ruido de medicion Kalman (px)")
    ap.add_argument("--desfase_agarrar", type=int, default=None,
                    help="ajuste fino del cuadro de agarre (defecto: automatico)")
    ap.add_argument("--desfase_soltar", type=int, default=0)
    a = ap.parse_args()
    des = [s for s in a.desactivar.split(",") if s]
    res = procesar(a.entrada, des, a.q, a.r, desf_agarrar=a.desfase_agarrar,
                   desf_soltar=a.desfase_soltar, verbose=True)
    escribir(a.salida, res)
    print("Listo ->", a.salida)


if __name__ == "__main__":
    main()
