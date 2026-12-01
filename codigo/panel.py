#!/usr/bin/env python
"""Panel de presentacion: aplicacion grafica (se abre en el navegador).

Uso (desde codigo/, con el entorno activo):
  python panel.py                         # abre http://localhost:8765
  python panel.py --precargar ../videos/video1_buena_luz.mp4 ../videos/video2_poca_luz.mp4
      (analiza los videos ANTES de la presentacion y guarda el resultado; luego cargan al instante)

Pestanas: Demo (video lado a lado con reproductor y linea de tiempo; analiza un video propio,
uno subido o el que grabe la profesora) | Resultados | Metodo | Codigo.
Todo corre en tu computadora (127.0.0.1), sin internet y sin GPU.
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

import correr
import metricas
from correr import TODAS, a_matriz, fps_de, leer_cuadros, procesar

EQUIPO = "Nombre del equipo  ·  Integrantes"          # <-- edita esto

BASE = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(BASE)
DIR_VIDEOS = os.path.join(RAIZ, "videos")
DIR_ANOT = os.path.join(RAIZ, "anotaciones")
DIR_SAL = os.path.join(RAIZ, "salidas")
ANCHO_MAX = 640

CONEX = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
         (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]

# --------------------------------------------------------------- resultados
# Cifras medidas en DexYCB subject-01 (secuencias que el clasificador NO uso para entrenar).
# Puedes sobreescribirlas con un archivo resultados.json junto a panel.py (mismas llaves).
DEFAULTS = {
    "dexycb": {
        "titulo": "DexYCB subject-01 · secuencias no usadas para entrenar",
        "detalle": "39 secuencias × 2 cámaras. Objetivo 1: los 3 indicadores mejoran; objetivo 2: el agarre mejora con el clasificador.",
        "ref": "Temblor de las etiquetas reales: 1.91 px/cuadro²",
        "metricas": [
            {"nombre": "Tasa de detección (%)", "mejor": "alto", "mp": 75.78, "sis": 82.41},
            {"nombre": "PCK@10 px (%)", "mejor": "alto", "mp": 48.18, "sis": 50.22},
            {"nombre": "Temblor (px/cuadro²)", "mejor": "bajo", "mp": 3.45, "sis": 0.93},
            {"nombre": "F1 de agarre (%)", "mejor": "alto", "mp": 52.11, "sis": 83.92,
             "nota": "MediaPipe: detector simple propio (la mano se detiene), no el oficial"},
        ],
    },
    "ablacion": {
        "titulo": "Ablación en DexYCB (20 secuencias no vistas)",
        "filas": [
            {"nombre": "MediaPipe solo", "det": 71.52, "pck": 47.22, "tem": 3.46, "f1": 42.9},
            {"nombre": "Sistema completo", "det": 78.10, "pck": 49.48, "tem": 0.86, "f1": 78.9},
            {"nombre": "sin CLAHE", "det": 78.74, "pck": 49.33, "tem": 0.86, "f1": 73.2},
            {"nombre": "sin recorte", "det": 74.43, "pck": 47.89, "tem": 0.82, "f1": 74.3},
            {"nombre": "sin piel", "det": 75.08, "pck": 48.25, "tem": 0.82, "f1": 74.3},
            {"nombre": "sin flujo óptico", "det": 77.50, "pck": 49.19, "tem": 0.87, "f1": 80.0},
            {"nombre": "sin Kalman", "det": 77.04, "pck": 48.54, "tem": 5.32, "f1": 76.1},
        ],
    },
    "notas": {
        "funciono": [
            "Suavizador de Kalman (RTS): el temblor baja de 5.32 a 0.86 sin atrasar los puntos.",
            "Recorte de la mano + segmentación de piel: +3 a +3.7 puntos de detección.",
            "Clasificador k-NN con rasgos de movimiento: 80–83 % de acierto en el agarre (validación cruzada).",
        ],
        "no_funciono": [
            "Flujo óptico: sus puntos son casi inútiles (PCK 11 %) y aporta ≈ +0.6 puntos de detección.",
            "Corrección aprendida del sesgo MediaPipe↔DexYCB: subía el PCK 4–7 puntos, pero empeora al cambiar de cámara; no se usó.",
            "Detector por cierre de dedos: solo 22 % de acierto; el agarre real se ve en el movimiento de la mano.",
        ],
        "limites": [
            "Todo se ajustó con una persona (subject-01) y 2 cámaras; con otras personas y ángulos se espera menos.",
            "Entre cámaras distintas el clasificador baja a 60–74 %.",
            "El 'detector sencillo' de comparación es una aproximación propia.",
            "Con ~40 corridas, diferencias de 1–5 puntos de F1 no son concluyentes.",
        ],
    },
}


def resultados():
    R = json.loads(json.dumps(DEFAULTS))
    for ruta in (os.path.join(BASE, "resultados.json"), os.path.join(DIR_SAL, "resultados.json")):
        if os.path.exists(ruta):
            try:
                R.update(json.load(open(ruta, encoding="utf-8")))
            except Exception:
                pass
    vids = []
    for ruta in sorted(set(glob.glob(os.path.join(BASE, "ablacion_*.csv")) +
                           glob.glob(os.path.join(DIR_SAL, "ablacion_*.csv")))):
        try:
            with open(ruta, encoding="utf-8") as f:
                filas = [{"nombre": r["configuracion"], "det": float(r["deteccion_%"]),
                          "tem": float(r["temblor_px_cuadro2"]), "f1": float(r["F1_eventos_%"])}
                         for r in csv.DictReader(f)]
            vids.append({"nombre": os.path.basename(ruta)[9:-4], "filas": filas})
        except Exception:
            pass
    R["videos"] = vids
    return R


# ---------------------------------------------------------------- analisis
ESTADO = {"fase": "libre", "detalle": "Elige un video para analizar.", "prog": 0.0, "error": None, "job": -1}
JOB = {"t": None}
CERROJO = threading.Lock()


def contar_cuadros(ruta):
    if os.path.isdir(ruta):
        arch = [f for f in os.listdir(ruta) if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))]
        col = [f for f in arch if f.lower().startswith("color")]
        return len(col or arch)
    cap = cv2.VideoCapture(ruta)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    return n


def firma(ruta):
    ruta = os.path.abspath(ruta)
    if os.path.isdir(ruta):
        dato = f"{len(os.listdir(ruta))}"
    else:
        st = os.stat(ruta)
        dato = f"{st.st_size}|{int(st.st_mtime)}"
    dato += f"|{ruta}|{int(os.stat(correr.__file__).st_mtime)}"
    return hashlib.md5(dato.encode()).hexdigest()[:12]


def det_pct(P):
    return 100.0 * float((~np.isnan(P[:, 0, 0])).mean())


def temblor(P):
    ok = ~np.isnan(P[:, 0, 0])
    acc = [np.linalg.norm(P[i] - 2 * P[i + 1] + P[i + 2], axis=1).mean()
           for i in range(len(P) - 2) if ok[i] and ok[i + 1] and ok[i + 2]]
    return float(np.mean(acc)) if acc else float("nan")


def buscar_anotacion(ruta):
    stem = os.path.splitext(os.path.basename(ruta.rstrip("/\\")))[0]
    for c in (f"eventos_{stem}.csv", f"eventos_{stem.split('_')[0]}.csv", f"{stem}.csv"):
        p = os.path.join(DIR_ANOT, c)
        if os.path.exists(p):
            return p
    return None


def analizar(ruta, consola=False):
    """Analiza un video o carpeta de imagenes: MediaPipe solo contra el sistema completo."""
    ruta = os.path.abspath(os.path.expanduser(ruta))
    if not os.path.exists(ruta):
        raise FileNotFoundError("No existe: " + ruta)
    total = max(contar_cuadros(ruta), 1)
    fps = fps_de(ruta)
    es_dir = os.path.isdir(ruta)
    os.makedirs(os.path.join(DIR_SAL, "cache"), exist_ok=True)
    cache = os.path.join(DIR_SAL, "cache", firma(ruta) + ".npz")

    def avisar(detalle, prog):
        ESTADO.update(detalle=detalle, prog=prog)
        if consola:
            print(f"\r{detalle}                ", end="", flush=True)

    if os.path.exists(cache):
        avisar("Cargando resultado guardado…", 0.9)
        d = np.load(cache)
        meta = json.loads(str(d["meta"]))
        PB, PF, ev_b, ev_f = d["base"], d["full"], meta["ev_base"], meta["ev_full"]
    else:
        def mk(fase, nombre):
            return lambda k: avisar(f"{nombre}: cuadro {k} de {total}", (fase + min(k / total, 1.0)) / 2 * 0.9)
        rb = procesar(ruta, set(TODAS), progreso=mk(0, "MediaPipe solo"))
        rf = procesar(ruta, set(), progreso=mk(1, "Sistema completo"))
        PB, PF = a_matriz(rb["pts"]), a_matriz(rf["pts"])
        ev_b = [[int(c), e] for c, e in rb["eventos"]]
        ev_f = [[int(c), e] for c, e in rf["eventos"]]
        np.savez_compressed(cache, base=PB, full=PF, meta=json.dumps({"ev_base": ev_b, "ev_full": ev_f}))

    avisar("Preparando el video…", 0.95)
    cuadros, esc = [], 1.0
    for img in leer_cuadros(ruta):
        if img.shape[1] > ANCHO_MAX:
            esc = ANCHO_MAX / img.shape[1]
            img = cv2.resize(img, None, fx=esc, fy=esc, interpolation=cv2.INTER_AREA)
        cuadros.append(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])[1])
    n = min(len(cuadros), len(PB), len(PF))
    PB, PF = PB[:n], PF[:n]

    m = {"det_b": det_pct(PB), "det_f": det_pct(PF), "tem_b": temblor(PB), "tem_f": temblor(PF)}
    gt = None
    ap = buscar_anotacion(ruta)
    if ap:
        gt = [[c, e] for c, e in metricas.cargar_eventos(ap)]
        tipos = ("agarrar",) if es_dir else ("agarrar", "soltar")
        m["f1_b"] = metricas.f1_eventos([tuple(x) for x in ev_b], [tuple(x) for x in gt], 5, tipos)
        m["f1_f"] = metricas.f1_eventos([tuple(x) for x in ev_f], [tuple(x) for x in gt], 5, tipos)
    return {"nombre": os.path.basename(ruta.rstrip("/\\")), "n": n, "fps": float(fps), "esc": esc,
            "cuadros": cuadros, "PB": PB, "PF": PF, "ev_b": ev_b, "ev_f": ev_f, "gt": gt,
            "modo": "un_agarre" if es_dir else "multiple", "metr": m}


def trabajo_en_hilo(ruta):
    try:
        ESTADO.update(fase="trabajando", detalle="Iniciando…", prog=0.0, error=None)
        JOB["t"] = analizar(ruta)
        ESTADO.update(fase="listo", detalle="Listo: " + JOB["t"]["nombre"], prog=1.0, job=ESTADO["job"] + 1)
    except Exception as e:
        traceback.print_exc()
        ESTADO.update(fase="error", error=str(e), detalle="Error: " + str(e))
    finally:
        CERROJO.release()


def iniciar(ruta):
    if not CERROJO.acquire(blocking=False):
        return {"error": "Ya hay un análisis en curso."}
    threading.Thread(target=trabajo_en_hilo, args=(ruta,), daemon=True).start()
    return {"ok": True}


# ----------------------------------------------------------------- dibujo
def dibujar(img, P, eventos, i, titulo, esc, sk):
    out = img.copy()
    hay = not np.isnan(P[0, 0])
    if hay and sk:
        Q = (P * esc).astype(int)
        for a, b in CONEX:
            cv2.line(out, tuple(Q[a]), tuple(Q[b]), (0, 220, 0), 2, cv2.LINE_AA)
        for x, y in Q:
            cv2.circle(out, (int(x), int(y)), 3, (0, 0, 255), -1, cv2.LINE_AA)
    cv2.rectangle(out, (0, 0), (out.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(out, titulo, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    if not hay:
        cv2.putText(out, "SIN MANO", (8, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (60, 60, 255), 2, cv2.LINE_AA)
    for c, e in eventos:
        if c <= i < c + 15:
            col = (0, 200, 255) if e == "agarrar" else (255, 120, 200)
            cv2.putText(out, e.upper(), (8, out.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX, 1.1, col, 3, cv2.LINE_AA)
    return out


def render(T, i, sk):
    img = cv2.imdecode(T["cuadros"][i], cv2.IMREAD_COLOR)
    izq = dibujar(img, T["PB"][i], T["ev_b"], i, "MediaPipe solo", T["esc"], sk)
    der = dibujar(img, T["PF"][i], T["ev_f"], i, "Nuestro sistema", T["esc"], sk)
    sep = np.full((img.shape[0], 4, 3), 255, np.uint8)
    return cv2.imencode(".jpg", cv2.hconcat([izq, sep, der]), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


# --------------------------------------------------------------- servidor
ARCHIVOS_CODIGO = ["correr.py", "panel.py", "evaluador_dexycb.py", "entrenar_agarre.py", "metricas.py",
                   "ablacion.py", "lado_a_lado.py", "anotar.py", "LEEME.md", "requirements.txt"]


def listar_videos():
    out = []
    for ext in ("mp4", "mov", "avi", "mkv", "m4v"):
        for p in sorted(glob.glob(os.path.join(DIR_VIDEOS, "*." + ext)) + glob.glob(os.path.join(DIR_VIDEOS, "*." + ext.upper()))):
            out.append({"nombre": os.path.basename(p), "ruta": p})
    sub = os.path.join(DIR_SAL, "subidos")
    for p in sorted(glob.glob(os.path.join(sub, "*"))):
        out.append({"nombre": "(subido) " + os.path.basename(p), "ruta": p})
    return out


class Manejador(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _enviar(self, cuerpo, tipo, codigo=200):
        if isinstance(cuerpo, str):
            cuerpo = cuerpo.encode("utf-8")
        try:
            self.send_response(codigo)
            self.send_header("Content-Type", tipo)
            self.send_header("Content-Length", str(len(cuerpo)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(cuerpo)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, obj, codigo=200):
        self._enviar(json.dumps(obj, ensure_ascii=False), "application/json; charset=utf-8", codigo)

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        T = JOB["t"]
        if u.path == "/":
            self._enviar(PAGINA.replace("__EQUIPO__", EQUIPO), "text/html; charset=utf-8")
        elif u.path == "/api/estado":
            self._json(ESTADO)
        elif u.path == "/api/lista":
            self._json(listar_videos())
        elif u.path == "/api/resultados":
            self._json(resultados())
        elif u.path == "/api/archivos":
            self._json([a for a in ARCHIVOS_CODIGO if os.path.exists(os.path.join(BASE, a))])
        elif u.path == "/api/codigo":
            a = (q.get("archivo") or [""])[0]
            if a in ARCHIVOS_CODIGO and os.path.exists(os.path.join(BASE, a)):
                self._enviar(open(os.path.join(BASE, a), encoding="utf-8").read(), "text/plain; charset=utf-8")
            else:
                self._enviar("no encontrado", "text/plain", 404)
        elif u.path == "/api/trabajo":
            if T is None:
                self._json({"error": "sin trabajo"}, 404)
                return
            self._json({"nombre": T["nombre"], "n": T["n"], "fps": T["fps"], "modo": T["modo"],
                        "ev_b": T["ev_b"], "ev_f": T["ev_f"], "gt": T["gt"], "metr": T["metr"],
                        "det_b": [int(x) for x in ~np.isnan(T["PB"][:, 0, 0])],
                        "det_f": [int(x) for x in ~np.isnan(T["PF"][:, 0, 0])]})
        elif u.path.startswith("/frame/"):
            try:
                i = int(u.path[7:].split(".")[0])
                sk = (q.get("sk") or ["1"])[0] != "0"
                self._enviar(render(T, max(0, min(i, T["n"] - 1)), sk), "image/jpeg")
            except Exception:
                self._enviar("error", "text/plain", 404)
        else:
            self._enviar("no encontrado", "text/plain", 404)

    def do_POST(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        largo = int(self.headers.get("Content-Length") or 0)
        cuerpo = self.rfile.read(largo) if largo else b""
        if u.path == "/api/procesar":
            try:
                ruta = json.loads(cuerpo.decode("utf-8"))["ruta"].strip().strip('"').strip("'")
            except Exception:
                self._json({"error": "petición inválida"}, 400)
                return
            ruta = os.path.expanduser(ruta)
            if not os.path.exists(ruta):
                self._json({"error": "No existe esa ruta: " + ruta})
                return
            self._json(iniciar(ruta))
        elif u.path == "/api/subir":
            nombre = os.path.basename((q.get("nombre") or ["video.mp4"])[0]) or "video.mp4"
            carpeta = os.path.join(DIR_SAL, "subidos")
            os.makedirs(carpeta, exist_ok=True)
            destino = os.path.join(carpeta, nombre)
            with open(destino, "wb") as f:
                f.write(cuerpo)
            self._json(iniciar(destino))
        else:
            self._json({"error": "no encontrado"}, 404)


def servir(puerto=8765, abrir=True):
    srv = None
    for p in range(puerto, puerto + 20):
        try:
            srv = ThreadingHTTPServer(("127.0.0.1", p), Manejador)
            break
        except OSError:
            continue
    if srv is None:
        raise SystemExit("No encontré un puerto libre.")
    url = f"http://localhost:{srv.server_address[1]}"
    print("Panel listo en", url, " (Ctrl+C para cerrar)")
    if abrir:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nCerrado.")
    return srv


# ------------------------------------------------------------------ pagina
PAGINA = r'''<!doctype html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Proyecto Final · Visión Artificial</title>
<style>
:root{--bg:#f4f6f8;--panel:#fff;--tx:#17202a;--mut:#5d6b7a;--bd:#dde3ea;--ac:#2563eb;--ac2:#e8f0fe;--ok:#16a34a;--bad:#dc2626;--warn:#d97706;--code:#0f172a;--cb:#f8fafc}
@media(prefers-color-scheme:dark){:root{--bg:#0e141b;--panel:#16202b;--tx:#e6edf5;--mut:#93a4b6;--bd:#273444;--ac:#6ea8ff;--ac2:#1b2a40;--ok:#34d399;--bad:#f87171;--warn:#fbbf24;--code:#e6edf5;--cb:#0b121a}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--tx);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
header{background:var(--panel);border-bottom:1px solid var(--bd);padding:12px 24px;display:flex;gap:20px;align-items:center;flex-wrap:wrap}
header h1{font-size:18px;margin:0}header .sub{color:var(--mut);font-size:13px}
nav{display:flex;gap:4px;margin-left:auto}
.tab{background:none;border:0;padding:8px 16px;border-radius:8px;color:var(--mut);font:inherit;font-weight:600;cursor:pointer}
.tab.on{background:var(--ac2);color:var(--ac)}
main{max-width:1380px;margin:0 auto;padding:20px 24px 60px}
.card{background:var(--panel);border:1px solid var(--bd);border-radius:12px;padding:16px}
.row{display:flex;gap:10px;flex-wrap:wrap;align-items:center}
.b,select,input[type=text]{font:inherit;border:1px solid var(--bd);background:var(--panel);color:var(--tx);border-radius:8px;padding:8px 12px}
.b{cursor:pointer;font-weight:600;display:inline-block}.b.p{background:var(--ac);color:#fff;border-color:var(--ac)}
.b:hover{filter:brightness(.96)}
input[type=text]{flex:1;min-width:220px}
#prog{height:8px;background:var(--bd);border-radius:6px;overflow:hidden;margin-top:10px}
#bar{height:100%;width:0;background:var(--ac);transition:width .3s}
#estado{color:var(--mut);font-size:13px;margin-top:6px;min-height:20px}
.visor{margin-top:14px}
.visor img{width:100%;display:block;border-radius:10px;background:#000;aspect-ratio:2/0.75}
#tl{width:100%;height:74px;display:block;margin-top:10px;cursor:pointer;border-radius:6px;background:var(--bg)}
.leyenda{display:flex;gap:16px;flex-wrap:wrap;font-size:12px;color:var(--mut);margin-top:6px}
.leyenda i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
input[type=range]{flex:1;min-width:200px;accent-color:var(--ac)}
.cols{display:grid;grid-template-columns:1.3fr 1fr;gap:14px;margin-top:14px}
@media(max-width:900px){.cols{grid-template-columns:1fr}}
table{border-collapse:collapse;width:100%}th,td{padding:8px 10px;border-bottom:1px solid var(--bd);text-align:right;font-variant-numeric:tabular-nums}
th:first-child,td:first-child{text-align:left}th{color:var(--mut);font-size:12px;text-transform:uppercase;letter-spacing:.04em}
.chip{display:inline-block;margin:3px 6px 3px 0;padding:4px 10px;border-radius:20px;background:var(--ac2);color:var(--ac);font-size:13px;font-weight:600;cursor:pointer;border:0}
.vacio{padding:70px 20px;text-align:center;color:var(--mut)}
.metr{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px;margin:14px 0}
.m h3{margin:0 0 2px;font-size:14px;color:var(--mut);font-weight:600}
.dl{font-size:30px;font-weight:700;margin:2px 0 8px}.dl small{font-size:14px;font-weight:600;margin-left:6px}
.good{color:var(--ok)}.badc{color:var(--bad)}
.bar{display:flex;align-items:center;gap:8px;margin:4px 0;font-size:13px}.bar span.l{width:78px;color:var(--mut)}
.bar div.t{flex:1;background:var(--bd);height:12px;border-radius:6px;overflow:hidden}.bar div.t div{height:100%;border-radius:6px}
.bar b{width:54px;text-align:right}
ul.n{margin:6px 0 0;padding-left:20px}ul.n li{margin:5px 0}
.grid3{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:14px;margin-top:14px}
.flow{display:flex;gap:8px;align-items:stretch;flex-wrap:wrap;margin:10px 0}
.box{flex:1;min-width:150px;border:1px solid var(--bd);border-radius:10px;padding:10px 12px;background:var(--panel)}
.box b{display:block;font-size:14px}.box span{font-size:12px;color:var(--mut)}.box em{display:inline-block;margin-top:4px;font-size:11px;font-style:normal;background:var(--ac2);color:var(--ac);padding:1px 7px;border-radius:10px;font-weight:600}
.arr{align-self:center;color:var(--mut);font-size:20px}
.box.o{border-color:var(--ac)}
.codigo{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:10px}
pre.cd{margin:0;background:var(--cb);border:1px solid var(--bd);border-radius:10px;padding:12px 0;overflow:auto;max-height:72vh;font:13px/1.5 ui-monospace,Menlo,Consolas,monospace;color:var(--code)}
pre.cd div{display:flex;padding:0 14px;white-space:pre}pre.cd .t{white-space:pre}pre.cd div i{color:var(--mut);width:42px;flex:none;font-style:normal;user-select:none;text-align:right;padding-right:14px}
.k{color:#c026d3;font-weight:600}.s{color:#059669}.c{color:#6b7c8f;font-style:italic}.nu{color:#d97706}
@media(prefers-color-scheme:dark){.k{color:#e879f9}.s{color:#6ee7b7}.nu{color:#fbbf24}}
h2{font-size:18px;margin:22px 0 8px}h2:first-child{margin-top:0}
</style></head><body>
<header><div><h1>Proyecto Final · Visión Artificial</h1><div class="sub">Del video de celular a la demostración para robot · __EQUIPO__</div></div>
<nav><button class="tab on" data-t="demo" onclick="tab('demo')">Demo</button><button class="tab" data-t="res" onclick="tab('res')">Resultados</button><button class="tab" data-t="met" onclick="tab('met')">Método</button><button class="tab" data-t="cod" onclick="tab('cod')">Código</button><button class="b" onclick="document.documentElement.requestFullscreen&&document.documentElement.requestFullscreen()" title="Pantalla completa">⛶</button></nav></header>
<main>
<section id="s-demo">
 <div class="card">
  <div class="row"><select id="sel"><option value="">— videos de la carpeta videos/ —</option></select>
   <input type="text" id="ruta" placeholder="…o escribe la ruta de un video o carpeta de imágenes">
   <button class="b p" onclick="analizar()">Analizar</button>
   <label class="b" style="cursor:pointer">Subir video…<input type="file" id="arch" accept="video/*" hidden onchange="subir(this.files[0])"></label></div>
  <div id="prog" hidden><div id="bar"></div></div><div id="estado">Elige un video para analizar.</div>
 </div>
 <div id="vacio" class="card vacio" style="margin-top:14px"><b>Aquí aparecerá el video lado a lado</b><br>MediaPipe solo (izquierda) contra el sistema completo (derecha). El primer análisis de un video tarda 1–3 minutos; luego queda guardado.</div>
 <div id="visor" class="visor" hidden>
  <div class="card"><img id="frame" alt="video lado a lado">
   <div class="row" style="margin-top:10px"><button class="b p" id="bPlay" onclick="toggle()">▶ Reproducir</button>
    <button class="b" onclick="mover(-1)">◀</button><button class="b" onclick="mover(1)">▶</button>
    <input type="range" id="sl" min="0" max="0" value="0" oninput="pause();setFrame(+this.value)">
    <span id="lbl" style="color:var(--mut);min-width:190px;text-align:right"></span>
    <select id="vel" onchange="S.speed=+this.value"><option value="0.25">0.25×</option><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option></select>
    <label style="color:var(--mut)"><input type="checkbox" id="sk" checked onchange="S.sk=this.checked;setFrame(S.i)"> puntos</label></div>
   <canvas id="tl"></canvas>
   <div class="leyenda"><span><i style="background:var(--ok)"></i>mano encontrada</span><span><i style="background:var(--bad)"></i>sin mano</span><span><i style="background:#d97706"></i>agarrar (sistema)</span><span><i style="background:#7c3aed"></i>soltar (sistema)</span><span><i style="background:none;border:2px solid #2563eb"></i>anotación manual</span><span>clic en la línea de tiempo para saltar · barra espaciadora: pausa · ← →: cuadro</span></div>
  </div>
  <div class="cols"><div class="card"><h2>Este video</h2><table id="tm"></table></div>
   <div class="card"><h2>Eventos detectados</h2><div id="ev"></div></div></div>
 </div>
</section>
<section id="s-res" hidden></section>
<section id="s-met" hidden>
 <div class="card"><h2>Diagrama de bloques</h2>
  <div class="flow"><div class="box"><b>Video</b><span>celular, 30 fps</span></div><div class="arr">→</div>
   <div class="box o"><b>1 · Iluminación</b><span>gamma adaptativa + CLAHE</span><br><em>curso 2.4</em></div><div class="arr">→</div>
   <div class="box"><b>MediaPipe Hands</b><span>21 puntos por cuadro</span></div><div class="arr">→</div>
   <div class="box o"><b>2 · Recorte y piel</b><span>si falla: segmentación YCrCb + morfología, recorte ampliado y reintento</span><br><em>2.6 · 1.5 · 4.3–4.5</em></div><div class="arr">→</div>
   <div class="box o"><b>3 · Flujo óptico</b><span>Lucas-Kanade rellena cuadros perdidos</span><br><em>6.5</em></div><div class="arr">→</div>
   <div class="box o"><b>4 · Kalman (RTS)</b><span>suaviza con cuadros pasados y futuros: sin temblor y sin retraso</span><br><em>6.1</em></div><div class="arr">→</div>
   <div class="box"><b>puntos.csv</b><span>21 puntos × cuadro</span></div></div>
  <div class="flow"><div class="box"><b>puntos suavizados</b><span>trayectoria de la mano</span></div><div class="arr">→</div>
   <div class="box o"><b>5 · Rasgos de movimiento</b><span>velocidad (÷ tamaño de palma), dirección y cierre de dedos en una ventana de ±12 cuadros</span><br><em>5.1</em></div><div class="arr">→</div>
   <div class="box o"><b>Clasificador k-NN</b><span>aprende el momento en que la mano frena y levanta el objeto</span><br><em>5.5 · 5.7</em></div><div class="arr">→</div>
   <div class="box"><b>eventos.csv</b><span>cuadro y evento (agarrar / soltar)</span></div></div></div>
 <div class="grid3">
  <div class="card"><h2>Por qué así</h2><ul class="n"><li>El procesamiento es <b>sin conexión</b> (procesa el video completo), así que el filtro puede mirar el futuro: quita el temblor sin atrasar los puntos.</li><li>El ruido de medición de Kalman depende de la fuente: MediaPipe pesa más que el recorte, y el flujo óptico casi nada.</li><li>El agarre real se nota en el <b>movimiento</b> (la mano frena y sube), no en el cierre de los dedos.</li></ul></div>
  <div class="card"><h2>Reglas del reto</h2><ul class="n"><li>Corre sin GPU, con un solo comando: <code>python correr.py --entrada … --salida …</code></li><li>Se usa un modelo ya entrenado (MediaPipe); el k-NN se entrenó solo con subject-01.</li><li>Ningún resultado se corrige a mano.</li></ul></div>
  <div class="card"><h2>Datos</h2><ul class="n"><li>DexYCB subject-01 (CC BY-NC 4.0): 79 secuencias completas, 2 cámaras.</li><li>3 videos propios de 30–60 s: buena luz, poca luz y movimiento rápido, con 10 eventos anotados a mano cada uno.</li></ul></div></div>
</section>
<section id="s-cod" hidden><div class="card"><div class="codigo" id="cl"></div><pre class="cd" id="cd"></pre></div></section>
</main>
<script>
const $=s=>document.querySelector(s),$$=s=>[...document.querySelectorAll(s)];
const S={n:0,fps:30,i:0,playing:false,speed:1,sk:true,job:-1,tr:null,timer:null,poll:null,tlimg:null};
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const f1=(x,d=1)=>Number(x).toFixed(d);
async function api(u,o){const r=await fetch(u,o);return r.json();}
function tab(id){$$('.tab').forEach(b=>b.classList.toggle('on',b.dataset.t===id));$$('main section').forEach(s=>s.hidden=s.id!=='s-'+id);
 if(id==='res')cargaRes();if(id==='cod'&&!S.cod)cargaCodLista();if(id==='demo'&&S.tr)construirTL();}
/* ---------- Demo ---------- */
async function lista(){const L=await api('/api/lista');$('#sel').innerHTML='<option value="">— videos de la carpeta videos/ —</option>'+L.map(x=>`<option value="${esc(x.ruta)}">${esc(x.nombre)}</option>`).join('');}
function msg(t){$('#estado').textContent=t;}
async function analizar(){const ruta=$('#ruta').value.trim()||$('#sel').value;if(!ruta){msg('Elige un video de la lista o escribe una ruta.');return;}
 const r=await api('/api/procesar',{method:'POST',body:JSON.stringify({ruta})});if(r.error){msg(r.error);return;}empezar();}
async function subir(f){if(!f)return;msg('Subiendo '+f.name+'…');const r=await api('/api/subir?nombre='+encodeURIComponent(f.name),{method:'POST',body:f});if(r.error){msg(r.error);return;}lista();empezar();}
function empezar(){pause();clearInterval(S.poll);S.poll=setInterval(poll,500);poll();}
async function poll(){const e=await api('/api/estado');$('#prog').hidden=e.fase!=='trabajando';$('#bar').style.width=(100*e.prog)+'%';msg(e.detalle);
 if(e.fase!=='trabajando'){clearInterval(S.poll);if(e.fase==='listo'&&e.job!==S.job)await cargar(e.job);}}
async function cargar(job){pause();const t=await api('/api/trabajo');S.tr=t;S.job=job;S.n=t.n;S.fps=t.fps||30;S.i=0;$('#sl').max=t.n-1;
 $('#vacio').hidden=true;$('#visor').hidden=false;panelDatos();construirTL();setFrame(0);}
function panelDatos(){const t=S.tr,m=t.metr;let h='<tr><th></th><th>MediaPipe solo</th><th>Nuestro sistema</th></tr>';
 const fila=(n,a,b,d,bajo)=>{const mejor=bajo?b<a:b>a;return `<tr><td>${n}</td><td>${f1(a,d)}</td><td class="${mejor?'good':''}"><b>${f1(b,d)}</b></td></tr>`;};
 h+=fila('Tasa de detección (%)',m.det_b,m.det_f,1,false)+fila('Temblor (px/cuadro²)',m.tem_b,m.tem_f,2,true);
 if(m.f1_f!==undefined)h+=fila('F1 de eventos (%)',m.f1_b,m.f1_f,1,false);
 h+=`<tr><td colspan="3" style="text-align:left;color:var(--mut);font-size:12px">${t.nombre} · ${t.n} cuadros · ${f1(t.fps,0)} fps${m.f1_f===undefined?' · sin anotación manual: no se calcula el F1':''}</td></tr>`;
 $('#tm').innerHTML=h;
 const chips=(L,nom)=>L.length?L.map(([c,e])=>`<button class="chip" onclick="pause();setFrame(${c})">${e} · cuadro ${c} (${(c/S.fps).toFixed(1)} s)</button>`).join(''):'<span style="color:var(--mut)">ninguno</span>';
 $('#ev').innerHTML='<div style="color:var(--mut);font-size:13px;margin-bottom:4px">Nuestro sistema</div>'+chips(t.ev_f)+'<div style="color:var(--mut);font-size:13px;margin:10px 0 4px">MediaPipe solo (con el mismo detector de eventos)</div>'+chips(t.ev_b)+(t.gt?'<div style="color:var(--mut);font-size:13px;margin:10px 0 4px">Anotación manual (verdad)</div>'+chips(t.gt):'');}
function construirTL(){const c=$('#tl'),W=c.clientWidth,H=74,d=devicePixelRatio||1,t=S.tr;if(!t||!W)return;
 const o=document.createElement('canvas');o.width=W*d;o.height=H*d;const g=o.getContext('2d');g.scale(d,d);
 const cs=getComputedStyle(document.documentElement),ok=cs.getPropertyValue('--ok'),bad=cs.getPropertyValue('--bad'),mu=cs.getPropertyValue('--mut');
 g.font='11px system-ui';g.fillStyle=mu;g.fillText('MediaPipe solo',2,10);g.fillText('Nuestro sistema',2,38);
 const w=Math.max(W/t.n,1);[[t.det_b,13],[t.det_f,41]].forEach(([a,y])=>{for(let k=0;k<t.n;k++){g.fillStyle=a[k]?ok:bad;g.fillRect(k*W/t.n,y,w,15);}});
 t.ev_f.forEach(([c,e])=>{g.fillStyle=e==='agarrar'?'#d97706':'#7c3aed';g.fillRect(c*W/t.n-1.5,60,3,13);});
 if(t.gt)t.gt.forEach(([c,e])=>{g.strokeStyle='#2563eb';g.lineWidth=2;g.beginPath();g.arc(c*W/t.n,66,5,0,6.3);g.stroke();});
 S.tlimg=o;S.tlW=W;S.tlH=H;S.tlD=d;drawTL();}
function drawTL(){const c=$('#tl');if(!S.tlimg||!c.clientWidth)return;if(c.clientWidth!==S.tlW){construirTL();return;}
 c.width=S.tlW*S.tlD;c.height=S.tlH*S.tlD;const g=c.getContext('2d');g.drawImage(S.tlimg,0,0);g.scale(S.tlD,S.tlD);
 g.fillStyle=getComputedStyle(document.documentElement).getPropertyValue('--tx');g.fillRect(S.i*S.tlW/S.n-1,0,2,S.tlH);}
const url=i=>`/frame/${i}.jpg?sk=${S.sk?1:0}&j=${S.job}`;
function ui(){$('#sl').value=S.i;$('#lbl').textContent=`cuadro ${S.i} / ${S.n-1} · ${(S.i/S.fps).toFixed(2)} s`;drawTL();}
function setFrame(i){S.i=Math.max(0,Math.min(S.n-1,i));$('#frame').src=url(S.i);ui();}
function mover(d){pause();setFrame(S.i+d);}
function toggle(){S.playing?pause():play();}
function play(){if(!S.tr)return;if(S.i>=S.n-1)S.i=0;S.playing=true;$('#bPlay').textContent='⏸ Pausa';loop();}
function pause(){S.playing=false;clearTimeout(S.timer);$('#bPlay').textContent='▶ Reproducir';}
function loop(){if(!S.playing)return;const t0=performance.now(),im=new Image();
 im.onload=()=>{if(!S.playing)return;$('#frame').src=im.src;ui();const dt=1000/(S.fps*S.speed),w=Math.max(0,dt-(performance.now()-t0));
  S.timer=setTimeout(()=>{if(S.i<S.n-1){S.i++;loop();}else pause();},w);};im.onerror=pause;im.src=url(S.i);}
$('#tl').addEventListener('click',e=>{if(!S.tr)return;const r=e.target.getBoundingClientRect();pause();setFrame(Math.round((e.clientX-r.left)/r.width*(S.n-1)));});
document.addEventListener('keydown',e=>{if(!$('#s-demo').hidden&&S.tr&&!/INPUT|SELECT/.test(e.target.tagName)){
 if(e.code==='Space'){e.preventDefault();toggle();}else if(e.key==='ArrowRight')mover(e.shiftKey?10:1);else if(e.key==='ArrowLeft')mover(e.shiftKey?-10:-1);}});
addEventListener('resize',()=>{if(S.tr)construirTL();});
/* ---------- Resultados ---------- */
async function cargaRes(){const R=await api('/api/resultados'),el=$('#s-res');let h='';const D=R.dexycb;
 h+=`<h2>${esc(D.titulo)}</h2><div style="color:var(--mut)">${esc(D.detalle)}</div><div class="metr">`;
 D.metricas.forEach(m=>{const bajo=m.mejor==='bajo',mx=Math.max(m.mp,m.sis)*1.12,ch=bajo?100*(m.sis-m.mp)/m.mp:m.sis-m.mp,mej=bajo?m.sis<m.mp:m.sis>m.mp;
  const dl=bajo?`${ch>0?'+':''}${f1(ch,0)} %`:`${ch>0?'+':''}${f1(ch,1)} pts`;
  h+=`<div class="card m"><h3>${esc(m.nombre)}${bajo?' · menos es mejor':''}</h3><div class="dl ${mej?'good':'badc'}">${f1(m.sis,2)}<small>${dl}</small></div>
  <div class="bar"><span class="l">MediaPipe</span><div class="t"><div style="width:${100*m.mp/mx}%;background:#94a3b8"></div></div><b>${f1(m.mp,2)}</b></div>
  <div class="bar"><span class="l">Sistema</span><div class="t"><div style="width:${100*m.sis/mx}%;background:var(--ac)"></div></div><b>${f1(m.sis,2)}</b></div>${m.nota?`<div style="font-size:12px;color:var(--mut);margin-top:6px">${esc(m.nota)}</div>`:''}</div>`;});
 h+=`</div><div style="color:var(--mut);font-size:13px">${esc(D.ref||'')}</div>`;
 const tabla=(A,cols)=>{let t='<table><tr><th>Configuración</th>'+cols.map(c=>`<th>${c[1]}</th>`).join('')+'</tr>';
  const best={};cols.forEach(c=>{const v=A.map(r=>r[c[0]]).filter(x=>x!==undefined);best[c[0]]=c[2]?Math.min(...v):Math.max(...v);});
  A.forEach(r=>{t+=`<tr><td${/completo/.test(r.nombre)?' style="font-weight:700"':''}>${esc(r.nombre)}</td>`+cols.map(c=>{const v=r[c[0]];return `<td${v===best[c[0]]?' class="good"':''}>${v===undefined?'–':f1(v,c[3]||1)}</td>`;}).join('')+'</tr>';});return t+'</table>';};
 h+=`<h2>${esc(R.ablacion.titulo)}</h2><div class="card">${tabla(R.ablacion.filas,[['det','Detección %'],['pck','PCK@10 %'],['tem','Temblor',1,2],['f1','F1 agarre %']])}<div style="font-size:12px;color:var(--mut);margin-top:8px">Verde = mejor valor de la columna. Con ~40 corridas, diferencias de 1–5 puntos de F1 no son concluyentes.</div></div>`;
 if(R.videos&&R.videos.length){h+='<h2>Videos propios (ablación)</h2>';R.videos.forEach(v=>{h+=`<div class="card" style="margin-bottom:12px"><b>${esc(v.nombre)}</b>${tabla(v.filas,[['det','Detección %'],['tem','Temblor',1,2],['f1','F1 eventos %']])}</div>`;});}
 else h+='<h2>Videos propios</h2><div class="card" style="color:var(--mut)">Aún no hay tablas. Genera una con <code>python ablacion.py --entrada ../videos/video1_buena_luz.mp4 --gt ../anotaciones/eventos_video1.csv --nombre video1</code> y recarga esta pestaña.</div>';
 const lst=(t,L)=>`<div class="card"><h2>${t}</h2><ul class="n">${L.map(x=>`<li>${esc(x)}</li>`).join('')}</ul></div>`;
 h+=`<div class="grid3">${lst('Lo que funcionó',R.notas.funciono)}${lst('Lo que no funcionó',R.notas.no_funciono)}${lst('Límites honestos',R.notas.limites)}</div>`;el.innerHTML=h;}
/* ---------- Código ---------- */
async function cargaCodLista(){S.cod=true;const L=await api('/api/archivos');$('#cl').innerHTML=L.map(a=>`<button class="b" data-a="${a}" onclick="verCod('${a}')">${a}</button>`).join('');verCod(L[0]);}
const KW=new Set('def class return if elif else for while in not and or is import from as try except finally with lambda None True False pass break continue raise yield global del assert'.split(' '));
function hl(txt){const out=[];let tri=null;for(const L of txt.split('\n')){let h='',i=0;
  if(tri){const k=L.indexOf(tri);if(k<0){out.push(`<span class="s">${esc(L)}</span>`);continue;}h+=`<span class="s">${esc(L.slice(0,k+3))}</span>`;i=k+3;tri=null;}
  const re=/(#.*$)|("{3}|'{3})|("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|(\b\d+\.?\d*\b)|([A-Za-z_]\w*)/g;re.lastIndex=i;let last=i,m;
  while((m=re.exec(L))){h+=esc(L.slice(last,m.index));
   if(m[1])h+=`<span class="c">${esc(m[1])}</span>`;
   else if(m[2]){const k=L.indexOf(m[2],m.index+3);if(k<0){h+=`<span class="s">${esc(L.slice(m.index))}</span>`;tri=m[2];last=L.length;break;}h+=`<span class="s">${esc(L.slice(m.index,k+3))}</span>`;re.lastIndex=k+3;last=k+3;continue;}
   else if(m[3])h+=`<span class="s">${esc(m[3])}</span>`;else if(m[4])h+=`<span class="nu">${m[4]}</span>`;else h+=KW.has(m[5])?`<span class="k">${m[5]}</span>`:m[5];
   last=re.lastIndex;}
  h+=esc(L.slice(last));out.push(h);}return out;}
async function verCod(a){$$('#cl button').forEach(b=>b.classList.toggle('p',b.dataset.a===a));const t=await (await fetch('/api/codigo?archivo='+a)).text();
 const py=/\.py$/.test(a),L=py?hl(t):t.split('\n').map(esc);$('#cd').innerHTML=L.map((x,i)=>`<div><i>${i+1}</i><span class="t">${x||' '}</span></div>`).join('');}
lista();
</script></body></html>
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--puerto", type=int, default=8765)
    ap.add_argument("--no_abrir", action="store_true", help="no abrir el navegador automaticamente")
    ap.add_argument("--precargar", nargs="*", help="videos a analizar antes de la presentacion")
    a = ap.parse_args()
    if a.precargar:
        for r in a.precargar:
            print("\nAnalizando", r)
            analizar(r, consola=True)
        print("\nListo: esos videos cargaran al instante en el panel.")
    servir(a.puerto, not a.no_abrir)


if __name__ == "__main__":
    main()
