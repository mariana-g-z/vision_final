# Proyecto Final - Vision Artificial

Seguimiento de mano y deteccion de agarre/suelta a partir de video de celular. Corre sin GPU.

## Instalacion
Python 3.9 - 3.11 recomendado.

    pip install -r requirements.txt

## Uso (un solo comando)

    python correr.py --entrada <video o carpeta de imagenes> --salida <carpeta>

Genera en la carpeta de salida:
- `puntos.csv`: `cuadro,x0,y0,...,x20,y20` (vacio si no hay mano)
- `eventos.csv`: `cuadro,evento` (agarrar / soltar)

Para carpetas de imagenes (DexYCB) los cuadros se ordenan por nombre de archivo y el
`cuadro` es el indice desde 0.

## Etapas del sistema
`clahe` (gamma + CLAHE), `recorte` (recorte y ampliacion de la mano), `piel`
(segmentacion YCrCb + morfologia), `flujo` (flujo optico Lucas-Kanade) y `kalman`
(suavizador de Kalman RTS: usa cuadros pasados y futuros, asi no atrasa los puntos).

Eventos:
- Carpeta de imagenes (formato DexYCB): clasificador k-NN con rasgos de movimiento de la mano
  (`modelo_agarre.npz`, debe quedar junto a `correr.py`). Emite un solo `agarrar` por secuencia.
  Si falta el modelo usa un detector de respaldo basado en el cierre de la mano.
- Video: cierre de la mano con histeresis (agarrar y soltar, varios por video).

## Reentrenar el clasificador de agarre (opcional)

    python evaluador_dexycb.py --raiz ../datos/dexycb --cada 2 --exportar ../salidas/series_dexycb.npz
    python entrenar_agarre.py --series ../salidas/series_dexycb.npz --salida modelo_agarre.npz

## Evaluar en DexYCB (el modelo se entreno con --cada 2 --inicio 0; para una cifra honesta usar --inicio 1)

    python evaluador_dexycb.py --raiz ../datos/dexycb --cada 2 --inicio 1
    python evaluador_dexycb.py --raiz ../datos/dexycb --cada 4 --inicio 1 --ablacion

## Panel de presentacion (aplicacion grafica)

    python panel.py
    python panel.py --precargar ../videos/video1_buena_luz.mp4 ../videos/video2_poca_luz.mp4 ../videos/video3_rapido.mp4

Abre http://localhost:8765 en el navegador. Pestanas: Demo (video lado a lado con reproductor y linea de
tiempo; analiza un video de la carpeta `videos/`, una ruta, una carpeta de imagenes o un video subido),
Resultados, Metodo (diagrama de bloques) y Codigo. Corre local, sin internet y sin GPU.
`--precargar` analiza los videos antes de la presentacion; despues cargan al instante.
Si hay `../anotaciones/eventos_<video>.csv` se muestra tambien el F1 de eventos de ese video.
Edita `EQUIPO` en `panel.py` con el nombre del equipo.

## Ablacion y metricas

    python correr.py --entrada v.mp4 --salida out --desactivar clahe,kalman
    python metricas.py --salida out --gt eventos_gt.csv
    python ablacion.py --entrada v.mp4 --gt eventos_gt.csv --nombre video1
    python lado_a_lado.py --entrada v.mp4 --salida lado_a_lado.mp4

`eventos_gt.csv` lleva `cuadro,evento` con las anotaciones manuales.

## Parametros ajustables
`--q`, `--r` (Kalman; defecto 0.3 y 4.0), `--desfase_agarrar`, `--desfase_soltar` (ajuste fino con los videos anotados).
