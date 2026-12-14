"""Convierte una grabación de pantalla en un MP4 vertical para historias de WhatsApp.

Uso: python story_video.py entrada.mov salida.mp4 [--segundos 30]
Escala el video para que quepa en 1080x1920 (9:16), rellena con negro, limita a 30 fps
y a N segundos, y lo escribe en H.264 (sin audio) con el codificador de macOS.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

ANCHO, ALTO, FPS_MAX = 1080, 1920, 30


def encajar(frame):
    """Escala el cuadro para que quepa en ANCHOxALTO y lo centra sobre negro."""
    h, w = frame.shape[:2]
    k = min(ANCHO / w, ALTO / h)
    nw, nh = round(w * k), round(h * k)
    interp = cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC
    lienzo = np.zeros((ALTO, ANCHO, 3), np.uint8)
    x, y = (ANCHO - nw) // 2, (ALTO - nh) // 2
    lienzo[y : y + nh, x : x + nw] = cv2.resize(frame, (nw, nh), interpolation=interp)
    return lienzo


def convertir(entrada, salida, segundos=30.0):
    """Devuelve (cuadros escritos, fps de salida)."""
    cap = cv2.VideoCapture(str(entrada))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {entrada}")
    fps_in = cap.get(cv2.CAP_PROP_FPS) or FPS_MAX
    fps = min(fps_in, FPS_MAX)
    paso = fps_in / fps  # salta cuadros si la grabación va a 60 fps
    out = cv2.VideoWriter(
        str(salida), cv2.VideoWriter_fourcc(*"avc1"), fps, (ANCHO, ALTO)
    )
    if not out.isOpened():
        raise SystemExit("The H.264 encoder is not available")
    i, siguiente, escritos = 0, 0.0, 0
    while escritos < segundos * fps:
        ok, frame = cap.read()
        if not ok:
            break
        if i >= siguiente:
            out.write(encajar(frame))
            escritos += 1
            siguiente += paso
        i += 1
    cap.release()
    out.release()
    if not escritos:
        Path(salida).unlink(missing_ok=True)
        raise SystemExit(f"{entrada} has no video frames")
    return escritos, fps


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("entrada", type=Path)
    args.add_argument("salida", type=Path)
    args.add_argument("--segundos", type=float, default=30.0)
    a = args.parse_args()
    n, fps = convertir(a.entrada, a.salida, a.segundos)
    print(f"Saved {a.salida} ({n / fps:.1f} s, {ANCHO}x{ALTO}, H.264)")
