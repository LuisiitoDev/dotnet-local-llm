import time
import threading
from pathlib import Path

import coremltools as ct
import cv2
import numpy as np
import requests
from PIL import Image
from ultralytics import YOLO

# --- CONFIGURACIÓN ---
IP_PC = "192.168.100.14"  # IP de la PC con Windows
ALERTA_URL = f"http://{IP_PC}:5080/api/vision-alert"
FIGURA_URL = f"http://{IP_PC}:5080/api/figure"
COOLDOWN_SEGUNDOS = 15
UMBRAL = 0.55
CLASES = {0: "persona", 15: "gato", 16: "perro"}  # índices COCO
MUNECA_DER, HOMBRO_DER = 10, 6  # índices de keypoints COCO
MIN_PUNTOS = 5  # trazos más cortos se descartan
BASE = Path(__file__).parent
# ---------------------


def cargar(pt):
    """Exporta el .pt a Core ML si hace falta y lo carga para el ANE."""
    ml = BASE / pt.replace(".pt", ".mlpackage")
    if not ml.exists():
        YOLO(str(BASE / pt)).export(format="coreml", nms=True)
    return ct.models.MLModel(str(ml), compute_units=ct.ComputeUnit.CPU_AND_NE)


modelo = cargar("yolov8n.pt")  # alertas por objeto
pose_model = cargar("yolov8n-pose.pt")  # muñecas
POSE_OUT = pose_model.get_spec().description.output[0].name

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit("Cámara no disponible (revisa permisos de cámara de la Terminal)")
ultimo_aviso = 0


def a_imagen(frame):
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).resize((640, 640))


def detectar(frame):
    """Devuelve [(x1, y1, x2, y2, etiqueta, confianza)] en píxeles, una clase por caja."""
    h, w = frame.shape[:2]
    out = modelo.predict({"image": a_imagen(frame)})
    conf, cajas = out["confidence"], out["coordinates"]  # cajas: xyxy normalizado
    clase, mejor = conf.argmax(axis=1), conf.max(axis=1)
    res = []
    for i in np.where(mejor >= UMBRAL)[0]:
        if int(clase[i]) not in CLASES:
            continue
        x1, y1, x2, y2 = cajas[i]
        res.append((int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h),
                    CLASES[int(clase[i])], float(mejor[i])))
    return res


def muneca(frame):
    """(x, y) de la muñeca derecha y y del hombro derecho en px, o None."""
    h, w = frame.shape[:2]
    filas = np.array(pose_model.predict({"image": a_imagen(frame)})[POSE_OUT])[0]
    filas = filas[filas[:, 4] >= UMBRAL]
    if len(filas) == 0:
        return None
    kp = filas[np.argmax(filas[:, 4])][6:].reshape(17, 3)
    if kp[MUNECA_DER, 2] < 0.5 or kp[HOMBRO_DER, 2] < 0.5:
        return None
    sx, sy = w / 640, h / 640
    return (kp[MUNECA_DER, 0] * sx, kp[MUNECA_DER, 1] * sy, kp[HOMBRO_DER, 1] * sy)


def enviar_alerta(objeto, confianza):
    """Envía la alerta a la API en .NET sin congelar la cámara."""
    try:
        res = requests.post(ALERTA_URL, json={"objeto": objeto, "confianza": float(confianza)}, timeout=10)
        if res.status_code == 200:
            print(f"[Gemma en 1080 Ti]: {res.json().get('alerta')}")
        else:
            print(f"[Error HTTP {res.status_code}]: {res.text}")
    except Exception as e:
        print(f"[Error de red]: {e}")


def pedir_figura(puntos, w, h, panel):
    """Envía el trazo al LLM; el resultado se guarda en el panel."""
    try:
        res = requests.post(FIGURA_URL, json={"puntos": puntos, "ancho": w, "alto": h}, timeout=10)
        panel["figura"] = res.json() if res.status_code == 200 else None
    except Exception as e:
        print(f"[Error de red figura]: {e}")
        panel["figura"] = None
    panel["texto"] = panel["figura"]["figura"] if panel["figura"] else "sin respuesta"


def dibujar_panel(panel, w, h):
    lienzo = np.zeros((h, w, 3), np.uint8)
    if len(panel["crudo"]) > 1:
        cv2.polylines(lienzo, [np.array(panel["crudo"], np.int32)], False, (0, 255, 0), 2)
    f = panel["figura"]
    if f:
        if f.get("figura") == "circulo" and f.get("centro") and f.get("radio"):
            cv2.circle(lienzo, tuple(map(int, f["centro"])), int(f["radio"]), (255, 128, 0), 2)
        elif f.get("vertices"):
            cv2.polylines(lienzo, [np.array(f["vertices"], np.int32)], f.get("figura") != "linea",
                          (255, 128, 0), 2)
    cv2.putText(lienzo, panel["texto"], (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return lienzo


def nuevo_panel():
    return {"crudo": [], "figura": None, "texto": "listo"}


print("Cámara iniciada. Mano derecha sobre el hombro = dibujar. 'c' limpia el panel, 'q' sale.")

panel = nuevo_panel()
trazo, activo_prev, fallos = [], False, 0
while True:
    ret, frame = cap.read()
    if not ret:
        fallos += 1
        if fallos > 30:
            print("No se pudo acceder a la cámara.")
            break
        continue
    fallos = 0
    h, w = frame.shape[:2]

    # Alertas por objeto (persona/gato/perro)
    dets = detectar(frame)
    for x1, y1, x2, y2, etiqueta, conf in dets:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"{etiqueta} {conf:.0%} [ANE]", (x1, max(y1 - 10, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    ahora = time.time()
    if dets and ahora - ultimo_aviso > COOLDOWN_SEGUNDOS:
        ultimo_aviso = ahora
        mejor = max(dets, key=lambda d: d[5])
        threading.Thread(target=enviar_alerta, args=(mejor[4], mejor[5]), daemon=True).start()

    # Trazo con la mano derecha
    p = muneca(frame)
    activo = p is not None and p[1] < p[2]  # muñeca más arriba que el hombro (y menor = arriba)
    if activo:
        if not activo_prev:
            trazo = []
            panel = nuevo_panel()
            panel["crudo"] = trazo
            panel["texto"] = "dibujando"
        trazo.append([int(p[0]), int(p[1])])
    elif activo_prev and len(trazo) >= MIN_PUNTOS:
        panel["texto"] = "enviando"
        threading.Thread(target=pedir_figura, args=(list(trazo), w, h, panel), daemon=True).start()
    activo_prev = activo

    cv2.imshow("ANE Vision", np.hstack([frame, dibujar_panel(panel, w, h)]))
    tecla = cv2.waitKey(1) & 0xFF
    if tecla == ord("q"):
        break
    if tecla == ord("c"):
        trazo, panel = [], nuevo_panel()

cap.release()
cv2.destroyAllWindows()
