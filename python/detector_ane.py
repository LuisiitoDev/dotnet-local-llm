import time
import threading
from pathlib import Path

import coremltools as ct
import cv2
import mediapipe as mp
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
MIN_PUNTOS = 5  # trazos más cortos se descartan
SOLTAR_FRAMES = 8  # frames seguidos sin gesto para cerrar el trazo
BASE = Path(__file__).parent
# ---------------------


def cargar(pt):
    """Exporta el .pt a Core ML si hace falta y lo carga para el ANE."""
    ml = BASE / pt.replace(".pt", ".mlpackage")
    if not ml.exists():
        YOLO(str(BASE / pt)).export(format="coreml", nms=True)
    return ct.models.MLModel(str(ml), compute_units=ct.ComputeUnit.CPU_AND_NE)


modelo = cargar("yolov8n.pt")  # alertas por objeto
hands = mp.solutions.hands.Hands(max_num_hands=1, min_detection_confidence=0.6, min_tracking_confidence=0.5)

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


def dedo_indice(frame):
    """(x, y) en px de la punta del índice si solo el índice está extendido, o None."""
    h, w = frame.shape[:2]
    res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if not res.multi_hand_landmarks:
        return None
    lm = res.multi_hand_landmarks[0].landmark
    muneca = lm[0]

    def extendido(punta, nudillo):
        return np.hypot(lm[punta].x - muneca.x, lm[punta].y - muneca.y) > \
            np.hypot(lm[nudillo].x - muneca.x, lm[nudillo].y - muneca.y)

    if not extendido(8, 6) or any(extendido(t, n) for t, n in ((12, 10), (16, 14), (20, 18))):
        return None
    return (lm[8].x * w, lm[8].y * h)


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


print("Cámara iniciada. Apunta con el índice para dibujar. 'c' limpia el panel, 'q' sale.")

panel = nuevo_panel()
trazo, dibujando, sin_gesto, fallos = [], False, 0, 0
while True:
    ret, frame = cap.read()
    if not ret:
        fallos += 1
        if fallos > 30:
            print("No se pudo acceder a la cámara.")
            break
        continue
    fallos = 0
    frame = cv2.flip(frame, 1)  # espejo: el trazo sigue a la mano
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

    # Trazo con la punta del índice
    p = dedo_indice(frame)
    if p is not None:
        cv2.circle(frame, (int(p[0]), int(p[1])), 8, (0, 0, 255), -1)
        sin_gesto = 0
        if not dibujando and panel["texto"] != "enviando":
            dibujando, trazo = True, []
            panel = nuevo_panel()
            panel["crudo"], panel["texto"] = trazo, "dibujando"
        if dibujando:
            trazo.append([int(p[0]), int(p[1])])
    elif dibujando:
        sin_gesto += 1
        if sin_gesto >= SOLTAR_FRAMES:  # tolera parpadeos de MediaPipe
            dibujando = False
            if len(trazo) >= MIN_PUNTOS:
                panel["texto"] = "enviando"
                threading.Thread(target=pedir_figura, args=(list(trazo), w, h, panel), daemon=True).start()

    cv2.imshow("ANE Vision", np.hstack([frame, dibujar_panel(panel, w, h)]))
    tecla = cv2.waitKey(1) & 0xFF
    if tecla == ord("q"):
        break
    if tecla == ord("c"):
        trazo, dibujando, panel = [], False, nuevo_panel()

cap.release()
cv2.destroyAllWindows()
