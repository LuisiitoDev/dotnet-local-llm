import argparse
import time
import threading
from pathlib import Path

import coremltools as ct
import cv2
import mediapipe as mp
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

import detector_web as web
from edge.edge_sensor.perception.one_euro import OneEuroFilter

# --- CONFIGURACIÓN ---
IP_PC = "192.168.100.14"  # IP de la PC con Windows
ALERTA_URL = f"http://{IP_PC}:5080/api/vision-alert"
FIGURA_URL = f"http://{IP_PC}:5080/api/figure"
WEB_HOST = "127.0.0.1"  # solo este Mac: la página muestra la cámara y no tiene contraseña
WEB_PUERTO = 8000
COOLDOWN_SEGUNDOS = 15
UMBRAL = 0.55
CLASES = {0: "persona", 15: "gato", 16: "perro"}  # índices COCO (valor que recibe la PC)
CLASES_EN = {"persona": "person", "gato": "cat", "perro": "dog"}  # etiqueta en pantalla
# La PC responde "figura" en español; en pantalla se muestra en inglés
FIGURAS_EN = {"circulo": "circle", "cuadrado": "square", "rectangulo": "rectangle",
              "triangulo": "triangle", "linea": "line", "desconocida": "unknown"}
MIN_PUNTOS = 5  # trazos más cortos se descartan
SOLTAR_FRAMES = 8  # frames seguidos sin gesto para cerrar el trazo
INICIO_FRAMES = 3  # frames seguidos con gesto para abrir un trazo (evita falsos positivos)
RECORTE_EXTREMOS = 2  # puntos que se quitan al inicio y al final (el dedo se estira/encoge)
PUNTOS_ENVIO = 32  # el trazo se remuestrea a N puntos equiespaciados antes de enviarlo
SUAVIZADO = {"min_cutoff": 1.5, "beta": 0.01}  # One Euro sobre la punta del índice (px)
TAM_MENSAJE = 22  # px del mensaje de Gemma (cv2.putText no dibuja acentos ni ñ)
FUENTE_MENSAJE = "Arial.ttf"  # Pillow la busca en las carpetas de fuentes del sistema
BASE = Path(__file__).parent
# ---------------------


def cargar(pt):
    """Exporta el .pt a Core ML si hace falta y lo carga para el ANE."""
    ml = BASE / pt.replace(".pt", ".mlpackage")
    if not ml.exists():
        YOLO(str(BASE / pt)).export(format="coreml", nms=True)
    return ct.models.MLModel(str(ml), compute_units=ct.ComputeUnit.CPU_AND_NE)


def a_imagen(frame):
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).resize((640, 640))


def detectar(modelo, frame):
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


def dedo_indice(hands, frame):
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
            print(f"[Gemma on 1080 Ti]: {res.json().get('alerta')}")
        else:
            print(f"[Error HTTP {res.status_code}]: {res.text}")
    except Exception as e:
        print(f"[Network error]: {e}")


def pedir_figura(puntos, w, h, panel):
    """Envía el trazo a la PC; el resultado se guarda en el panel y se publica en la web."""
    solicitud = {"puntos": puntos, "ancho": w, "alto": h}
    evento = {"hora": time.strftime("%H:%M:%S"), "url": FIGURA_URL, "solicitud": solicitud}
    t0 = time.perf_counter()
    try:
        res = requests.post(FIGURA_URL, json=solicitud, timeout=30)
        evento["status"] = res.status_code
        panel["figura"] = res.json() if res.status_code == 200 else None
        if panel["figura"] is None:
            evento["error"] = res.text[:300]
    except Exception as e:
        print(f"[Network error, shape]: {e}")
        panel["figura"], evento["error"] = None, str(e)
    evento["ida_vuelta_ms"] = round((time.perf_counter() - t0) * 1000)
    evento["respuesta"] = panel["figura"]
    limpia = figura_limpia(panel["figura"], puntos)
    evento["limpia"] = limpia and {"puntos": limpia[0].round(1).tolist(), "cerrada": limpia[1]}
    figura = (panel["figura"] or {}).get("figura")
    panel["texto"] = FIGURAS_EN.get(figura, figura or "no response") if panel["figura"] else "no response"
    web.publicar_figura(evento)


def preparar_trazo(trazo, n=PUNTOS_ENVIO, recorte=RECORTE_EXTREMOS):
    """Limpia el trazo para el LLM: quita los extremos (el dedo se estira o se encoge
    y deja un gancho), elimina puntos repetidos y remuestrea a n puntos equiespaciados
    por longitud de arco, así la densidad no depende de la velocidad ni de los FPS."""
    pts = np.asarray(trazo, float)
    if len(pts) > 2 * recorte + 1:
        pts = pts[recorte:len(pts) - recorte]
    paso = np.hypot(*np.diff(pts, axis=0).T)
    pts = np.vstack([pts[:1], pts[1:][paso > 0.5]])
    if len(pts) < 2:
        return pts.round().astype(int).tolist()
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    t = np.linspace(0.0, s[-1], n)
    res = np.column_stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])])
    return res.round().astype(int).tolist()


def envolver(texto, fuente, ancho):
    """Parte el texto en líneas que caben en `ancho` px (por palabras)."""
    lineas, actual = [], ""
    for palabra in texto.split():
        prueba = f"{actual} {palabra}".strip()
        if actual and fuente.getlength(prueba) > ancho:
            lineas.append(actual)
            actual = palabra
        else:
            actual = prueba
    return lineas + [actual] if actual else lineas


def figura_limpia(f, crudo):
    """Versión perfecta de la figura detectada, en las coordenadas del trazo.

    Devuelve (puntos Nx2, cerrada) o None (desconocida, sin trazo o tipo no soportado).
    El círculo usa centro/radio de la PC y el cuadrado/rectángulo sus vértices; el
    triángulo (la PC no manda vértices) es el triángulo mínimo que encierra el trazo
    y la línea une los extremos del trazo."""
    if not f or len(crudo) < 2:
        return None
    tipo, pts = f.get("figura"), np.asarray(crudo, np.float32)
    if tipo == "circulo":
        if f.get("centro") and f.get("radio"):
            (cx, cy), r = f["centro"], float(f["radio"])
        else:
            (cx, cy), r = cv2.minEnclosingCircle(pts)
        a = np.linspace(0, 2 * np.pi, 72, endpoint=False)
        return np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)]), True
    if tipo in ("cuadrado", "rectangulo"):
        v = f.get("vertices") or cv2.boxPoints(cv2.minAreaRect(pts))
        return np.asarray(v, float), True
    if tipo == "triangulo":
        v = f.get("vertices") or cv2.minEnclosingTriangle(pts.reshape(-1, 1, 2))[1]
        return np.asarray(v, float).reshape(-1, 2), True
    if tipo == "linea":
        return pts[[0, -1]].astype(float), False
    return None


def a_la_par(trazo, limpia, w, h, sep=40):
    """Coloca la figura limpia junto al trazo (a la derecha, o a la izquierda si no
    cabe), mismo tamaño. Si no cabe a ningún lado, escala el par para que entre en el
    panel. Devuelve (trazo, limpia) ya colocados."""
    x1, x2 = trazo[:, 0].min(), trazo[:, 0].max()
    lx1, lx2 = limpia[:, 0].min(), limpia[:, 0].max()
    for dx in (x2 + sep - lx1, x1 - sep - lx2):
        if lx1 + dx >= 10 and lx2 + dx <= w - 10:
            return trazo, limpia + [dx, 0]
    limpia = limpia + [x2 + sep - lx1, 0]
    todo = np.vstack([trazo, limpia])
    mn, tam = todo.min(axis=0), np.ptp(todo, axis=0) + 1e-6
    k = min(1.0, (w - 20) / tam[0], (h - 120) / tam[1])
    off = np.array([(w - k * tam[0]) / 2, 45 + (h - 120 - k * tam[1]) / 2])
    return (trazo - mn) * k + off, (limpia - mn) * k + off


def caja(*conjuntos):
    """(x1, y1, x2, y2) que encierra todos los conjuntos de puntos, o None."""
    validos = [np.asarray(c, float) for c in conjuntos if len(c)]
    if not validos:
        return None
    a = np.vstack(validos)
    return a[:, 0].min(), a[:, 1].min(), a[:, 0].max(), a[:, 1].max()


def cargar_fuente():
    """Fuente TrueType con acentos; la de Pillow por defecto no tiene á, ñ, ¿."""
    try:
        return ImageFont.truetype(FUENTE_MENSAJE, TAM_MENSAJE)
    except OSError:
        return ImageFont.load_default(size=TAM_MENSAJE)


FUENTE = cargar_fuente()


def dibujar_mensaje(lienzo, mensaje, caja):
    """Escribe el mensaje centrado bajo la figura; si no cabe debajo, va encima."""
    h, w = lienzo.shape[:2]
    fuente = FUENTE
    lineas = envolver(mensaje, fuente, w - 20)
    alto_linea = TAM_MENSAJE + 6
    alto = alto_linea * len(lineas)
    x1, y1, x2, y2 = caja or (0, 0, w, h / 2)
    y = y2 + 12
    if y + alto > h - 10:
        y = y1 - 12 - alto
    y = int(min(max(y, 45), h - 10 - alto))  # 45: debajo del texto de estado
    img = Image.fromarray(lienzo)
    draw = ImageDraw.Draw(img)
    for linea in lineas:
        lw = fuente.getlength(linea)
        x = int(min(max((x1 + x2) / 2 - lw / 2, 10), w - 10 - lw))
        draw.text((x, y), linea, font=fuente, fill=(255, 255, 255))
        y += alto_linea
    lienzo[:] = np.asarray(img)


def dibujar_panel(panel, w, h):
    lienzo = np.zeros((h, w, 3), np.uint8)
    trazo, f = np.asarray(panel["crudo"], float).reshape(-1, 2), panel["figura"]
    limpia = figura_limpia(f, trazo)
    if limpia is not None:  # el trazo del usuario y la figura perfecta, uno al lado del otro
        trazo, puntos = a_la_par(trazo, limpia[0], w, h)
        limpia = (puntos, limpia[1])
        cv2.polylines(lienzo, [puntos.round().astype(np.int32)], limpia[1], (255, 128, 0), 2,
                      cv2.LINE_AA)
    if len(trazo) > 1:
        cv2.polylines(lienzo, [trazo.round().astype(np.int32)], False, (0, 255, 0), 2, cv2.LINE_AA)
    if f:
        mensaje = f.get("mensaje")
        if isinstance(mensaje, str) and mensaje.strip():
            par = caja(trazo, limpia[0] if limpia is not None else [])
            dibujar_mensaje(lienzo, mensaje.strip(), par)
    cv2.putText(lienzo, panel["texto"], (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return lienzo


def nuevo_panel():
    return {"crudo": [], "figura": None, "texto": "ready"}


class Trazador:
    """Convierte la punta del índice cuadro a cuadro en trazos.

    paso(p, t) recibe (x, y) o None y devuelve el trazo terminado cuando se cierra,
    o None. Un trazo se abre tras INICIO_FRAMES detecciones seguidas y se cierra
    tras SOLTAR_FRAMES sin gesto; la punta se suaviza con One Euro."""

    def __init__(self):
        self.filtro = OneEuroFilter(**SUAVIZADO)
        self.reiniciar()

    def reiniciar(self):
        self.filtro.reset()
        self.trazo, self.dibujando, self.sin_gesto, self.racha = [], False, 0, 0

    def paso(self, p, t):
        if p is None:
            self.racha = 0
            if not self.dibujando:
                self.trazo = []
                self.filtro.reset()
                return None
            self.sin_gesto += 1
            if self.sin_gesto < SOLTAR_FRAMES:  # tolera parpadeos de MediaPipe
                return None
            listo = self.trazo
            self.reiniciar()
            return listo if len(listo) >= MIN_PUNTOS + 2 * RECORTE_EXTREMOS else None
        self.sin_gesto = 0
        self.racha += 1
        x, y = self.filtro(np.array(p, float), t)
        self.trazo.append([float(x), float(y)])
        if self.racha >= INICIO_FRAMES:
            self.dibujando = True
        return None


def main():
    args = argparse.ArgumentParser(description="Detector with a live web page at http://localhost:8000/")
    args.add_argument("--ventana", action="store_true",
                      help="also open the OpenCV window (keys c and q)")
    ventana = args.parse_args().ventana
    modelo = cargar("yolov8n.pt")  # alertas por objeto
    hands = mp.solutions.hands.Hands(max_num_hands=1, min_detection_confidence=0.6,
                                     min_tracking_confidence=0.5)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Camera not available (check Terminal's camera permission)")

    print(f"Live page: {web.iniciar(WEB_HOST, WEB_PUERTO)}")
    print("Camera started. Raise only your index finger to draw; Clear and Stop are on the page.")
    panel, trazador, ultimo_aviso, fallos = nuevo_panel(), Trazador(), 0, 0
    estado_web = None
    while True:
        ret, frame = cap.read()
        if not ret:
            fallos += 1
            if fallos > 30:
                print("Could not read from the camera.")
                break
            continue
        fallos = 0
        frame = cv2.flip(frame, 1)  # espejo: el trazo sigue a la mano
        h, w = frame.shape[:2]
        ahora = time.time()

        # Alertas por objeto (persona/gato/perro)
        dets = detectar(modelo, frame)
        for x1, y1, x2, y2, etiqueta, conf in dets:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{CLASES_EN[etiqueta]} {conf:.0%} [ANE]", (x1, max(y1 - 10, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        if dets and ahora - ultimo_aviso > COOLDOWN_SEGUNDOS:
            ultimo_aviso = ahora
            mejor = max(dets, key=lambda d: d[5])
            threading.Thread(target=enviar_alerta, args=(mejor[4], mejor[5]), daemon=True).start()

        # Trazo con la punta del índice (no se abre otro mientras se espera la respuesta)
        p = dedo_indice(hands, frame)
        if p is not None:
            cv2.circle(frame, (int(p[0]), int(p[1])), 8, (0, 0, 255), -1)
        if panel["texto"] != "sending":
            antes = trazador.dibujando
            listo = trazador.paso(p, ahora)
            if trazador.dibujando and not antes:
                panel = nuevo_panel()
                panel["texto"] = "drawing"
            if trazador.dibujando:
                panel["crudo"] = [[int(x), int(y)] for x, y in trazador.trazo]
            if listo:
                puntos = preparar_trazo(listo)
                panel["crudo"], panel["texto"] = puntos, "sending"
                threading.Thread(target=pedir_figura, args=(puntos, w, h, panel), daemon=True).start()

        vista = np.hstack([frame, dibujar_panel(panel, w, h)])
        web.publicar_frame(vista)
        if panel["texto"] != estado_web:
            estado_web = panel["texto"]
            web.publicar_estado(estado_web)
        acciones = web.tomar_comandos()
        if ventana:
            cv2.imshow("ANE Vision", vista)
            tecla = cv2.waitKey(1) & 0xFF
            acciones += {ord("q"): ["detener"], ord("c"): ["limpiar"]}.get(tecla, [])
        if "detener" in acciones:
            break
        if "limpiar" in acciones:
            trazador.reiniciar()
            panel = nuevo_panel()

    web.publicar_estado("stopped")
    cap.release()
    if ventana:
        cv2.destroyAllWindows()
    time.sleep(0.5)  # deja que la página reciba "stopped"
    print("Detector stopped.")


if __name__ == "__main__":
    main()
