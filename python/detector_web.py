"""Página web en vivo del detector (solo biblioteca estándar + OpenCV).

GET /        página (detector_web.html)
GET /video   cámara + panel de dibujo en MJPEG
GET /events  Server-Sent Events: "estado" (qué hace ahora) y "figura" (cada trazo
             enviado a la PC con su respuesta); al conectar se reenvían los últimos.
POST /control  {"accion": "limpiar" | "detener"}; el bucle del detector las recoge con
             tomar_comandos(). Exige Content-Type application/json para que otra web
             abierta en el navegador no pueda mandarlas (no hay CORS).
"""

import json
import queue
import threading
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2

MAX_EVENTOS = 20
CALIDAD_JPEG = 70
ESCALA_VIDEO = 0.5  # la vista es cámara + panel lado a lado (2560 px); se reduce
PING_S = 15
HTML = Path(__file__).with_name("detector_web.html")
ACCIONES = {"limpiar", "detener"}

_video = threading.Condition()
_jpeg, _n_jpeg, _clientes_video = None, 0, 0

_eventos_cond = threading.Condition()
_eventos = deque(maxlen=MAX_EVENTOS)  # (id, dict)
_n_evento, _estado, _n_estado = 0, {"texto": "ready"}, 0
_comandos = queue.SimpleQueue()


def tomar_comandos():
    """Acciones pedidas desde la página desde la última llamada."""
    acciones = []
    while not _comandos.empty():
        acciones.append(_comandos.get_nowait())
    return acciones


def publicar_frame(img):
    """Guarda el último cuadro para /video (solo codifica si alguien lo ve)."""
    global _jpeg, _n_jpeg
    if not _clientes_video:
        return
    img = cv2.resize(
        img, None, fx=ESCALA_VIDEO, fy=ESCALA_VIDEO, interpolation=cv2.INTER_AREA
    )
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, CALIDAD_JPEG])
    if ok:
        with _video:
            _jpeg, _n_jpeg = buf.tobytes(), _n_jpeg + 1
            _video.notify_all()


def publicar_estado(texto):
    global _estado, _n_estado
    with _eventos_cond:
        _estado, _n_estado = {"texto": texto}, _n_estado + 1
        _eventos_cond.notify_all()


def publicar_figura(evento):
    global _n_evento
    with _eventos_cond:
        _n_evento += 1
        _eventos.append((_n_evento, evento))
        _eventos_cond.notify_all()


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # sin una línea por petición en la terminal
        pass

    def do_GET(self):
        ruta = self.path.split("?")[0]
        try:
            if ruta == "/":
                self._pagina()
            elif ruta == "/video":
                self._mjpeg()
            elif ruta == "/events":
                self._sse()
            else:
                self.send_error(404)
        except (BrokenPipeError, ConnectionResetError):
            pass  # el navegador cerró la pestaña

    def do_POST(self):
        if self.path.split("?")[0] != "/control":
            return self.send_error(404)
        if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
            return self.send_error(415)
        try:
            largo = min(int(self.headers.get("Content-Length", 0)), 1024)
            accion = json.loads(self.rfile.read(largo) or b"{}").get("accion")
        except (ValueError, AttributeError):
            accion = None
        if accion not in ACCIONES:
            return self.send_error(400, "accion must be limpiar or detener")
        _comandos.put(accion)
        self.send_response(204)
        self.end_headers()

    def _pagina(self):
        cuerpo = HTML.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(cuerpo)))
        self.end_headers()
        self.wfile.write(cuerpo)

    def _mjpeg(self):
        global _clientes_video
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=cuadro")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with _video:
            _clientes_video += 1
        try:
            visto = -1
            while True:
                with _video:
                    _video.wait_for(lambda v=visto: _n_jpeg != v, timeout=PING_S)
                    jpeg, visto = _jpeg, _n_jpeg
                if jpeg is None:
                    continue
                self.wfile.write(b"--cuadro\r\nContent-Type: image/jpeg\r\n")
                self.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode())
                self.wfile.write(jpeg + b"\r\n")
        finally:
            with _video:
                _clientes_video -= 1

    def _enviar(self, tipo, datos, id_=None):
        linea = f"id: {id_}\n" if id_ is not None else ""
        linea += f"event: {tipo}\ndata: {json.dumps(datos, ensure_ascii=False)}\n\n"
        self.wfile.write(linea.encode())

    def _sse(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with _eventos_cond:
            pendientes, estado, visto_e = list(_eventos), _estado, _n_estado
        for id_, ev in pendientes:
            self._enviar("figura", ev, id_)
        self._enviar("estado", estado)
        self.wfile.flush()
        visto = pendientes[-1][0] if pendientes else 0
        while True:
            with _eventos_cond:
                _eventos_cond.wait_for(
                    lambda v=visto, ve=visto_e: _n_evento != v or _n_estado != ve,
                    PING_S,
                )
                nuevos = [(i, e) for i, e in _eventos if i > visto]
                estado = _estado if _n_estado != visto_e else None
                visto, visto_e = _n_evento, _n_estado
            for id_, ev in nuevos:
                self._enviar("figura", ev, id_)
            if estado:
                self._enviar("estado", estado)
            if not nuevos and not estado:
                self.wfile.write(b": ping\n\n")
            self.wfile.flush()


def iniciar(host, puerto):
    """Arranca el servidor en un hilo de fondo y devuelve la URL local."""
    servidor = ThreadingHTTPServer((host, puerto), _Handler)
    servidor.daemon_threads = True
    threading.Thread(target=servidor.serve_forever, daemon=True).start()
    return f"http://localhost:{servidor.server_address[1]}/"
