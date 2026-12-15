"""Página web en vivo del detector (solo biblioteca estándar + OpenCV).

GET /        página (detector_web.html)
GET /video   cámara + panel de dibujo en MJPEG
GET /events  Server-Sent Events. Al conectar: "evento" con cada tarjeta guardada y
             "estado". Después, en vivo: "estado" (qué hace el detector), "evento"
             (tarjeta nueva o terminada, completa), "prompt" y "token" (la respuesta
             de Gemma llegando trozo a trozo, por id de tarjeta).
POST /control  {"accion": "limpiar" | "detener"}; el bucle del detector las recoge con
             tomar_comandos(). Exige Content-Type application/json para que otra web
             abierta en el navegador no pueda mandarlas (no hay CORS).
"""

import json
import queue
import threading
from collections import OrderedDict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2

MAX_EVENTOS = 20  # tarjetas guardadas por tipo (figure, alert)
MAX_MENSAJES = 5000  # mensajes en vivo que puede ir a la zaga un navegador lento
CALIDAD_JPEG = 70
ESCALA_VIDEO = 0.5  # la vista es cámara + panel lado a lado (2560 px); se reduce
PING_S = 15
HTML = Path(__file__).with_name("detector_web.html")
ACCIONES = {"limpiar", "detener"}

_video = threading.Condition()
_jpeg, _n_jpeg, _clientes_video = None, 0, 0

# Todo lo de abajo se toca solo con _cond tomado. Los mensajes guardan el JSON ya
# serializado, así un hilo que sigue cambiando su tarjeta no choca con los lectores.
_cond = threading.Condition()
_tarjetas = OrderedDict()  # id -> dict de la tarjeta (último estado)
_mensajes = deque(maxlen=MAX_MENSAJES)  # (seq, tipo, json)
_seq, _ultimo_id, _estado = 0, 0, {"texto": "ready"}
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


def _emitir(tipo, datos):
    global _seq
    _seq += 1
    _mensajes.append((_seq, tipo, json.dumps(datos, ensure_ascii=False)))
    _cond.notify_all()


def nuevo_id():
    global _ultimo_id
    with _cond:
        _ultimo_id += 1
        return _ultimo_id


def publicar_estado(texto):
    global _estado
    with _cond:
        _estado = {"texto": texto}
        _emitir("estado", _estado)


def publicar_evento(evento):
    """Crea o reemplaza la tarjeta evento["id"] (se guarda una copia)."""
    with _cond:
        _tarjetas[evento["id"]] = dict(evento)
        mismas = [
            k for k, v in _tarjetas.items() if v.get("tipo") == evento.get("tipo")
        ]
        for k in mismas[:-MAX_EVENTOS]:
            del _tarjetas[k]
        _emitir("evento", evento)


def publicar_prompt(id_, prompt):
    with _cond:
        if id_ in _tarjetas:
            _tarjetas[id_]["prompt"] = prompt
        _emitir("prompt", {"id": id_, "prompt": prompt})


def publicar_token(id_, texto):
    with _cond:
        if id_ in _tarjetas:
            tarjeta = _tarjetas[id_]
            tarjeta["texto"] = tarjeta.get("texto", "") + texto
            tarjeta["estado"] = "streaming"
        _emitir("token", {"id": id_, "texto": texto})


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

    def _enviar(self, tipo, datos_json):
        self.wfile.write(f"event: {tipo}\ndata: {datos_json}\n\n".encode())

    def _foto(self):
        """Todas las tarjetas guardadas + el estado; devuelve el seq hasta el que cubre."""
        with _cond:
            tarjetas = [json.dumps(t, ensure_ascii=False) for t in _tarjetas.values()]
            estado, visto = json.dumps(_estado, ensure_ascii=False), _seq
        for t in tarjetas:
            self._enviar("evento", t)
        self._enviar("estado", estado)
        return visto

    def _sse(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        visto = self._foto()
        self.wfile.flush()
        while True:
            with _cond:
                _cond.wait_for(lambda v=visto: _seq != v, PING_S)
                atrasado = bool(_mensajes) and _mensajes[0][0] > visto + 1
                nuevos = [] if atrasado else [m for m in _mensajes if m[0] > visto]
                visto = _seq
            if atrasado:  # se perdieron mensajes: se manda todo de nuevo
                visto = self._foto()
            for _, tipo, datos in nuevos:
                self._enviar(tipo, datos)
            if not nuevos and not atrasado:
                self.wfile.write(b": ping\n\n")
            self.wfile.flush()


def iniciar(host, puerto):
    """Arranca el servidor en un hilo de fondo y devuelve la URL local."""
    servidor = ThreadingHTTPServer((host, puerto), _Handler)
    servidor.daemon_threads = True
    threading.Thread(target=servidor.serve_forever, daemon=True).start()
    return f"http://localhost:{servidor.server_address[1]}/"
