"""
Pre/posprocesamiento para modelos de pose YOLOv8/YOLO11 exportados SIN NMS
(salida cruda de forma (1, 56, N), N = 8400 para 640x640).

Fila de la salida por candidato:
    [cx, cy, w, h, score, kx0, ky0, kv0, ..., kx16, ky16, kv16]
- cx, cy, w, h y los keypoints vienen en pixeles de la entrada (640x640 con letterbox).
- score y kv ya vienen con sigmoide aplicada (asi exporta Ultralytics).

Funciona igual con la salida de ONNX Runtime (CoreML EP, CUDA EP, CPU EP) o de un
.mlpackage exportado con nms=False: solo depende de NumPy y OpenCV.
No sirve para YOLO26 (cabeza sin NMS, otro formato de salida) ni para RTMPose.
"""

from __future__ import annotations

import cv2
import numpy as np

KEYPOINT_NAMES = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]
NUM_KPTS = 17

# Pares de articulaciones para dibujar el esqueleto (indices COCO)
SKELETON = [
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 6),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
]


def letterbox(frame: np.ndarray, size: int = 640, pad_value: int = 114):
    """Redimensiona sin deformar y rellena hasta size x size.

    Devuelve la imagen y (escala, pad_x, pad_y) para deshacer el cambio luego.
    """
    h, w = frame.shape[:2]
    scale = min(size / w, size / h)
    new_w, new_h = round(w * scale), round(h * scale)
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_x = (size - new_w) // 2
    pad_y = (size - new_h) // 2
    out = np.full((size, size, 3), pad_value, dtype=np.uint8)
    out[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    return out, (scale, pad_x, pad_y)


def preprocess(frame_bgr: np.ndarray, size: int = 640):
    """BGR uint8 -> tensor float32 NCHW RGB en [0, 1], mas los datos del letterbox."""
    img, meta = letterbox(frame_bgr, size)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    tensor = img.astype(np.float32).transpose(2, 0, 1)[np.newaxis] / 255.0
    return np.ascontiguousarray(tensor), meta


def postprocess(
    output: np.ndarray,
    meta: tuple[float, int, int],
    frame_shape: tuple[int, ...],
    conf_thres: float = 0.4,
    iou_thres: float = 0.5,
    kpt_thres: float = 0.5,
    max_det: int = 10,
) -> list[dict]:
    """Decodifica la salida cruda: filtro por confianza, NMS y 17 keypoints.

    output: arreglo (1, 56, N) o (56, N).
    meta: (escala, pad_x, pad_y) devuelto por preprocess/letterbox.
    frame_shape: shape del cuadro original, para recortar al borde.
    Devuelve una lista de personas, ordenada por score:
        {"score": float,
         "box": [x1, y1, x2, y2]          # pixeles del cuadro original
         "keypoints": ndarray (17, 3)}     # x, y, conf; conf < kpt_thres -> x, y = nan
    """
    preds = np.squeeze(output, axis=0) if output.ndim == 3 else output
    if preds.shape[0] != 5 + NUM_KPTS * 3:
        raise ValueError(f"Salida inesperada {output.shape}; se esperaba (1, 56, N)")
    preds = preds.T  # (N, 56)

    # 1) Filtro por confianza antes del NMS (barato y quita casi todo)
    preds = preds[preds[:, 4] >= conf_thres]
    if preds.size == 0:
        return []

    # 2) NMS sobre cajas en formato (x, y, w, h) de esquina superior izquierda
    cx, cy, bw, bh = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
    boxes_xywh = np.stack([cx - bw / 2, cy - bh / 2, bw, bh], axis=1)
    keep = cv2.dnn.NMSBoxes(
        boxes_xywh.tolist(), preds[:, 4].tolist(), conf_thres, iou_thres
    )
    if len(keep) == 0:
        return []
    keep = np.array(keep).reshape(-1)
    keep = keep[np.argsort(-preds[keep, 4])][:max_det]

    # 3) Deshacer el letterbox: quitar relleno y dividir por la escala
    scale, pad_x, pad_y = meta
    h, w = frame_shape[:2]
    persons = []
    for i in keep:
        p = preds[i]
        x1 = (p[0] - p[2] / 2 - pad_x) / scale
        y1 = (p[1] - p[3] / 2 - pad_y) / scale
        x2 = (p[0] + p[2] / 2 - pad_x) / scale
        y2 = (p[1] + p[3] / 2 - pad_y) / scale
        box = [
            float(np.clip(x1, 0, w)),
            float(np.clip(y1, 0, h)),
            float(np.clip(x2, 0, w)),
            float(np.clip(y2, 0, h)),
        ]

        kpts = p[5:].reshape(NUM_KPTS, 3).astype(np.float32).copy()
        kpts[:, 0] = (kpts[:, 0] - pad_x) / scale
        kpts[:, 1] = (kpts[:, 1] - pad_y) / scale
        low = kpts[:, 2] < kpt_thres
        kpts[low, 0:2] = np.nan  # articulacion no visible: sin coordenadas

        persons.append({"score": float(p[4]), "box": box, "keypoints": kpts})
    return persons


def draw(frame: np.ndarray, persons: list[dict]) -> np.ndarray:
    """Dibuja cajas, puntos y huesos sobre el cuadro (in place)."""
    for person in persons:
        x1, y1, x2, y2 = map(int, person["box"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
        k = person["keypoints"]
        for a, b in SKELETON:
            if not (np.isnan(k[a, 0]) or np.isnan(k[b, 0])):
                cv2.line(
                    frame,
                    (int(k[a, 0]), int(k[a, 1])),
                    (int(k[b, 0]), int(k[b, 1])),
                    (255, 160, 0),
                    2,
                )
        for x, y, _ in k:
            if not np.isnan(x):
                cv2.circle(frame, (int(x), int(y)), 3, (0, 0, 255), -1)
    return frame


def make_session(model_path: str, profile_compute_plan: bool = False):
    """Sesion de ONNX Runtime con la mejor opcion disponible en este equipo.

    En macOS usa CoreML con formato MLProgram. ProfileComputePlan=1 registra
    en que chip corre cada operacion: usalo en la fase 0 para comprobar el ANE.
    """
    import onnxruntime as ort

    available = ort.get_available_providers()
    providers = []
    if "CoreMLExecutionProvider" in available:
        providers.append(
            (
                "CoreMLExecutionProvider",
                {
                    "ModelFormat": "MLProgram",
                    "MLComputeUnits": "ALL",  # prueba tambien "CPUAndNeuralEngine"
                    "RequireStaticInputShapes": "1",
                    "ProfileComputePlan": "1" if profile_compute_plan else "0",
                },
            )
        )
    if "CUDAExecutionProvider" in available:
        providers.append("CUDAExecutionProvider")
    providers.append("CPUExecutionProvider")

    opts = ort.SessionOptions()
    if profile_compute_plan:
        opts.log_severity_level = 1  # muestra "Supported X/Y nodes" del CoreML EP
    return ort.InferenceSession(model_path, sess_options=opts, providers=providers)


if __name__ == "__main__":
    import sys
    import time

    session = make_session(sys.argv[1] if len(sys.argv) > 1 else "yolov8n-pose.onnx")
    print("Proveedores activos:", session.get_providers())
    input_name = session.get_inputs()[0].name
    cap = cv2.VideoCapture(0)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        tensor, meta = preprocess(frame)
        out = session.run(None, {input_name: tensor})[0]
        persons = postprocess(out, meta, frame.shape)
        ms = (time.perf_counter() - t0) * 1000
        draw(frame, persons)
        cv2.putText(
            frame,
            f"{ms:.1f} ms",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 255),
            2,
        )
        cv2.imshow("Pose", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
