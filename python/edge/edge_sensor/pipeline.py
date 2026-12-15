"""One camera frame in, one Tick out: detector, One Euro, rules and state machine (docs/specs/US-05.md)."""

from dataclasses import dataclass

import numpy as np

from edge.edge_sensor.fsm import Confirmation, FsmParams, GestureFsm, State
from edge.edge_sensor.gestures import Frame, GestureParams, GestureScore, score_all
from edge.edge_sensor.perception.backends import PoseBackend
from edge.edge_sensor.perception.one_euro import SkeletonSmoother
from edge.edge_sensor.perception.pose_yolo import postprocess

NUM_KPTS = 17


@dataclass(frozen=True)
class PerceptionParams:
    person_conf: float = 0.4
    one_euro_min_cutoff: float = 1.0
    one_euro_beta: float = 0.005
    one_euro_d_cutoff: float = 1.0
    one_euro_reset_after_s: float = 0.5


@dataclass(frozen=True)
class Tick:
    t: float
    kpts: np.ndarray | None
    box: tuple[float, float, float, float] | None
    frame_wh: tuple[int, int]
    scores: dict[str, GestureScore]
    state: State
    gesture: str | None
    score: float
    confirmation: Confirmation | None


def _hidden_frame() -> np.ndarray:
    kpts = np.zeros((NUM_KPTS, 3), dtype=np.float32)
    kpts[:, :2] = np.nan
    return kpts


class Pipeline:
    def __init__(
        self,
        backend: PoseBackend,
        gestures: GestureParams = GestureParams(),  # noqa: B008 (frozen)
        fsm: FsmParams = FsmParams(),  # noqa: B008 (frozen)
        perception: PerceptionParams = PerceptionParams(),
    ) -> None:
        self._backend = backend
        self._gestures = gestures
        self._perception = perception
        self._fsm = GestureFsm(fsm)
        self._smoother = SkeletonSmoother(
            n_kpts=NUM_KPTS,
            min_cutoff=perception.one_euro_min_cutoff,
            beta=perception.one_euro_beta,
            d_cutoff=perception.one_euro_d_cutoff,
            reset_after=perception.one_euro_reset_after_s,
        )
        self._window: list[Frame] = []

    @property
    def fsm(self) -> GestureFsm:
        return self._fsm

    def step(self, t: float, frame_bgr: np.ndarray, pending: bool = False) -> Tick:
        output, meta = self._backend.infer(frame_bgr)
        persons = postprocess(
            output,
            meta,
            frame_bgr.shape,
            conf_thres=self._perception.person_conf,
            kpt_thres=self._gestures.min_conf,
        )
        kpts: np.ndarray | None = None
        box: tuple[float, float, float, float] | None = None
        if persons:
            kpts = self._smoother(persons[0]["keypoints"], t)
            x1, y1, x2, y2 = persons[0]["box"]
            box = (x1, y1, x2, y2)
        rule_kpts = kpts if kpts is not None else _hidden_frame()

        self._window.append((t, rule_kpts))
        cutoff = t - self._gestures.wave_window_s
        self._window = [(wt, wk) for wt, wk in self._window if wt >= cutoff]
        scores = score_all(self._window, self._gestures)

        confirmation = self._fsm.update(t, scores, pending)
        height, width = frame_bgr.shape[:2]
        return Tick(
            t=t,
            kpts=kpts,
            box=box,
            frame_wh=(width, height),
            scores=scores,
            state=self._fsm.state,
            gesture=self._fsm.gesture,
            score=self._fsm.score,
            confirmation=confirmation,
        )
