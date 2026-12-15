"""Gesture state machine (docs/specs/US-04.md). Time comes only from update(t, ...)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

# Same order as gestures.GESTURES (tie-break); fsm.py does not import gestures.py.
_NAMES = ("wave", "hand_raised", "arms_crossed")
_EPS = 1e-9


class State(StrEnum):
    IDLE = "IDLE"
    CANDIDATE = "CANDIDATE"
    HOLDING = "HOLDING"
    CONFIRMED = "CONFIRMED"
    COOLDOWN = "COOLDOWN"


@dataclass(frozen=True)
class FsmParams:
    enter: float = 0.80
    leave: float = 0.60
    grace_s: float = 0.15
    hold_wave_s: float = 1.5
    hold_hand_raised_s: float = 0.7
    hold_arms_crossed_s: float = 1.0
    min_hold_ratio: float = 0.8
    cooldown_s: float = 2.0


@dataclass(frozen=True)
class Confirmation:
    name: str
    side: str | None
    confidence: float
    hold_ms: int
    t: float
    t_rule_met: float


class GestureFsm:
    def __init__(self, params: FsmParams = FsmParams()) -> None:
        self._p = params
        self._state = State.IDLE
        self._gesture: str | None = None
        self._score = 0.0
        self._last_t: float | None = None
        self._t_rule_met = 0.0
        self._frames = 0
        self._good = 0
        self._sum = 0.0
        self._side: str | None = None
        self._below_since: float | None = None
        self._t_confirm = 0.0

    @property
    def state(self) -> State:
        return self._state

    @property
    def gesture(self) -> str | None:
        return self._gesture

    @property
    def score(self) -> float:
        return self._score

    def _start_candidate(self, t: float, name: str, s: float, side: str | None) -> None:
        self._state = State.CANDIDATE
        self._gesture = name
        self._t_rule_met = t
        self._frames = 1
        self._good = 1
        self._sum = s
        self._side = side
        self._below_since = None

    def _go_idle(self) -> None:
        self._state = State.IDLE
        self._gesture = None
        self._below_since = None
        self._score = 0.0

    def _below_grace(self, t: float, s: float) -> bool:
        """Track the below-leave timer; True once it has run more than grace_s."""
        if s >= self._p.leave - _EPS:
            self._below_since = None
        elif self._below_since is None:
            self._below_since = t
        return (
            self._below_since is not None
            and t - self._below_since > self._p.grace_s + _EPS
        )

    def update(
        self,
        t: float,
        scores: Mapping[str, tuple[float, str | None]],
        pending: bool = False,
    ) -> Confirmation | None:
        for name in scores:
            if name not in _NAMES:
                raise ValueError(f"unknown gesture name: {name!r}")
        if self._last_t is not None and t <= self._last_t:
            raise ValueError(f"t must increase: {t} <= {self._last_t}")
        self._last_t = t

        p = self._p
        cur: dict[str, tuple[float, str | None]] = {
            n: scores.get(n, (0.0, None)) for n in _NAMES
        }
        if not pending:
            cur["arms_crossed"] = (0.0, None)

        if self._state is State.CONFIRMED:
            self._state = State.COOLDOWN

        if self._state is State.COOLDOWN:
            s = cur[self._gesture][0]
            self._score = s
            if self._below_grace(t, s) and t - self._t_confirm >= p.cooldown_s - _EPS:
                self._go_idle()
            return None

        if self._state is State.IDLE:
            best = max(_NAMES, key=lambda n: (cur[n][0], -_NAMES.index(n)))
            s, side = cur[best]
            if s >= p.enter - _EPS:
                self._start_candidate(t, best, s, side)
                self._score = s
            else:
                self._score = 0.0
            return None

        # CANDIDATE or HOLDING
        s, side = cur[self._gesture]
        self._score = s
        if self._below_grace(t, s):
            self._go_idle()
            return None

        if s < p.enter - _EPS:
            others = [
                n for n in _NAMES if n != self._gesture and cur[n][0] >= p.enter - _EPS
            ]
            if others:
                best = max(others, key=lambda n: (cur[n][0], -_NAMES.index(n)))
                self._start_candidate(t, best, cur[best][0], cur[best][1])
                self._score = cur[best][0]
                return None

        self._frames += 1
        self._sum += s
        if s >= p.enter - _EPS:
            self._good += 1
            self._side = side
            if self._state is State.CANDIDATE:
                self._state = State.HOLDING

        if (
            self._state is State.HOLDING
            and t - self._t_rule_met >= getattr(p, f"hold_{self._gesture}_s") - _EPS
        ):
            if self._good / self._frames >= p.min_hold_ratio - _EPS:
                self._state = State.CONFIRMED
                self._t_confirm = t
                return Confirmation(
                    name=self._gesture,
                    side=self._side,
                    confidence=self._sum / self._frames,
                    hold_ms=round((t - self._t_rule_met) * 1000),
                    t=t,
                    t_rule_met=self._t_rule_met,
                )
            self._go_idle()
        return None
