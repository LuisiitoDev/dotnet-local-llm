import numpy as np

from edge.edge_sensor.perception.one_euro import OneEuroFilter, SkeletonSmoother


def test_one_euro_reduces_jitter_on_noisy_static_signal() -> None:
    rng = np.random.default_rng(0)
    t = np.arange(0, 10, 1 / 30)
    clean = 100.0
    noisy = clean + rng.normal(0.0, 2.0, size=t.shape)

    f = OneEuroFilter(min_cutoff=1.0, beta=0.0)
    out = np.array([f(np.array([v]), ti)[0] for v, ti in zip(noisy, t)])

    assert np.std(out) < np.std(noisy)


def test_skeleton_smoother_resets_after_gap_longer_than_half_second() -> None:
    smoother = SkeletonSmoother()
    still = np.zeros((17, 3))
    still[:, 2] = 1.0
    smoother(still, 0.0)
    smoother(still, 1.0)

    moved = np.full((17, 3), 100.0)
    moved[:, 2] = 1.0
    out = smoother(moved, 1.6)  # gap of 0.6 s > reset_after (0.5 s)

    assert np.allclose(out[:, :2], 100.0)


def test_skeleton_smoother_keeps_state_for_short_gap() -> None:
    smoother = SkeletonSmoother()
    still = np.zeros((17, 3))
    still[:, 2] = 1.0
    smoother(still, 0.0)

    moved = np.full((17, 3), 100.0)
    moved[:, 2] = 1.0
    out = smoother(moved, 0.3)  # gap below 0.5 s: filter is not reset

    assert not np.allclose(out[:, :2], 100.0)
