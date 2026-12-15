import numpy as np
import pytest

from edge.edge_sensor.perception import pose_yolo
from edge.edge_sensor.perception.pose_yolo import NUM_KPTS, letterbox, postprocess


def _to_model(points: np.ndarray, meta: tuple[float, int, int]) -> np.ndarray:
    """Maps original-frame (x, y) points into the 640x640 letterboxed space."""
    scale, pad_x, pad_y = meta
    return points * scale + np.array([pad_x, pad_y], dtype=np.float64)


@pytest.mark.parametrize("shape", [(720, 1280), (480, 640)])
def test_letterbox_postprocess_round_trip_returns_original_pixels(
    shape: tuple[int, int],
) -> None:
    h, w = shape
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    _, meta = letterbox(frame, 640)

    # One synthetic person, defined in original-frame pixels.
    box_cx, box_cy = w / 2, h / 2
    box_w, box_h = w / 4, h / 2
    kpts_orig = np.stack(
        [
            w * 0.2 + np.arange(NUM_KPTS) * w * 0.03,
            h * 0.1 + np.arange(NUM_KPTS) * h * 0.04,
        ],
        axis=1,
    )
    kpts_model = _to_model(kpts_orig, meta)
    center_model = _to_model(np.array([[box_cx, box_cy]]), meta)[0]

    conf = np.full(NUM_KPTS, 0.9)
    conf[0] = 0.2  # below kpt_thres 0.5: must come back as NaN

    row = np.zeros((56, 1), dtype=np.float32)
    row[0, 0] = center_model[0]
    row[1, 0] = center_model[1]
    row[2, 0] = box_w * meta[0]
    row[3, 0] = box_h * meta[0]
    row[4, 0] = 0.9
    kpt_block = np.column_stack([kpts_model, conf]).astype(np.float32)
    row[5:, 0] = kpt_block.reshape(-1)
    output = row[np.newaxis]  # (1, 56, 1)

    persons = postprocess(output, meta, (h, w, 3))

    assert len(persons) == 1
    keypoints = persons[0]["keypoints"]
    assert keypoints.shape == (NUM_KPTS, 3)

    assert np.isnan(keypoints[0, 0]) and np.isnan(keypoints[0, 1])
    visible = slice(1, NUM_KPTS)
    np.testing.assert_allclose(keypoints[visible, :2], kpts_orig[visible], atol=1.0)

    x1, y1, x2, y2 = persons[0]["box"]
    np.testing.assert_allclose(
        [x1, y1, x2, y2],
        [
            box_cx - box_w / 2,
            box_cy - box_h / 2,
            box_cx + box_w / 2,
            box_cy + box_h / 2,
        ],
        atol=1.0,
    )


def test_postprocess_rejects_unexpected_output_shape() -> None:
    bad = np.zeros((1, 10, 5), dtype=np.float32)
    with pytest.raises(ValueError):
        postprocess(bad, (1.0, 0, 0), (480, 640, 3))


def test_public_functions_exist() -> None:
    assert callable(pose_yolo.preprocess)
    assert callable(pose_yolo.draw)
    assert callable(pose_yolo.make_session)
