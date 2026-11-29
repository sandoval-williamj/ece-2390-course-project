"""Synthetic smoke tests only; NOT a real GTSDB result."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from roadsign.detection import Detection
from roadsign.evaluate import intersection_over_union
from roadsign.hog_lda import (
    HOGModel,
    HOGSettings,
    create_hog,
    detect_hog_lda,
    feature_vector,
    fit_lda,
    _nms,
    _sliding_features,
)


def test_cli_can_run_directly_and_as_module() -> None:
    root = Path(__file__).resolve().parents[1]
    for command in (["scripts/run_hog_lda.py"], ["-m", "scripts.run_hog_lda"]):
        result = subprocess.run(
            [sys.executable, *command, "--help"],
            cwd=root, capture_output=True, text=True,
        )
        assert result.returncode == 0, result.stderr
        assert "--hard-negative-rounds" in result.stdout
        assert "--split" in result.stdout
        assert "--image-upsample" in result.stdout
        assert "--pyramid-scale" in result.stdout
        assert "--pyramid-levels" in result.stdout
        assert "--mode" not in result.stdout
        assert "--mining-mode" not in result.stdout


def test_hog_size_and_lda_scoring(tmp_path: Path) -> None:
    hog = create_hog()
    assert hog.getDescriptorSize() == 900
    image = np.zeros((60, 60, 3), np.uint8)
    cv2.circle(image, (30, 30), 14, (0, 0, 255), 5)
    positive = feature_vector(image, (15, 15, 45, 45), hog)
    assert positive.shape == (900,)
    rng = np.random.default_rng(0)
    positives = np.stack([positive + rng.normal(0, 0.004, 900) for _ in range(5)]).astype(np.float32)
    negatives = rng.normal(0, 0.005, (5, 900)).astype(np.float32)
    model = fit_lda(positives, negatives)
    assert model.scores(positives).mean() > model.scores(negatives).mean()
    model.save(tmp_path / "model.npz")
    restored = HOGModel.load(tmp_path / "model.npz")
    np.testing.assert_allclose(restored.scores(positives), model.scores(positives))


def test_full_sliding_window_proposals_have_valid_coordinates() -> None:
    # Isolate dense HOG scanning and NMS from model-training ambiguity.
    image = np.zeros((80, 90, 3), dtype=np.uint8)
    model = HOGModel(np.zeros(900, dtype=np.float64), bias=1.0)
    settings = HOGSettings(pyramid_levels=2, window_stride=10)
    detections = detect_hog_lda(image, "demo.ppm", model, settings)
    assert len(detections) >= 1
    assert len(detections) <= settings.max_detections
    assert all(0 <= d.bbox[0] < d.bbox[2] <= 90 for d in detections)
    assert all(0 <= d.bbox[1] < d.bbox[3] <= 80 for d in detections)


def test_dense_features_match_their_window_locations() -> None:
    image = np.random.default_rng(2390).integers(0, 256, (60, 80, 3), dtype=np.uint8)
    settings = HOGSettings(pyramid_levels=1, window_stride=5)
    hog = create_hog(settings)
    for features, boxes in _sliding_features(image, hog, settings):
        for feature, box in zip(features, boxes):
            expected = hog.compute(image, locations=[box[:2]]).reshape(-1)
            np.testing.assert_allclose(feature, expected, atol=1e-6)


def test_score_filter_accepts_negative_lda_scores_when_requested() -> None:
    image = np.zeros((40, 40, 3), dtype=np.uint8)
    model = HOGModel(np.zeros(900), bias=-1.0)
    assert detect_hog_lda(image, "demo.ppm", model) == []
    detections = detect_hog_lda(
        image, "demo.ppm", model, HOGSettings(score_threshold=-2.0),
    )
    assert detections
    assert all(d.confidence == -1.0 for d in detections)


def test_nms_keeps_highest_score_and_separate_signs() -> None:
    best = Detection("demo.ppm", (10, 10, 40, 40), 2.0)
    duplicate = Detection("demo.ppm", (12, 12, 42, 42), 1.0)
    separate = Detection("demo.ppm", (60, 10, 90, 40), -0.5)
    selected = _nms([duplicate, separate, best], HOGSettings())
    assert selected == [best, separate]
    assert intersection_over_union(selected[0].bbox, selected[1].bbox) == 0.0


def test_upsampling_covers_a_sign_too_small_for_original_windows() -> None:
    image = np.zeros((45, 55, 3), dtype=np.uint8)
    target = (15, 15, 30, 30)
    hog = create_hog()

    def best_overlap(settings):
        return max(
            intersection_over_union(box, target)
            for _, boxes in _sliding_features(image, hog, settings)
            for box in boxes
        )

    original = HOGSettings()
    dense = HOGSettings(
        window_stride=5, image_upsample=2, pyramid_scale=1.2, pyramid_levels=15,
    )
    assert best_overlap(original) < 0.5
    assert best_overlap(dense) == 1.0
    # The finer pyramid still reaches at least the original maximum size.
    assert dense.window * dense.pyramid_scale**14 / dense.image_upsample >= original.window * original.pyramid_scale**5


def test_upsampled_features_map_to_original_image_coordinates() -> None:
    image = np.random.default_rng(10).integers(0, 256, (43, 57, 3), dtype=np.uint8)
    settings = HOGSettings(image_upsample=2, pyramid_levels=1, window_stride=5)
    hog = create_hog(settings)
    enlarged = cv2.resize(image, (114, 86), interpolation=cv2.INTER_LINEAR)
    features, boxes = next(_sliding_features(image, hog, settings))
    columns = 1 + (114 - 30) // 5
    for i in [0, columns + 2, len(boxes) - 1]:
        x, y = (i % columns) * 5, (i // columns) * 5
        expected = hog.compute(enlarged, locations=[(x, y)]).reshape(-1)
        np.testing.assert_allclose(features[i], expected, atol=1e-6)
        assert boxes[i] == tuple(round(v / 2) for v in (x, y, x + 30, y + 30))
    assert all(0 <= x1 < x2 <= 57 and 0 <= y1 < y2 <= 43 for x1, y1, x2, y2 in boxes)


@pytest.mark.parametrize("kwargs", [
    {"image_upsample": 0}, {"image_upsample": float("nan")},
    {"pyramid_scale": 1}, {"pyramid_scale": float("inf")},
    {"pyramid_levels": 0}, {"window_stride": 0},
])
def test_rejects_invalid_window_coverage(kwargs) -> None:
    with pytest.raises(ValueError):
        HOGSettings(**kwargs)
