"""Synthetic smoke tests only; NOT a real GTSDB result."""
from __future__ import annotations

import subprocess
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

import roadsign.hog_lda as hog_lda
from roadsign.detection import Detection
from roadsign.dataset import Annotation, ImageRecord
from roadsign.evaluate import intersection_over_union
from roadsign.hog_lda import (
    HOGModel,
    HOGSettings,
    CLAHESettings,
    TrainingAugmentation,
    create_hog,
    detect_hog_lda,
    feature_vector,
    fit_lda,
    training_examples,
    normalize_contrast,
    _jitter_training_box,
    _nms,
    _sliding_features,
    _compute_hog,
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
        assert "--augment-copies" in result.stdout
        assert "--clahe" in result.stdout
        assert "--clahe-clip-limit" in result.stdout
        assert "--clahe-grid-size" in result.stdout
        assert "--gradient-sigma" in result.stdout
        assert "--hog-bins" in result.stdout
        assert "--hog-block-cells" in result.stdout
        assert "--hog-signed" in result.stdout
        assert "--hog-l2-hys-threshold" in result.stdout
        assert "--hog-block-sigma" in result.stdout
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
    {"gradient_sigma": -1}, {"gradient_sigma": float("nan")},
    {"gradient_sigma": float("inf")},
])
def test_rejects_invalid_window_coverage(kwargs) -> None:
    with pytest.raises(ValueError):
        HOGSettings(**kwargs)


def test_training_augmentation_preserves_original_samples_and_is_reproducible(tmp_path: Path) -> None:
    records = []
    for index in range(2):
        image = np.random.default_rng(index).integers(0, 256, (100, 100, 3), dtype=np.uint8)
        path = tmp_path / f"{index:05d}.ppm"
        assert cv2.imwrite(str(path), image)
        records.append(ImageRecord(path.name, path, "train", (
            Annotation(path.name, (20, 20, 50, 50), 1),
            Annotation(path.name, (65, 60, 85, 80), 11),
        )))
    original_files = {r.path: r.path.read_bytes() for r in records}
    settings = HOGSettings()
    original_p, original_n, original_info = training_examples(records, settings)
    p2, n2, info = training_examples(records, settings, augmentation=TrainingAugmentation(copies=2))
    repeated_p, repeated_n, _ = training_examples(records, settings, augmentation=TrainingAugmentation(copies=2))
    p4, n4, _ = training_examples(records, settings, augmentation=TrainingAugmentation(copies=4))

    p_count, n_count = len(original_p), len(original_n)
    np.testing.assert_array_equal(p2[:p_count], original_p)
    np.testing.assert_array_equal(n2[:n_count], original_n)
    np.testing.assert_array_equal(p2, repeated_p)
    np.testing.assert_array_equal(n2, repeated_n)
    np.testing.assert_array_equal(p2[p_count:].reshape(-1, 2, 900), p4[p_count:].reshape(-1, 4, 900)[:, :2])
    np.testing.assert_array_equal(n2[n_count:].reshape(-1, 2, 900), n4[n_count:].reshape(-1, 4, 900)[:, :2])
    assert p2.shape == (p_count * 3, 900)
    assert n2.shape == (n_count * 3, 900)
    assert not np.array_equal(p2[p_count:], np.repeat(original_p, 2, axis=0))
    assert info["augmentation"]["added_positives"] == 2 * p_count
    assert info["augmentation"]["added_negatives"] == 2 * n_count
    assert info["negative_pool_size"] == original_info["negative_pool_size"]
    assert all(path.read_bytes() == contents for path, contents in original_files.items())


def test_jitter_preserves_sign_labels_and_image_bounds() -> None:
    policy = TrainingAugmentation(copies=2)
    rng = np.random.default_rng(42)
    sign = (0, 0, 18, 18)
    for _ in range(100):
        positive = _jitter_training_box(rng, sign, (60, 60, 3), [sign], True, policy)
        assert positive is not None
        assert intersection_over_union(positive, sign) >= policy.positive_min_iou
        assert 0 <= positive[0] < positive[2] <= 60
        assert 0 <= positive[1] < positive[3] <= 60
        negative = _jitter_training_box(rng, (40, 40, 60, 60), (60, 60, 3), [sign], False, policy)
        assert negative is not None
        assert intersection_over_union(negative, sign) < policy.negative_max_iou
        assert 0 <= negative[0] < negative[2] <= 60
        assert 0 <= negative[1] < negative[3] <= 60
    # A negative crop coinciding with a sign cannot be safely augmented by mild jitter.
    assert _jitter_training_box(rng, sign, (60, 60, 3), [sign], False, policy) is None


def test_negative_augmentation_count_is_rejected() -> None:
    with pytest.raises(ValueError, match="nonnegative"):
        TrainingAugmentation(copies=-1)


def test_clahe_improves_low_contrast_range_without_modifying_input() -> None:
    gray = np.tile(np.linspace(90, 110, 128, dtype=np.uint8), (96, 1))
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    original = image.copy()
    assert normalize_contrast(image) is image
    result = normalize_contrast(image, CLAHESettings(enabled=True))
    assert result.shape == image.shape
    assert result.dtype == np.uint8
    assert np.ptp(cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)) > np.ptp(gray)
    np.testing.assert_array_equal(image, original)


def test_detection_normalizes_once_before_dense_scanning(monkeypatch) -> None:
    image = np.random.default_rng(23).integers(60, 100, (60, 80, 3), dtype=np.uint8)
    contrast = CLAHESettings(enabled=True)
    expected = normalize_contrast(image, contrast)
    calls = []
    original_normalize = hog_lda.normalize_contrast

    def capture_normalization(source, policy):
        calls.append(policy)
        return original_normalize(source, policy)

    def capture_scanning(source, hog, settings):
        np.testing.assert_array_equal(source, expected)
        yield np.zeros((1, 900), dtype=np.float32), [(0, 0, 30, 30)]

    monkeypatch.setattr(hog_lda, "normalize_contrast", capture_normalization)
    monkeypatch.setattr(hog_lda, "_sliding_features", capture_scanning)
    assert detect_hog_lda(image, "test.ppm", HOGModel(np.zeros(900), 1), contrast=contrast)
    assert calls == [contrast]


def test_training_and_augmented_crops_share_full_frame_clahe(tmp_path: Path, monkeypatch) -> None:
    image = np.random.default_rng(2390).integers(60, 100, (90, 110, 3), dtype=np.uint8)
    path = tmp_path / "00000.ppm"
    assert cv2.imwrite(str(path), image)
    record = ImageRecord(path.name, path, "train", (
        Annotation(path.name, (15, 15, 45, 45), 1),
        Annotation(path.name, (70, 55, 100, 80), 11),
    ))
    contrast = CLAHESettings(enabled=True, clip_limit=4)
    expected = normalize_contrast(image, contrast)
    original_resize = hog_lda._resized_patch
    seen = []

    def capture_crops(source, bbox, hog):
        np.testing.assert_array_equal(source, expected)
        seen.append(bbox)
        return original_resize(source, bbox, hog)

    monkeypatch.setattr(hog_lda, "_resized_patch", capture_crops)
    positives, negatives, info = training_examples(
        [record], HOGSettings(), augmentation=TrainingAugmentation(copies=1), contrast=contrast,
    )
    assert len(positives) == len(negatives) == 2
    assert len(seen) >= 4
    assert info["contrast_normalization"]["enabled"] is True
    np.testing.assert_array_equal(cv2.imread(str(path)), image)


def test_mining_uses_full_frame_clahe_without_applying_it_twice(tmp_path: Path, monkeypatch) -> None:
    image = np.random.default_rng(9).integers(60, 100, (80, 90, 3), dtype=np.uint8)
    path = tmp_path / "00000.ppm"
    assert cv2.imwrite(str(path), image)
    record = ImageRecord(path.name, path, "train", (Annotation(path.name, (0, 0, 20, 20), 1),))
    contrast = CLAHESettings(enabled=True)
    expected = normalize_contrast(image, contrast)
    calls = []
    original_normalize = hog_lda.normalize_contrast

    def capture_normalization(source, policy):
        calls.append(policy)
        return original_normalize(source, policy)

    def capture_detection(source, filename, model, settings, contrast=CLAHESettings()):
        assert not contrast.enabled
        np.testing.assert_array_equal(source, expected)
        return [Detection(filename, (50, 45, 80, 75), 2)]

    monkeypatch.setattr(hog_lda, "normalize_contrast", capture_normalization)
    monkeypatch.setattr(hog_lda, "detect_hog_lda", capture_detection)
    features = hog_lda.mine_hard_negatives([record], HOGModel(np.zeros(900), 1), HOGSettings(gradient_sigma=0.5), 1, contrast)
    np.testing.assert_array_equal(features[0], feature_vector(expected, (50, 45, 80, 75), create_hog(), gradient_sigma=0.5))
    assert calls == [contrast]


@pytest.mark.parametrize("kwargs", [
    {"clip_limit": 0}, {"clip_limit": float("nan")},
    {"clip_limit": float("inf")}, {"tile_grid_size": 0},
])
def test_rejects_invalid_clahe_parameters(kwargs) -> None:
    with pytest.raises(ValueError):
        CLAHESettings(**kwargs)


@pytest.mark.parametrize("image", [np.zeros((30, 30), np.uint8), np.zeros((30, 30, 3), np.float32)])
def test_clahe_rejects_non_uint8_bgr_images(image) -> None:
    with pytest.raises(ValueError, match="uint8 BGR"):
        normalize_contrast(image, CLAHESettings(enabled=True))


def test_zero_gradient_smoothing_is_identical_and_nonzero_changes_hog() -> None:
    image = np.random.default_rng(12).integers(0, 256, (60, 80, 3), dtype=np.uint8)
    original = image.copy()
    hog = create_hog()
    baseline = hog.compute(image, winStride=(5, 5))
    np.testing.assert_array_equal(_compute_hog(image, hog, 0, (5, 5)), baseline)
    smoothed = _compute_hog(image, hog, 0.5, (5, 5))
    assert smoothed.shape == baseline.shape
    assert not np.array_equal(smoothed, baseline)
    np.testing.assert_array_equal(image, original)


def test_dense_gradient_smoothing_happens_after_pyramid_resizing() -> None:
    image = np.random.default_rng(4).integers(0, 256, (43, 57, 3), dtype=np.uint8)
    settings = HOGSettings(gradient_sigma=0.5, pyramid_scale=1.2, pyramid_levels=2)
    hog = create_hog(settings)
    batches = list(_sliding_features(image, hog, settings))
    assert len(batches) == 2
    for level, (features, boxes) in enumerate(batches):
        scale = settings.pyramid_scale**level
        size = (round(57 / scale), round(43 / scale))
        resized = image if level == 0 else cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        smoothed = cv2.GaussianBlur(resized, (0, 0), sigmaX=0.5, sigmaY=0.5, borderType=cv2.BORDER_REFLECT_101)
        expected = hog.compute(smoothed, winStride=(5, 5)).reshape(-1, 900)
        np.testing.assert_array_equal(features, expected)
        assert len(features) == len(boxes)


def test_training_and_augmentation_use_the_selected_gradient_sigma(tmp_path: Path, monkeypatch) -> None:
    image = np.random.default_rng(15).integers(0, 256, (90, 110, 3), dtype=np.uint8)
    path = tmp_path / "00000.ppm"
    assert cv2.imwrite(str(path), image)
    record = ImageRecord(path.name, path, "train", (Annotation(path.name, (15, 15, 45, 45), 1),))
    seen = []
    original_compute = hog_lda._compute_hog

    def capture_gradient(source, hog, gradient_sigma=0.0, win_stride=(0, 0)):
        seen.append((source.shape, gradient_sigma))
        return original_compute(source, hog, gradient_sigma, win_stride)

    monkeypatch.setattr(hog_lda, "_compute_hog", capture_gradient)
    positives, negatives, info = training_examples(
        [record], HOGSettings(gradient_sigma=0.5), augmentation=TrainingAugmentation(copies=1),
    )
    assert len(positives) == len(negatives) == 2
    assert info["gradient_sigma"] == 0.5
    assert len(seen) >= 5
    assert all(shape == (30, 30, 3) and sigma == 0.5 for shape, sigma in seen)


@pytest.mark.parametrize("kwargs, dimension", [
    ({}, 900), ({"bins": 6}, 600), ({"bins": 12}, 1200),
    ({"block_cells": 3}, 1296), ({"signed_gradient": True}, 900),
])
def test_representation_dimensions_and_fixed_spatial_weighting(kwargs, dimension) -> None:
    settings = HOGSettings(**kwargs)
    hog = create_hog(settings)
    image = np.random.default_rng(37).integers(0, 256, (50, 60, 3), dtype=np.uint8)
    assert hog.getDescriptorSize() == dimension
    assert hog.getWinSigma() == 2.5
    assert hog.signedGradient is settings.signed_gradient
    assert hog.L2HysThreshold == settings.l2_hys_threshold
    assert feature_vector(image, (5, 5, 35, 35), hog).shape == (dimension,)


def test_l2_hys_threshold_changes_actual_features_in_fresh_processes() -> None:
    code = '''
import hashlib, json, sys
import numpy as np
from roadsign.hog_lda import HOGSettings, create_hog
image=np.random.default_rng(2390).integers(0,256,(60,80,3),dtype=np.uint8)
hog=create_hog(HOGSettings(l2_hys_threshold=float(sys.argv[1])))
print(json.dumps({"threshold":hog.L2HysThreshold,"features":hashlib.sha256(hog.compute(image).tobytes()).hexdigest()}))
'''
    fingerprints = []
    for threshold in [0.1, 0.2, 0.3]:
        result = subprocess.run([sys.executable, "-c", code, str(threshold)], capture_output=True, text=True, check=True)
        value = json.loads(result.stdout)
        assert value["threshold"] == threshold
        fingerprints.append(value["features"])
    assert len(set(fingerprints)) == 3


@pytest.mark.parametrize("kwargs", [
    {"bins": 0}, {"block_cells": 0}, {"block_cells": 7}, {"cell": 4},
    {"l2_hys_threshold": 0}, {"l2_hys_threshold": float("nan")},
    {"l2_hys_threshold": 1.1}, {"block_weight_sigma": 0},
])
def test_invalid_hog_representation_is_rejected(kwargs) -> None:
    with pytest.raises(ValueError):
        HOGSettings(**kwargs)
