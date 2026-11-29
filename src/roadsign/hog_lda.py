"""HOG + Linear Discriminant Analysis traffic-sign detector.

Based on the HOG/LDA baseline in Houben et al. (IJCNN 2013), Section V:
30x30 windows, 5x5 HOG cells, 2x2-cell blocks, multiscale scanning.

This is an independent educational reimplementation, NOT the authors' code.
The available paper does not specify every preprocessing/stride/regularization
choice; see README.md for explicit differences and limitations.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from roadsign.dataset import BBox, ImageRecord
from roadsign.detection import Detection
from roadsign.evaluate import intersection_over_union


@dataclass(frozen=True)
class HOGSettings:
    window: int = 30
    cell: int = 5
    block_cells: int = 2
    bins: int = 9
    pyramid_levels: int = 6
    pyramid_scale: float = 2**0.5
    image_upsample: float = 1.0
    window_stride: int = 5  # Use 10 to recreate the original coarse baseline.
    score_threshold: float = 0.0  # raw LDA decision score, NOT probability
    nms_iou: float = 0.30
    max_detections: int = 100
    top_before_nms: int = 600

    def __post_init__(self) -> None:
        if self.pyramid_levels < 1:
            raise ValueError("pyramid_levels must be positive")
        if not math.isfinite(self.pyramid_scale) or self.pyramid_scale <= 1:
            raise ValueError("pyramid_scale must be finite and greater than 1")
        if not math.isfinite(self.image_upsample) or self.image_upsample < 1:
            raise ValueError("image_upsample must be finite and at least 1")
        if self.window_stride < 1:
            raise ValueError("window_stride must be positive")


def create_hog(settings: HOGSettings = HOGSettings()) -> cv2.HOGDescriptor:
    block = settings.cell * settings.block_cells
    return cv2.HOGDescriptor(
        (settings.window, settings.window),
        (block, block),
        (settings.cell, settings.cell),
        (settings.cell, settings.cell),
        settings.bins,
    )


def feature_vector(
    image: NDArray[np.uint8], bbox: BBox, hog: cv2.HOGDescriptor
) -> NDArray[np.float32]:
    """Crop an original-image box; resize to the HOG window; compute HOG."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    if x1 >= x2 or y1 >= y2:
        raise ValueError(f"Invalid crop box: {bbox}")
    patch = image[y1:y2, x1:x2]
    width, height = hog.winSize
    interpolation = cv2.INTER_AREA if max(patch.shape[:2]) > width else cv2.INTER_LINEAR
    resized = cv2.resize(patch, (width, height), interpolation=interpolation)
    descriptor = hog.compute(resized)
    return np.asarray(descriptor, dtype=np.float32).reshape(-1)


@dataclass(frozen=True)
class HOGModel:
    weights: NDArray[np.float64]
    bias: float

    def scores(self, features: NDArray[np.float32]) -> NDArray[np.float64]:
        return np.asarray(features @ self.weights + self.bias, dtype=np.float64)

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, weights=self.weights, bias=np.float64(self.bias))

    @staticmethod
    def load(path: Path | str) -> "HOGModel":
        with np.load(path, allow_pickle=False) as data:
            return HOGModel(
                weights=np.asarray(data["weights"], dtype=np.float64),
                bias=float(data["bias"]),
            )


def fit_lda(positives: NDArray[np.float32], negatives: NDArray[np.float32]) -> HOGModel:
    """Regularized binary LDA for HOG features (positive=prohibitory)."""
    if positives.ndim != 2 or negatives.ndim != 2:
        raise ValueError("Expected two 2D feature matrices")
    if not len(positives) or not len(negatives):
        raise ValueError("Both positive and negative training samples are required")
    if positives.shape[1] != negatives.shape[1]:
        raise ValueError("Positive and negative feature sizes disagree")
    x = np.concatenate((positives, negatives)).astype(np.float64, copy=False)
    y = np.r_[np.ones(len(positives), dtype=int), np.zeros(len(negatives), dtype=int)]
    # HOG has 900 dimensions but annotated signs may be scarce. Shrinkage makes
    # pooled-covariance estimation possible in this small-sample regime.
    classifier = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    classifier.fit(x, y)
    return HOGModel(
        weights=np.asarray(classifier.coef_[0], dtype=np.float64),
        bias=float(classifier.intercept_[0]),
    )


def _random_background_bbox(
    rng: np.random.Generator,
    shape: tuple[int, ...],
    target_boxes: list[BBox],
    attempts: int = 40,
) -> BBox | None:
    height, width = shape[:2]
    upper = min(height, width, 128)
    if upper < 16:
        return None
    for _ in range(attempts):
        size = int(rng.integers(16, upper + 1))
        x1 = int(rng.integers(0, width - size + 1))
        y1 = int(rng.integers(0, height - size + 1))
        box = (x1, y1, x1 + size, y1 + size)
        if all(intersection_over_union(box, gt) < 0.10 for gt in target_boxes):
            return box
    return None


def training_examples(
    records: tuple[ImageRecord, ...] | list[ImageRecord],
    settings: HOGSettings,
    seed: int = 2390,
) -> tuple[NDArray[np.float32], NDArray[np.float32], dict[str, int]]:
    """Use TRAIN-only GT sign crops as positives; background/non-targets as negatives.

    Mix random backgrounds and other traffic sign classes,
    then sample a balanced initial set of negatives. No dev GT is ever seen.
    """
    rng = np.random.default_rng(seed)
    hog = create_hog(settings)
    positives: list[NDArray[np.float32]] = []
    negative_pool: list[NDArray[np.float32]] = []

    for record in records:
        image = cv2.imread(str(record.path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not read training image {record.path}")
        target_boxes = [ann.bbox for ann in record.target_annotations]
        for box in target_boxes:
            positives.append(feature_vector(image, box, hog))

        # Other sign categories are genuine counterexamples to this binary detector.
        for ann in record.annotations:
            if ann.bbox not in target_boxes:
                negative_pool.append(feature_vector(image, ann.bbox, hog))

        # Random negatives are part of the published HOG+LDA training scheme.
        for _ in range(2):
            box = _random_background_bbox(rng, image.shape, target_boxes)
            if box is not None:
                negative_pool.append(feature_vector(image, box, hog))

    if not positives:
        raise ValueError("No prohibitory training annotations found. Check gt.txt.")
    if not negative_pool:
        raise ValueError("Could not sample background training windows")

    # P initial negatives, where P is the number of positive examples (paper).
    indices = rng.choice(
        len(negative_pool), size=len(positives), replace=len(negative_pool) < len(positives)
    )
    positive_array = np.asarray(positives, dtype=np.float32)
    negative_array = np.asarray([negative_pool[i] for i in indices], dtype=np.float32)
    info = {
        "training_images": len(records),
        "positives": len(positive_array),
        "initial_negatives": len(negative_array),
        "negative_pool_size": len(negative_pool),
    }
    return positive_array, negative_array, info


def _sliding_features(
    image_bgr: NDArray[np.uint8], hog: cv2.HOGDescriptor, settings: HOGSettings
):
    """Yield batches (HOG matrix, original-image boxes) for multiscale scanning."""
    img_height, img_width = image_bgr.shape[:2]
    window = settings.window
    for level in range(settings.pyramid_levels):
        scale = settings.pyramid_scale**level / settings.image_upsample
        level_w = int(round(img_width / scale))
        level_h = int(round(img_height / scale))
        if min(level_w, level_h) < window:
            break
        scaled = (
            image_bgr if (level_w, level_h) == (img_width, img_height)
            else cv2.resize(
                image_bgr, (level_w, level_h),
                interpolation=cv2.INTER_LINEAR if scale < 1 else cv2.INTER_AREA,
            )
        )
        # OpenCV computes every HOG window in C++ rather than a Python loop.
        features = hog.compute(scaled, winStride=(settings.window_stride, settings.window_stride))
        if features is None:
            continue
        columns = 1 + (level_w - window) // settings.window_stride
        rows = 1 + (level_h - window) // settings.window_stride
        feature_dim = hog.getDescriptorSize()
        matrix = np.asarray(features, dtype=np.float32).reshape(-1, feature_dim)
        if matrix.shape[0] != rows * columns:
            raise RuntimeError(
                f"Unexpected dense HOG layout: {matrix.shape[0]} windows vs {rows * columns} expected"
            )
        # Use the actual rounded image dimensions when mapping boxes back.
        scale_x = img_width / level_w
        scale_y = img_height / level_h
        # The OpenCV HOG .compute order is row-major over windows.
        for start in range(0, len(matrix), 2048):
            stop = min(start + 2048, len(matrix))
            indices = np.arange(start, stop)
            xs = (indices % columns) * settings.window_stride
            ys = (indices // columns) * settings.window_stride
            boxes: list[BBox] = []
            for x, y in zip(xs, ys):
                x1 = min(img_width - 1, int(round(x * scale_x)))
                y1 = min(img_height - 1, int(round(y * scale_y)))
                x2 = min(img_width, int(round((x + window) * scale_x)))
                y2 = min(img_height, int(round((y + window) * scale_y)))
                boxes.append((x1, y1, x2, y2))
            yield matrix[start:stop], boxes


def _nms(
    detections: list[Detection], settings: HOGSettings
) -> list[Detection]:
    sorted_detections = sorted(detections, key=lambda d: -d.confidence)[: settings.top_before_nms]
    selected: list[Detection] = []
    for proposal in sorted_detections:
        if all(intersection_over_union(proposal.bbox, keep.bbox) < settings.nms_iou for keep in selected):
            selected.append(proposal)
            if len(selected) == settings.max_detections:
                break
    return selected


def detect_hog_lda(
    image_bgr: NDArray[np.uint8],
    filename: str,
    model: HOGModel,
    settings: HOGSettings = HOGSettings(),
) -> list[Detection]:
    """Score dense multiscale HOG windows with LDA, then apply NMS."""
    hog = create_hog(settings)
    if model.weights.size != hog.getDescriptorSize():
        raise ValueError("Model feature size does not match the HOG configuration")
    output: list[Detection] = []
    for matrix, boxes in _sliding_features(image_bgr, hog, settings):
        scores = model.scores(matrix)
        idx = np.flatnonzero(scores >= settings.score_threshold)
        output.extend(
            Detection(filename, boxes[int(i)], float(scores[i])) for i in idx
        )
        # Prevent retaining very large false-positive candidate pools.
        if len(output) > 2 * settings.top_before_nms:
            output = sorted(output, key=lambda d: -d.confidence)[: settings.top_before_nms]
    return _nms(output, settings)


def mine_hard_negatives(
    records: tuple[ImageRecord, ...] | list[ImageRecord],
    model: HOGModel,
    settings: HOGSettings,
    count: int,
) -> NDArray[np.float32]:
    """Collect high-scoring false positives from *training images only*."""
    hog = create_hog(settings)
    candidates: list[tuple[float, NDArray[np.float32]]] = []
    for record in records:
        image = cv2.imread(str(record.path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not read {record.path}")
        target_boxes = [ann.bbox for ann in record.target_annotations]
        # Mine with a permissive threshold so there is always a ranking to inspect.
        wide_settings = HOGSettings(**{**settings.__dict__, "score_threshold": -1e12})
        detections = detect_hog_lda(image, record.filename, model, wide_settings)
        for detection in detections:
            if all(intersection_over_union(detection.bbox, gt) < 0.10 for gt in target_boxes):
                candidates.append((detection.confidence, feature_vector(image, detection.bbox, hog)))
    candidates.sort(key=lambda item: -item[0])
    features = [feature for _, feature in candidates[:count]]
    return np.asarray(features, dtype=np.float32).reshape(-1, hog.getDescriptorSize())


def train_hog_lda(
    records: tuple[ImageRecord, ...] | list[ImageRecord],
    settings: HOGSettings = HOGSettings(),
    seed: int = 2390,
    hard_negative_rounds: int = 0,
) -> tuple[HOGModel, dict[str, object]]:
    positives, negatives, info = training_examples(records, settings, seed)
    counts: list[int] = []
    model = fit_lda(positives, negatives)
    for _ in range(hard_negative_rounds):
        hard = mine_hard_negatives(records, model, settings, len(positives))
        if len(hard) == 0:
            counts.append(0)
            break
        negatives = np.concatenate((negatives, hard))
        counts.append(len(hard))
        model = fit_lda(positives, negatives)
    info.update({
        "mining_mode": "sliding",
        "hard_negative_round_sizes": counts,
        "final_negative_count": len(negatives),
        "hog_descriptor_size": create_hog(settings).getDescriptorSize(),
        "lda_solver": "scikit-learn lsqr with automatic covariance shrinkage",
    })
    return model, info
