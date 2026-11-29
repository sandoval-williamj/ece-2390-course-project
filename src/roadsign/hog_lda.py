"""HOG + Linear Discriminant Analysis traffic-sign detector.

Based on the HOG/LDA baseline in Houben et al. (IJCNN 2013), Section V:
30x30 windows, 5x5 HOG cells, 2x2-cell blocks, multiscale scanning.

This is an independent educational reimplementation, NOT the authors' code.
The available paper does not specify every preprocessing/stride/regularization
choice; see README.md for explicit differences and limitations.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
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
    gradient_sigma: float = 0.0
    signed_gradient: bool = False
    l2_hys_threshold: float = 0.2
    block_weight_sigma: float = 2.5

    def __post_init__(self) -> None:
        if min(self.window, self.cell, self.block_cells, self.bins) < 1:
            raise ValueError("HOG window, cell, block_cells, and bins must be positive")
        if self.cell * self.block_cells > self.window or self.window % self.cell:
            raise ValueError("HOG blocks must fit the window and the window must align to cells")
        if not math.isfinite(self.l2_hys_threshold) or not 0 < self.l2_hys_threshold <= 1:
            raise ValueError("l2_hys_threshold must be finite and in (0, 1]")
        if not math.isfinite(self.block_weight_sigma) or self.block_weight_sigma <= 0:
            raise ValueError("block_weight_sigma must be finite and positive")
        if self.pyramid_levels < 1:
            raise ValueError("pyramid_levels must be positive")
        if not math.isfinite(self.pyramid_scale) or self.pyramid_scale <= 1:
            raise ValueError("pyramid_scale must be finite and greater than 1")
        if not math.isfinite(self.image_upsample) or self.image_upsample < 1:
            raise ValueError("image_upsample must be finite and at least 1")
        if self.window_stride < 1:
            raise ValueError("window_stride must be positive")
        if not math.isfinite(self.gradient_sigma) or self.gradient_sigma < 0:
            raise ValueError("gradient_sigma must be finite and nonnegative")


@dataclass(frozen=True)
class CLAHESettings:
    """Optional full-frame lightness normalization before any HOG extraction."""

    enabled: bool = False
    clip_limit: float = 2.0
    tile_grid_size: int = 8

    def __post_init__(self) -> None:
        if not math.isfinite(self.clip_limit) or self.clip_limit <= 0:
            raise ValueError("CLAHE clip_limit must be finite and positive")
        if self.tile_grid_size < 1:
            raise ValueError("CLAHE tile_grid_size must be positive")


def normalize_contrast(
    image_bgr: NDArray[np.uint8], contrast: CLAHESettings = CLAHESettings(),
) -> NDArray[np.uint8]:
    """Apply CLAHE to Lab lightness; leave the caller's original image intact."""
    if not contrast.enabled:
        return image_bgr
    if image_bgr.dtype != np.uint8 or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("CLAHE expects a uint8 BGR image with shape (height, width, 3)")
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(
        clipLimit=contrast.clip_limit,
        tileGridSize=(contrast.tile_grid_size, contrast.tile_grid_size),
    )
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


@dataclass(frozen=True)
class TrainingAugmentation:
    """Mild training-only jitter; copies are additional to each original sample."""

    copies: int = 0
    translation_fraction: float = 0.08
    scale_fraction: float = 0.10
    brightness_fraction: float = 0.20
    max_blur_sigma: float = 0.60
    positive_min_iou: float = 0.70
    negative_max_iou: float = 0.10

    def __post_init__(self) -> None:
        if self.copies < 0:
            raise ValueError("augmentation copies must be nonnegative")
        for name in ("translation_fraction", "scale_fraction", "brightness_fraction"):
            if not 0 <= getattr(self, name) < 1:
                raise ValueError(f"{name} must be between 0 and 1 (exclusive)")
        if not math.isfinite(self.max_blur_sigma) or self.max_blur_sigma < 0:
            raise ValueError("max_blur_sigma must be finite and nonnegative")
        if not 0 < self.positive_min_iou <= 1 or not 0 < self.negative_max_iou <= 1:
            raise ValueError("augmentation IoU limits must be in (0, 1]")


def create_hog(settings: HOGSettings = HOGSettings()) -> cv2.HOGDescriptor:
    """Build HOG; compare L2-Hys thresholds in separate processes (OpenCV cache)."""
    block = settings.cell * settings.block_cells
    return cv2.HOGDescriptor(
        (settings.window, settings.window),
        (block, block),
        (settings.cell, settings.cell),
        (settings.cell, settings.cell),
        settings.bins,
        1, settings.block_weight_sigma, 0,  # Central differences, spatial weights, L2-Hys.
        settings.l2_hys_threshold,
        False, 64, settings.signed_gradient,  # Preserve gamma and internal-level defaults.
    )


def _resized_patch(
    image: NDArray[np.uint8], bbox: BBox, hog: cv2.HOGDescriptor
) -> NDArray[np.uint8]:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    if x1 >= x2 or y1 >= y2:
        raise ValueError(f"Invalid crop box: {bbox}")
    patch = image[y1:y2, x1:x2]
    width, height = hog.winSize
    interpolation = cv2.INTER_AREA if max(patch.shape[:2]) > width else cv2.INTER_LINEAR
    return cv2.resize(patch, (width, height), interpolation=interpolation)


def feature_vector(
    image: NDArray[np.uint8], bbox: BBox, hog: cv2.HOGDescriptor,
    gradient_sigma: float = 0.0,
) -> NDArray[np.float32]:
    """Crop an original-image box; resize to the HOG window; compute HOG."""
    descriptor = _compute_hog(_resized_patch(image, bbox, hog), hog, gradient_sigma)
    return np.asarray(descriptor, dtype=np.float32).reshape(-1)


def _compute_hog(
    image: NDArray[np.uint8], hog: cv2.HOGDescriptor, gradient_sigma: float = 0.0,
    win_stride: tuple[int, int] = (0, 0),
) -> NDArray[np.float32] | None:
    """Optionally smooth the resized HOG input before OpenCV's derivatives."""
    if not math.isfinite(gradient_sigma) or gradient_sigma < 0:
        raise ValueError("gradient_sigma must be finite and nonnegative")
    if gradient_sigma > 0:
        image = cv2.GaussianBlur(
            image, (0, 0), sigmaX=gradient_sigma, sigmaY=gradient_sigma,
            borderType=cv2.BORDER_REFLECT_101,
        )
    return hog.compute(image, winStride=win_stride)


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
    # HOG can have more dimensions than annotated signs. Shrinkage makes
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
    augmentation: TrainingAugmentation = TrainingAugmentation(),
    contrast: CLAHESettings = CLAHESettings(),
) -> tuple[NDArray[np.float32], NDArray[np.float32], dict[str, object]]:
    """Use TRAIN-only GT sign crops as positives; background/non-targets as negatives.

    Mix random backgrounds and other traffic sign classes,
    then sample a balanced initial set of negatives. No dev GT is ever seen.
    """
    rng = np.random.default_rng(seed)
    hog = create_hog(settings)
    positives: list[NDArray[np.float32]] = []
    negative_pool: list[NDArray[np.float32]] = []
    positive_sources: list[tuple[ImageRecord, BBox]] = []
    negative_sources: list[tuple[ImageRecord, BBox]] = []

    for record in records:
        image = cv2.imread(str(record.path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not read training image {record.path}")
        image = normalize_contrast(image, contrast)
        target_boxes = [ann.bbox for ann in record.target_annotations]
        for box in target_boxes:
            positives.append(feature_vector(image, box, hog, settings.gradient_sigma))
            positive_sources.append((record, box))

        # Other sign categories are genuine counterexamples to this binary detector.
        for ann in record.annotations:
            if ann.bbox not in target_boxes:
                negative_pool.append(feature_vector(image, ann.bbox, hog, settings.gradient_sigma))
                negative_sources.append((record, ann.bbox))

        # Random negatives are part of the published HOG+LDA training scheme.
        for _ in range(2):
            box = _random_background_bbox(rng, image.shape, target_boxes)
            if box is not None:
                negative_pool.append(feature_vector(image, box, hog, settings.gradient_sigma))
                negative_sources.append((record, box))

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
    original_positive_count = len(positive_array)
    original_negative_count = len(negative_array)
    if augmentation.copies:
        extra_positive, extra_negative = _augment_training_samples(
            positive_sources, [negative_sources[i] for i in indices],
            hog, augmentation, seed,
            contrast,
            settings.gradient_sigma,
        )
        positive_array = np.concatenate((positive_array, extra_positive))
        negative_array = np.concatenate((negative_array, extra_negative))
    info = {
        "training_images": len(records),
        "positives": len(positive_array),
        "initial_negatives": len(negative_array),
        "negative_pool_size": len(negative_pool),
        "contrast_normalization": asdict(contrast),
        "gradient_sigma": settings.gradient_sigma,
        "augmentation": {
            **asdict(augmentation),
            "original_positives": original_positive_count,
            "original_negatives": original_negative_count,
            "added_positives": len(positive_array) - original_positive_count,
            "added_negatives": len(negative_array) - original_negative_count,
            "applied_to": "positive and selected negative training samples only",
            "seed": seed,
        },
    }
    return positive_array, negative_array, info


def _jitter_training_box(
    rng: np.random.Generator, bbox: BBox, shape: tuple[int, ...],
    target_boxes: list[BBox], positive: bool, policy: TrainingAugmentation,
) -> BBox | None:
    """Keep jittered positives aligned with their sign and negatives off targets."""
    height, width = shape[:2]
    x1, y1, x2, y2 = bbox
    box_w, box_h = x2 - x1, y2 - y1

    def valid(box: BBox) -> bool:
        if box[0] >= box[2] or box[1] >= box[3]:
            return False
        if positive:
            return intersection_over_union(box, bbox) >= policy.positive_min_iou
        return all(intersection_over_union(box, gt) < policy.negative_max_iou for gt in target_boxes)

    for _ in range(12):
        scale = rng.uniform(1 - policy.scale_fraction, 1 + policy.scale_fraction)
        cx = (x1 + x2) / 2 + rng.uniform(-1, 1) * policy.translation_fraction * box_w
        cy = (y1 + y2) / 2 + rng.uniform(-1, 1) * policy.translation_fraction * box_h
        box = (
            max(0, round(cx - scale * box_w / 2)),
            max(0, round(cy - scale * box_h / 2)),
            min(width, round(cx + scale * box_w / 2)),
            min(height, round(cy + scale * box_h / 2)),
        )
        if valid(box):
            return box
    return bbox if valid(bbox) else None


def _augment_training_samples(
    positives: list[tuple[ImageRecord, BBox]],
    negatives: list[tuple[ImageRecord, BBox]],
    hog: cv2.HOGDescriptor, policy: TrainingAugmentation, seed: int,
    contrast: CLAHESettings = CLAHESettings(),
    gradient_sigma: float = 0.0,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    # Independent per-sample streams preserve the original negative sampling RNG
    # and make the first N copies identical in N-copy and larger experiments.
    by_path: dict[Path, list[tuple[bool, int, ImageRecord, BBox]]] = {}
    for positive, sources in ((True, positives), (False, negatives)):
        for index, (record, bbox) in enumerate(sources):
            by_path.setdefault(record.path, []).append((positive, index, record, bbox))
    added: dict[bool, list[NDArray[np.float32]]] = {True: [], False: []}
    for path, sources in by_path.items():
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not read training image {path}")
        image = normalize_contrast(image, contrast)
        for positive, index, record, bbox in sources:
            rng = np.random.default_rng(np.random.SeedSequence([seed, 0xA061, int(positive), index]))
            targets = [ann.bbox for ann in record.target_annotations]
            for _ in range(policy.copies):
                jittered = _jitter_training_box(rng, bbox, image.shape, targets, positive, policy)
                if jittered is None:
                    continue
                patch = _resized_patch(image, jittered, hog)
                gain = rng.uniform(1 - policy.brightness_fraction, 1 + policy.brightness_fraction)
                patch = np.clip(patch.astype(np.float32) * gain, 0, 255).astype(np.uint8)
                sigma = rng.uniform(0, policy.max_blur_sigma)
                if sigma > 0:
                    patch = cv2.GaussianBlur(patch, (3, 3), sigmaX=sigma)
                added[positive].append(np.asarray(_compute_hog(patch, hog, gradient_sigma), dtype=np.float32).reshape(-1))
    dimension = hog.getDescriptorSize()
    return tuple(np.asarray(added[label], dtype=np.float32).reshape(-1, dimension) for label in (True, False))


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
        features = _compute_hog(
            scaled, hog, settings.gradient_sigma,
            win_stride=(settings.window_stride, settings.window_stride),
        )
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
    contrast: CLAHESettings = CLAHESettings(),
) -> list[Detection]:
    """Score dense multiscale HOG windows with LDA, then apply NMS."""
    image_bgr = normalize_contrast(image_bgr, contrast)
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
    contrast: CLAHESettings = CLAHESettings(),
) -> NDArray[np.float32]:
    """Collect high-scoring false positives from *training images only*."""
    hog = create_hog(settings)
    candidates: list[tuple[float, NDArray[np.float32]]] = []
    for record in records:
        image = cv2.imread(str(record.path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not read {record.path}")
        # Normalize once, sharing the full-frame transform between detection and crops.
        image = normalize_contrast(image, contrast)
        target_boxes = [ann.bbox for ann in record.target_annotations]
        # Mine with a permissive threshold so there is always a ranking to inspect.
        wide_settings = HOGSettings(**{**settings.__dict__, "score_threshold": -1e12})
        detections = detect_hog_lda(image, record.filename, model, wide_settings)
        for detection in detections:
            if all(intersection_over_union(detection.bbox, gt) < 0.10 for gt in target_boxes):
                candidates.append((detection.confidence, feature_vector(image, detection.bbox, hog, settings.gradient_sigma)))
    candidates.sort(key=lambda item: -item[0])
    features = [feature for _, feature in candidates[:count]]
    return np.asarray(features, dtype=np.float32).reshape(-1, hog.getDescriptorSize())


def train_hog_lda(
    records: tuple[ImageRecord, ...] | list[ImageRecord],
    settings: HOGSettings = HOGSettings(),
    seed: int = 2390,
    hard_negative_rounds: int = 0,
    augmentation: TrainingAugmentation = TrainingAugmentation(),
    contrast: CLAHESettings = CLAHESettings(),
) -> tuple[HOGModel, dict[str, object]]:
    positives, negatives, info = training_examples(records, settings, seed, augmentation, contrast)
    counts: list[int] = []
    model = fit_lda(positives, negatives)
    for _ in range(hard_negative_rounds):
        hard = mine_hard_negatives(records, model, settings, len(positives), contrast)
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
