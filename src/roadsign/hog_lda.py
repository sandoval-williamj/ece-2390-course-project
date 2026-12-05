from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
from numpy.typing import NDArray
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from roadsign.dataset import BBox, ImageRecord, read_image
from roadsign.evaluate import Detection, intersection_over_union


SEED = 2390
WINDOW = 30
CELL = 5
BLOCK_CELLS = 3
BINS = 9
PYRAMID_LEVELS = 6
PYRAMID_SCALE = 2**0.5
STRIDE = 5
SCORE_THRESHOLD = 30.0
NMS_IOU = 0.10
TOP_BEFORE_NMS = 600
MAX_DETECTIONS = 100


def normalize_contrast(image_bgr: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Apply CLAHE once to full-image Lab lightness before crops or scanning."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def create_hog() -> cv2.HOGDescriptor:
    return cv2.HOGDescriptor(
        (WINDOW, WINDOW), (CELL * BLOCK_CELLS, CELL * BLOCK_CELLS), (CELL, CELL), (CELL, CELL), BINS, 1, 2.5, 0, 0.2, False, 64, True,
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


def feature_vector(image: NDArray[np.uint8], bbox: BBox,hog: cv2.HOGDescriptor) -> NDArray[np.float32]:
    patch = _resized_patch(image, bbox, hog)
    return np.asarray(hog.compute(patch, winStride=(0, 0)), dtype=np.float32).reshape(-1)


@dataclass(frozen=True)
class HOGModel:
    weights: NDArray[np.float64]
    bias: float
    def scores(self, features: NDArray[np.float32]) -> NDArray[np.float64]:
        return np.asarray(features @ self.weights + self.bias, dtype=np.float64)
    def save(self, path: Path | str) -> None:
        np.savez_compressed(path, weights=self.weights, bias=np.float64(self.bias))


def fit_lda(positives: NDArray[np.float32], negatives: NDArray[np.float32]) -> HOGModel:
    """Regularized binary LDA for HOG features (positive=prohibitory)."""
    x = np.concatenate((positives, negatives)).astype(np.float64, copy=False)
    y = np.r_[np.ones(len(positives), dtype=int), np.zeros(len(negatives), dtype=int)]
    classifier = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    classifier.fit(x, y)
    return HOGModel(weights=np.asarray(classifier.coef_[0], dtype=np.float64),bias=float(classifier.intercept_[0]),)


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


def train_hog_lda(records: tuple[ImageRecord, ...]) -> tuple[HOGModel, dict]:
    """Fit once on sign crops and equally many sampled training negatives."""
    rng = np.random.default_rng(SEED)
    hog = create_hog()
    positives, negative_pool = [], []
    for record in records:
        image = read_image(record.path)
        image = normalize_contrast(image)
        targets = [ann.bbox for ann in record.target_annotations]
        for box in targets:
            positives.append(feature_vector(image, box, hog))
        for ann in record.annotations:
            if ann.bbox not in targets:
                negative_pool.append(feature_vector(image, ann.bbox, hog))
        for _ in range(2):
            box = _random_background_bbox(rng, image.shape, targets)
            if box is not None:
                negative_pool.append(feature_vector(image, box, hog))
    indices = rng.choice(len(negative_pool), size=len(positives),replace=len(negative_pool) < len(positives))
    positive_array = np.asarray(positives, dtype=np.float32)
    negatives = np.asarray([negative_pool[i] for i in indices], dtype=np.float32)
    info = {"training_images": len(records), "positives": len(positives),
            "negatives": len(negatives), "negative_pool_size": len(negative_pool),
            "hog_descriptor_size": hog.getDescriptorSize(), "seed": SEED,
            "lda_solver": "lsqr", "lda_shrinkage": "auto"}
    return fit_lda(positive_array, negatives), info


def _sliding_features(
    image_bgr: NDArray[np.uint8], hog: cv2.HOGDescriptor
):
    """Yield batches (HOG matrix, original-image boxes) for multiscale scanning."""
    img_height, img_width = image_bgr.shape[:2]
    window = WINDOW
    for level in range(PYRAMID_LEVELS):
        scale = PYRAMID_SCALE**level
        level_w = int(round(img_width / scale))
        level_h = int(round(img_height / scale))
        if min(level_w, level_h) < window:
            break
        scaled = (
            image_bgr if (level_w, level_h) == (img_width, img_height)
            else cv2.resize(image_bgr, (level_w, level_h),interpolation=cv2.INTER_AREA,)
        )

        features = hog.compute(scaled, winStride=(STRIDE, STRIDE))
        if features is None:
            continue
        columns = 1+(level_w-window)//STRIDE
        rows = 1+(level_h-window)//STRIDE
        feature_dim = hog.getDescriptorSize()
        matrix = np.asarray(features, dtype=np.float32).reshape(-1, feature_dim)
        if matrix.shape[0] != rows * columns:
            raise RuntimeError("Unexpected dense HOG layout!")
        scale_x = img_width/level_w
        scale_y = img_height/level_h
        for start in range(0, len(matrix), 2048):
            stop = min(start + 2048, len(matrix))
            indices = np.arange(start, stop)
            xs = (indices % columns) * STRIDE
            ys = (indices // columns) * STRIDE
            boxes: list[BBox] = []
            for x, y in zip(xs, ys):
                x1 = min(img_width - 1, int(round(x * scale_x)))
                y1 = min(img_height - 1, int(round(y * scale_y)))
                x2 = min(img_width, int(round((x + window) * scale_x)))
                y2 = min(img_height, int(round((y + window) * scale_y)))
                boxes.append((x1, y1, x2, y2))
            yield matrix[start:stop], boxes


def _nms(
    detections: list[Detection]
) -> list[Detection]:
    sorted_detections = sorted(detections, key=lambda d: -d.confidence)[: TOP_BEFORE_NMS]
    selected: list[Detection] = []
    for proposal in sorted_detections:
        if all(intersection_over_union(proposal.bbox, keep.bbox) < NMS_IOU for keep in selected):
            selected.append(proposal)
            if len(selected) == MAX_DETECTIONS:
                break
    return selected


def detect_hog_lda(
    image_bgr: NDArray[np.uint8],
    filename: str,
    model: HOGModel,
) -> list[Detection]:
    """Score dense multiscale HOG windows with LDA, then apply NMS."""
    image_bgr = normalize_contrast(image_bgr)
    hog = create_hog()
    output: list[Detection] = []
    for matrix, boxes in _sliding_features(image_bgr, hog):
        scores = model.scores(matrix)
        idx = np.flatnonzero(scores >= SCORE_THRESHOLD)
        output.extend(Detection(filename, boxes[int(i)], float(scores[i])) for i in idx)
        if len(output) > 2 * TOP_BEFORE_NMS:
            output = sorted(output, key=lambda d: -d.confidence)[: TOP_BEFORE_NMS]
    return _nms(output)
