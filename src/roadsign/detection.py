"""Bounding-box predictions shared by detection, evaluation, and plotting."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from roadsign.dataset import BBox


@dataclass(frozen=True)
class Detection:
    filename: str
    bbox: BBox
    confidence: float


def write_predictions(path: Path, detections: list[Detection]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["filename", "x1", "y1", "x2", "y2", "confidence"])
        for detection in detections:
            writer.writerow([
                detection.filename, *detection.bbox, f"{detection.confidence:.8f}",
            ])
