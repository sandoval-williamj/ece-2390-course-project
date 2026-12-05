from __future__ import annotations
import csv
from dataclasses import dataclass
from pathlib import Path
import cv2

BBox = tuple[int, int, int, int]
PROHIBITORY_CLASS_IDS = {0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 15, 16}


@dataclass(frozen=True)
class Annotation:
    filename: str
    bbox: BBox
    class_id: int


@dataclass(frozen=True)
class ImageRecord:
    filename: str
    path: Path
    annotations: tuple[Annotation, ...]
    @property
    def target_annotations(self):
        return tuple(a for a in self.annotations if a.class_id in PROHIBITORY_CLASS_IDS)


@dataclass(frozen=True)
class GTSDBDataset:
    records: tuple[ImageRecord, ...]
    @property
    def target_annotations(self):
        return tuple(a for record in self.records for a in record.target_annotations)


def read_image(path):
    """Read an image, reporting the filename if OpenCV cannot load it."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return image


def load_gtsdb(data_dir):
    """Load the full release once and return its original 600/300 split."""
    data_dir = Path(data_dir)
    paths = [data_dir / f"{index:05d}.ppm" for index in range(900)]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing GTSDB image: {path}")
    annotations = {path.name: [] for path in paths}
    with (data_dir / "gt.txt").open(encoding="utf-8-sig") as handle:
        for row in csv.reader(handle, delimiter=";"):
            if not row or row[0].lower() == "filename":
                continue
            filename, *values = row
            x1, y1, x2, y2, class_id = map(int,values)
            if x1 < 0 or y1 < 0 or x2 < x1 or y2 < y1:
                raise ValueError(f"Invalid annotation box: {filename}")
            annotations[filename].append(Annotation(filename,(x1, y1, x2 + 1, y2 + 1),class_id))
    records = tuple(ImageRecord(path.name, path, tuple(annotations[path.name])) for path in paths)
    training, evaluation = GTSDBDataset(records[:600]),GTSDBDataset(records[600:])
    if not evaluation.target_annotations:
        raise ValueError("gt.txt must include evaluation annotations from the full release")
    return training, evaluation
