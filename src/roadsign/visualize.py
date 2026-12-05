from __future__ import annotations
from typing import Iterable, Sequence
import cv2
import matplotlib
import numpy as np
from numpy.typing import NDArray
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.patches import Patch, Rectangle
from roadsign.dataset import Annotation, read_image
from roadsign.evaluate import Detection
from roadsign.evaluate import EvaluationResult


def _show_image(
    axes: Axes,
    image_bgr: NDArray[np.uint8],
    ground_truth: Iterable[Annotation],
    detections: Iterable[Detection],
    title: str,
) -> None:
    axes.imshow(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    axes.set_title(title)
    axes.axis("off")
    for annotation in ground_truth:
        x1, y1, x2, y2 = annotation.bbox
        axes.add_patch(
            Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                fill=False,
                edgecolor="limegreen",
                linewidth=2,
            )
        )
    for detection in detections:
        x1, y1, x2, y2 = detection.bbox
        axes.add_patch(
            Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                fill=False,
                edgecolor="darkorange",
                linewidth=2,
            )
        )
        axes.text(
            x1,
            max(0, y1 - 3),
            f"{detection.confidence:.2f}",
            color="darkorange",
            fontsize=8,
            bbox={"facecolor": "black", "alpha": 0.55, "pad": 1},
        )
    axes.legend(
        handles=[
            Patch(facecolor="none", edgecolor="limegreen", label="Ground truth"),
            Patch(facecolor="none", edgecolor="darkorange", label="Prediction"),
        ],
        loc="lower right",
        framealpha=0.9,
    )


def _show_precision_recall(
    axes: Axes, results: Sequence[EvaluationResult]
) -> None:
    for result in results:
        label = f"IoU {result.iou_threshold:.2f}, AP {result.average_precision:.3f}"
        if result.recall.size:
            recall = np.r_[0.0, result.recall]
            precision = np.r_[1.0, result.precision]
            axes.step(recall, precision, where="post", linewidth=2, label=label)
        else:
            axes.plot([], [], label=label)
    axes.set(
        xlim=(0.0, 1.0),
        ylim=(0.0, 1.05),
        xlabel="Recall",
        ylabel="Precision",
        title="Prohibitory-sign precision–recall",
    )
    axes.grid(alpha=0.25)
    axes.legend(loc="lower left")


def save_report_figures(dataset, detections, results, out):
    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    records = {r.filename: r for r in dataset.records}
    fig, ax = plt.subplots(figsize=(7.5, 4.9), layout="constrained")
    _show_precision_recall(ax, results)
    ax.set_title("Precision–recall at five matching IoUs")
    fig.savefig(figures / "precision_recall.pdf", dpi=180)
    plt.close(fig)

    def scene(filename, name, region=None, title=None):
        record = records[filename]
        image = read_image(record.path)
        shown = [d for d in detections if d.filename == filename]
        if region:
            rx, ry, rx2, ry2 = region
            shown = [d for d in shown if rx <= d.bbox[0] <= rx2 and ry <= d.bbox[1] <= ry2]
        fig, ax = plt.subplots(figsize=(8, 4.7), layout="constrained")
        _show_image(ax, image, record.target_annotations, shown, title or filename)
        if region:
            x,y,x2,y2 = region
            ax.set(xlim=(x,x2), ylim=(y2,y))
            ax.get_legend().remove()
        fig.savefig(figures / f"{name}.png", dpi=180)
        plt.close(fig)

    scene("00601.ppm", "sample_detection")
    scene("00720.ppm", "small_sign", region=(687,379,807,499), title="Small target: 00720.ppm")
