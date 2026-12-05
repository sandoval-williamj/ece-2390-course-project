from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roadsign.dataset import load_gtsdb, read_image
from roadsign.evaluate import evaluate_detections, metrics_at_confidence, write_predictions
from roadsign.hog_lda import SCORE_THRESHOLD, train_hog_lda, detect_hog_lda
from roadsign.visualize import save_report_figures


def main():
    """Train the final detector and recreate the report results and figures."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/report"))
    args = parser.parse_args()
    start = time.perf_counter()
    training, evaluation = load_gtsdb(args.data_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Training on {len(training.records)} images with seed 2390", flush=True)
    model, training_info = train_hog_lda(training.records)
    model.save(args.output_dir / "hog_lda_model.npz")
    detections = []
    for index, record in enumerate(evaluation.records, 1):
        image = read_image(record.path)
        detections.extend(detect_hog_lda(image, record.filename, model))
        if index % 10 == 0:
            print(f"Evaluated {index}/{len(evaluation.records)} images", flush=True)
    results = [evaluate_detections(detections, evaluation.target_annotations, iou)
               for iou in (.9, .8, .7, .6, .5)]
    metrics = {
        "method": "CLAHE + signed HOG + LDA", "training": training_info,
        "evaluation_image_count": len(evaluation.records),
        "ground_truth_count": len(evaluation.target_annotations),
        "detection_count": len(detections), "score_threshold": SCORE_THRESHOLD,
        "ap_protocol": "conventional all-points interpolated AP, not official GTSDB scoring",
        "evaluation_caveat": "Evaluation images were inspected repeatedly during project development",
        "results": {f"{r.iou_threshold:.2f}": {"average_precision": r.average_precision,
                    "operating_point": metrics_at_confidence(r, SCORE_THRESHOLD)} for r in results},
    }

    write_predictions(args.output_dir / "predictions.csv", detections)
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    save_report_figures(evaluation, detections, results, args.output_dir)
    ap50 = metrics["results"]["0.50"]["average_precision"]
    ap60 = metrics["results"]["0.60"]["average_precision"]
    print(f"AP50={ap50:.2%}, AP60={ap60:.2%}")
    print(f"Outputs: {args.output_dir}; elapsed: {time.perf_counter() - start:.1f} seconds")


if __name__ == "__main__":
    main()
