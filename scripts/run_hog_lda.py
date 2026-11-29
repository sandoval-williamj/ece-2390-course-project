"""Train/evaluate HOG+LDA on GTSDB without dev/train contamination."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import sys
from pathlib import Path

import cv2

from roadsign.dataset import DatasetError, load_gtsdb
from roadsign.detection import Detection, write_predictions
from roadsign.evaluate import evaluate_detections, metrics_at_confidence
from roadsign.hog_lda import CLAHESettings, HOGSettings, TrainingAugmentation, detect_hog_lda, train_hog_lda
from roadsign.visualize import save_milestone_figure, save_precision_recall, save_sample_detection


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate GTSDB HOG + LDA")
    parser.add_argument("--data-dir", type=Path, default=Path("data/gtsdb"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/hog_lda"))
    parser.add_argument("--split", choices=("dev", "eval"), default="dev",
                        help="dev holds out the last 20%% of TRAIN; eval trains on all TRAIN")
    parser.add_argument("--hard-negative-rounds", type=int, default=0,
                        help="Full-image hard-negative mining rounds; 10 is paper-inspired but slow")
    parser.add_argument("--augment-copies", type=int, default=0,
                        help="Extra jittered/brightness/blur copies per positive and negative training sample")
    parser.add_argument("--clahe", action="store_true",
                        help="Normalize full-image Lab lightness before training and detection")
    parser.add_argument("--clahe-clip-limit", type=float, default=2.0,
                        help="CLAHE contrast clipping limit; positive, default 2")
    parser.add_argument("--clahe-grid-size", type=int, default=8,
                        help="CLAHE tiles per axis, not pixels; default 8")
    parser.add_argument("--gradient-sigma", type=float, default=0.0,
                        help="Gaussian smoothing sigma before HOG derivatives, in resized HOG pixels; default 0")
    parser.add_argument("--hog-bins", type=int, default=9,
                        help="HOG orientation histogram bins; default 9")
    parser.add_argument("--hog-block-cells", type=int, default=2,
                        help="HOG block side length in cells; default 2")
    parser.add_argument("--hog-signed", action="store_true",
                        help="Use signed 0-360 degree orientations instead of unsigned 0-180")
    parser.add_argument("--hog-l2-hys-threshold", type=float, default=0.2,
                        help="L2-Hys histogram clipping threshold; default 0.2")
    parser.add_argument("--hog-block-sigma", type=float, default=2.5,
                        help="Spatial weighting sigma within HOG blocks; held at baseline 2.5")
    parser.add_argument("--stride", type=int, default=5,
                        help="Window stride in resized-image pixels; default 5, original baseline 10")
    parser.add_argument("--pyramid-scale", type=float, default=2**0.5,
                        help="Ratio between adjacent pyramid levels; must exceed 1")
    parser.add_argument("--pyramid-levels", type=int, default=6,
                        help="Number of pyramid levels; increase for finer scale steps")
    parser.add_argument("--image-upsample", type=float, default=1.0,
                        help="Initial image enlargement; 2 searches windows as small as 15 pixels")
    parser.add_argument("--score-threshold", type=float, default=0.0,
                        help="Raw LDA decision score (0 is decision boundary; NOT probability)")
    parser.add_argument("--iou", type=float, nargs="+", default=[0.5, 0.6])
    parser.add_argument("--nms-iou", type=float, default=0.30)
    parser.add_argument("--max-train-images", type=int,
                        help="Debug: use first N training images; results NOT a full model")
    parser.add_argument("--limit-eval", type=int,
                        help="Debug: evaluate first N images in the chosen split; mark results partial")
    parser.add_argument("--seed", type=int, default=2390)
    parser.add_argument("--save-all-detections", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if (args.hard_negative_rounds < 0 or args.augment_copies < 0 or args.stride <= 0 or
            not 0 < args.nms_iou <= 1 or
            any(not 0 <= t <= 1 for t in args.iou) or
            (args.limit_eval is not None and args.limit_eval < 1) or
            (args.max_train_images is not None and args.max_train_images < 1)):
        print("Invalid command arguments", file=sys.stderr)
        return 2

    try:
        # Exclude all evaluation images at the IMAGE level. With --split eval,
        # training uses all original TRAIN images; EVAL remains untouched.
        all_train = load_gtsdb(args.data_dir, "train")
        evaluation_set = load_gtsdb(args.data_dir, args.split)
        held_out = {record.filename for record in evaluation_set.records}
        training = tuple(r for r in all_train.records if r.filename not in held_out)
        if args.max_train_images:
            training = training[: args.max_train_images]
        if not training:
            raise DatasetError("No training images remain after holding out the evaluation set")
        evaluation = evaluation_set.records[: args.limit_eval] if args.limit_eval else evaluation_set.records
        ground_truth = tuple(a for record in evaluation for a in record.target_annotations)
        if not ground_truth:
            raise DatasetError("Evaluation images contain no prohibitory-sign GT. Choose a larger split.")
        settings = HOGSettings(
            window_stride=args.stride,
            pyramid_scale=args.pyramid_scale,
            pyramid_levels=args.pyramid_levels,
            image_upsample=args.image_upsample,
            score_threshold=args.score_threshold,
            nms_iou=args.nms_iou,
            gradient_sigma=args.gradient_sigma,
            bins=args.hog_bins,
            block_cells=args.hog_block_cells,
            signed_gradient=args.hog_signed,
            l2_hys_threshold=args.hog_l2_hys_threshold,
            block_weight_sigma=args.hog_block_sigma,
        )
        contrast = CLAHESettings(
            enabled=args.clahe, clip_limit=args.clahe_clip_limit,
            tile_grid_size=args.clahe_grid_size,
        )
        print(f"Training on {len(training)} images; {args.split} evaluation on {len(evaluation)} images", flush=True)
        model, train_info = train_hog_lda(
            training, settings=settings, seed=args.seed,
            hard_negative_rounds=args.hard_negative_rounds,
            augmentation=TrainingAugmentation(copies=args.augment_copies),
            contrast=contrast,
        )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        model.save(args.output_dir / "hog_lda_model.npz")

        detections: list[Detection] = []
        for idx, record in enumerate(evaluation, start=1):
            image = cv2.imread(str(record.path), cv2.IMREAD_COLOR)
            if image is None:
                raise DatasetError(f"Could not read evaluation image {record.path}")
            detections.extend(detect_hog_lda(image, record.filename, model, settings, contrast))
            if idx % 10 == 0 or idx == len(evaluation):
                print(f"Evaluated {idx}/{len(evaluation)} images", flush=True)
    except (DatasetError, ValueError, RuntimeError) as exc:
        print(f"HOG+LDA error: {exc}", file=sys.stderr)
        return 2

    results = [evaluate_detections(detections, ground_truth, t) for t in dict.fromkeys(args.iou)]
    metrics = {
        "method": "HOG+LDA", "mode": "sliding",
        "description": "Paper-inspired HOG+LDA sliding-window detector",
        "evaluated_split": args.split,
        "evaluation_label": (
            "GTSDB HELD-OUT DEVELOPMENT; conventional AP" if args.split == "dev"
            else "GTSDB ORIGINAL EVALUATION; locally supplied annotations; conventional AP"
        ),
        "official_gtsdb_scoring": False,
        "training": train_info,
        "preprocessing": {
            "method": "clahe_lab_lightness" if contrast.enabled else "none",
            "clahe": asdict(contrast),
            "stage": "full_original_image_before_training_crops_or_detection_pyramid",
        },
        "training_first_image": training[0].filename,
        "training_last_image": training[-1].filename,
        "evaluation_first_image": evaluation[0].filename,
        "evaluation_last_image": evaluation[-1].filename,
        "evaluation_image_count": len(evaluation),
        "partial_debug_run": bool(args.limit_eval or args.max_train_images),
        "ground_truth_count": len(ground_truth),
        "detection_count": len(detections),
        "hog": {
            "window": settings.window, "cell": settings.cell,
            "block_cells": settings.block_cells, "bins": settings.bins,
            "signed_gradient": settings.signed_gradient,
            "l2_hys_threshold": settings.l2_hys_threshold,
            "block_weight_sigma": settings.block_weight_sigma,
            "descriptor_size": train_info["hog_descriptor_size"],
            "pyramid_scale": settings.pyramid_scale,
            "pyramid_levels": settings.pyramid_levels,
            "image_upsample": settings.image_upsample,
            "pyramid_scales": [
                round(settings.pyramid_scale**i / settings.image_upsample, 5)
                for i in range(settings.pyramid_levels)
            ],
            "stride": settings.window_stride,
            "gradient_operator": "opencv_centered_difference",
            "gradient_sigma": settings.gradient_sigma,
            "gradient_smoothing_stage": "resized_HOG_input_before_derivatives",
        },
        "score_definition": "raw binary LDA discriminant: higher means more sign-like, NOT calibrated probability",
        "score_threshold": args.score_threshold,
        "nms_iou": args.nms_iou,
        "ap_protocol": "conventional all-points interpolated AP, not official GTSDB matching",
        "results": {
            f"{r.iou_threshold:.2f}": {
                "average_precision": r.average_precision,
                "operating_point": metrics_at_confidence(r, args.score_threshold),
            }
            for r in results
        },
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    write_predictions(args.output_dir / "predictions.csv", detections)

    # Select the illustration from the evaluation split only.
    visible = [d for d in detections if d.confidence >= args.score_threshold]
    sample = next(
        (r for r in evaluation if r.target_annotations and any(d.filename == r.filename for d in visible)),
        next((r for r in evaluation if r.target_annotations), evaluation[0]),
    )
    image = cv2.imread(str(sample.path), cv2.IMREAD_COLOR)
    if image is None:
        print(f"Could not read sample image {sample.path}", file=sys.stderr)
        return 2
    shown = [d for d in visible if d.filename == sample.filename]
    save_sample_detection(image, sample.target_annotations, shown, sample.filename,
                          args.output_dir / "sample_detection.png")
    save_precision_recall(results, args.output_dir / "precision_recall.png")
    save_milestone_figure(image, sample.target_annotations, shown, sample.filename, results,
                          args.output_dir / "milestone_figure.png")
    if args.save_all_detections:
        folder = args.output_dir / "sample_detections"
        folder.mkdir(parents=True, exist_ok=True)
        for record in evaluation:
            source = cv2.imread(str(record.path), cv2.IMREAD_COLOR)
            if source is None:
                print(f"Could not read evaluation image {record.path}", file=sys.stderr)
                return 2
            save_sample_detection(source, record.target_annotations,
                                  [d for d in visible if d.filename == record.filename],
                                  record.filename, folder / f"{record.path.stem}.png")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
