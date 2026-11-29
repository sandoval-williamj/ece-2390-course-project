"""Synthetic integration checks; these do not measure GTSDB performance."""
from __future__ import annotations

import csv
import json
import sys
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

import roadsign.hog_lda as hog_lda
import scripts.run_hog_lda as runner


@pytest.mark.parametrize("split", ["dev", "eval"])
@pytest.mark.parametrize("representation_args, dimension", [
    ([], 900), (["--hog-bins", "6"], 600),
    (["--hog-block-cells", "3"], 1296), (["--hog-signed"], 900),
])
def test_pipeline_writes_outputs_without_training_on_evaluation(
    tmp_path: Path, monkeypatch, split: str, representation_args: list[str], dimension: int,
) -> None:
    indices = list(range(10)) + ([600, 601] if split == "eval" else [])
    positive_indices = {0, 1, 2, 3, 5, 8, 9, 600, 601}
    for index in indices:
        rng = np.random.default_rng(index)
        image = rng.integers(0, 30, (80, 90, 3), dtype=np.uint8)
        if index in positive_indices:
            # Achromatic signs ensure no color proposal is required.
            cv2.circle(image, (45, 40), 14, (230, 230, 230), 4)
        assert cv2.imwrite(str(tmp_path / f"{index:05d}.ppm"), image)
    rows = [f"{index:05d}.ppm;30;25;60;55;1" for index in indices if index in positive_indices]
    (tmp_path / "gt.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")

    training_seen = []
    mining_seen = []
    augmentation_seen = []
    original_train = runner.train_hog_lda
    original_mine = hog_lda.mine_hard_negatives
    original_augment = hog_lda._augment_training_samples

    def capture_training(records, **kwargs):
        training_seen.extend(r.filename for r in records)
        return original_train(records, **kwargs)

    def capture_mining(records, *args, **kwargs):
        mining_seen.extend(r.filename for r in records)
        return original_mine(records, *args, **kwargs)

    def capture_augmentation(positives, negatives, *args, **kwargs):
        augmentation_seen.extend(record.filename for record, _ in positives + negatives)
        return original_augment(positives, negatives, *args, **kwargs)

    monkeypatch.setattr(runner, "train_hog_lda", capture_training)
    monkeypatch.setattr(hog_lda, "mine_hard_negatives", capture_mining)
    monkeypatch.setattr(hog_lda, "_augment_training_samples", capture_augmentation)
    output = tmp_path / "out"
    argv = [
        "run_hog_lda.py", "--data-dir", str(tmp_path),
        "--split", split, "--output-dir", str(output),
        "--score-threshold", "-100000", "--save-all-detections",
        "--hard-negative-rounds", "1",
    ]
    argv.extend(representation_args)
    if split == "dev":
        argv.extend(["--max-train-images", "7", "--augment-copies", "1", "--clahe", "--gradient-sigma", "0.5"])
    monkeypatch.setattr(sys, "argv", argv)
    assert runner.main() == 0

    assert {p.name for p in output.iterdir()} == {
        "hog_lda_model.npz", "metrics.json", "predictions.csv",
        "sample_detection.png", "precision_recall.png", "milestone_figure.png",
        "sample_detections",
    }
    metrics = json.loads((output / "metrics.json").read_text())
    assert metrics["mode"] == "sliding"
    assert metrics["hog"]["stride"] == 5
    assert metrics["hog"]["descriptor_size"] == dimension
    assert metrics["training"]["hog_descriptor_size"] == dimension
    assert metrics["hog"]["block_weight_sigma"] == 2.5
    with np.load(output / "hog_lda_model.npz") as model:
        assert model["weights"].size == dimension
    assert metrics["hog"]["gradient_sigma"] == (0.5 if split == "dev" else 0.0)
    assert metrics["training"]["gradient_sigma"] == metrics["hog"]["gradient_sigma"]
    assert metrics["preprocessing"]["clahe"]["enabled"] is (split == "dev")
    assert metrics["training"]["contrast_normalization"] == metrics["preprocessing"]["clahe"]
    assert metrics["preprocessing"]["method"] == ("clahe_lab_lightness" if split == "dev" else "none")
    assert metrics["evaluated_split"] == split
    assert metrics["official_gtsdb_scoring"] is False
    assert metrics["partial_debug_run"] is (split == "dev")
    assert metrics["evaluation_image_count"] == 2
    assert metrics["training"]["positives"] >= 1
    assert metrics["training"]["mining_mode"] == "sliding"
    assert len(metrics["training"]["hard_negative_round_sizes"]) == 1
    assert metrics["training"]["hard_negative_round_sizes"][0] > 0
    expected_training = [f"{i:05d}.ppm" for i in range(7 if split == "dev" else 10)]
    expected_evaluation = {"00008.ppm", "00009.ppm"} if split == "dev" else {"00600.ppm", "00601.ppm"}
    assert training_seen == expected_training
    assert mining_seen == expected_training
    assert not set(training_seen) & expected_evaluation
    assert set(augmentation_seen) <= set(expected_training)
    assert not set(augmentation_seen) & expected_evaluation
    assert metrics["training"]["augmentation"]["copies"] == (1 if split == "dev" else 0)
    assert bool(augmentation_seen) is (split == "dev")
    assert metrics["training_last_image"] == expected_training[-1]
    assert metrics["evaluation_first_image"] == min(expected_evaluation)
    assert {p.stem + ".ppm" for p in (output / "sample_detections").iterdir()} == expected_evaluation
    with (output / "predictions.csv").open(newline="") as handle:
        predictions = list(csv.DictReader(handle))
    assert predictions
    assert {row["filename"] for row in predictions} <= expected_evaluation
    assert set(metrics["results"]) == {"0.50", "0.60"}
    assert all(0 <= value["average_precision"] <= 1 for value in metrics["results"].values())


def test_eval_requires_evaluation_annotations(tmp_path: Path, monkeypatch, capsys) -> None:
    image = np.zeros((40, 40, 3), dtype=np.uint8)
    assert cv2.imwrite(str(tmp_path / "00000.ppm"), image)
    (tmp_path / "gt.txt").write_text("00000.ppm;5;5;34;34;1\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        "run_hog_lda.py", "--data-dir", str(tmp_path), "--split", "eval",
        "--output-dir", str(tmp_path / "out"),
    ])
    assert runner.main() == 2
    assert "no evaluation-image annotations" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_clipping_cli_runs_each_model_in_a_fresh_process(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    rows = []
    for index in range(5):
        image = np.random.default_rng(index).integers(0, 30, (60, 70, 3), dtype=np.uint8)
        cv2.circle(image, (30, 30), 12, (220, 220, 220), 3)
        assert cv2.imwrite(str(tmp_path / f"{index:05d}.ppm"), image)
        rows.append(f"{index:05d}.ppm;15;15;44;44;1")
    (tmp_path / "gt.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
    weights = []
    for threshold in [0.1, 0.2, 0.3]:
        output = tmp_path / str(threshold)
        result = subprocess.run([
            sys.executable, "scripts/run_hog_lda.py", "--data-dir", str(tmp_path),
            "--output-dir", str(output), "--hog-l2-hys-threshold", str(threshold),
        ], cwd=root, capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
        metrics = json.loads((output / "metrics.json").read_text())
        assert metrics["hog"]["l2_hys_threshold"] == threshold
        with np.load(output / "hog_lda_model.npz") as model:
            weights.append(model["weights"].copy())
    assert not np.array_equal(weights[0], weights[1])
    assert not np.array_equal(weights[1], weights[2])
