# ECE 2390 Road Sign Detection

HOG + Linear Discriminant Analysis (LDA) prohibitory road-sign detection on
GTSDB, by William Sandoval Casas and John Ferguson, University of Pittsburgh.
The project uses one full-image sliding-window pipeline. Color segmentation
is no longer part of training, detection, or hard-negative mining.

## Setup

Python 3.11 or newer and [uv](https://docs.astral.sh/uv/) are required.

```bash
uv sync
uv run pytest
```

Runtime dependencies are NumPy, OpenCV (headless), Matplotlib, and scikit-learn;
pytest is the development dependency. `uv.lock` fixes the resolved environment.
OpenCV is constrained to version 4 because the tested OpenCV 5 package lacks
`cv2.HOGDescriptor`.

## Dataset and splits

Download GTSDB from the [authors' distribution page](https://github.com/houbensebastian/GermanTrafficSignBenchmarks#GTSDB--german-traffic-sign-detection-benchmark).
Images and annotations are local inputs and are ignored by Git. The loader
searches for `gt.txt` under `--data-dir` and reads the images next to that file:

```text
data/gtsdb/
├── gt.txt
├── 00000.ppm
├── ...
└── 00599.ppm
```

A nested directory containing both images and annotations also works. Keep
original images and annotations intact. For the full 900-image release, the
loader treats `00000.ppm`–`00599.ppm` as training and
`00600.ppm`–`00899.ppm` as evaluation. A separately distributed test archive may
restart filenames at zero; do not mix it into this layout or infer its split
from those filenames without an explicit adapter.

- `--split dev` (default): train on the first 80% of available original training
  images in filename order and evaluate on the last 20%. With all 600 training
  images this is 480 training images and 120 development images (`00480`–`00599`).
- `--split eval`: train on all available original training images and evaluate
  on the original evaluation images. The full release gives 600/300. This
  requires annotations referencing the evaluation images; missing evaluation
  annotations cause an error rather than an AP result.

Choose parameters on development data, then freeze them before evaluating the
300-image set. The development split is defined before any debug image limits,
and evaluation images are excluded from all learning and mining.

```bash
uv run python scripts/inspect_dataset.py --data-dir data/gtsdb --split dev
```

The loader converts inclusive annotation coordinates to half-open internal
boxes `(x1, y1, x2, y2)`. The [corrected prohibitory class IDs](https://github.com/houbensebastian/GermanTrafficSignBenchmarks#sign-categories)
are `0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 15, 16`.

## Method and code

- `src/roadsign/hog_lda.py`: HOG extraction, shrinkage LDA, sliding windows,
  nonmaximum suppression (NMS), and optional hard-negative mining.
- `scripts/run_hog_lda.py`: the single training/evaluation command.
- `src/roadsign/detection.py`: shared prediction type and CSV export. Dataset
  loading, evaluation, and plotting remain separate reusable modules.

Training positives are annotated prohibitory crops. Initial negatives are
other sign classes and randomly sampled backgrounds with target IoU below
0.10; an equal number of negatives and positives is sampled with a fixed seed.
Optional mining searches only training images for high-scoring false windows
and refits LDA after each round.

Defaults: 30×30 windows; 5×5-pixel cells; 2×2-cell blocks; 9 unsigned orientation
bins; 900 features; six pyramid levels separated by sqrt(2); 10-pixel stride
in each resized image. Raw LDA scores at or above zero are retained, then NMS
uses IoU 0.30, a top-600 candidate pool, and at most 100 detections per image.
LDA scores are ranking values, not calibrated probabilities.

This is an independent implementation inspired by [Houben et al. (2013)](https://doi.org/10.1109/IJCNN.2013.6706807),
not the authors' code. OpenCV HOG, shrinkage LDA, stride, NMS, and the default
zero mining rounds can differ from the published implementation. No numerical
reproduction of its 70.33% prohibitory result is claimed.

## Run HOG+LDA

```bash
uv run python scripts/run_hog_lda.py \
  --data-dir data/gtsdb --split dev \
  --output-dir outputs/hog_lda --save-all-detections
```

For a quick pipeline check, add `--max-train-images 50 --limit-eval 10`.
These limits mark the result as a partial debug run. To mine hard negatives,
start with `--hard-negative-rounds 1`; full-image mining is expensive. The paper
describes ten training iterations; this flag counts additional mining/refit
rounds after the initial fit, so record that convention when comparing runs.
A denser scan uses `--stride 5`.
After fixing settings on development data, use `--split eval` with the
annotated full release and a distinct output directory for the final run.

Outputs: `hog_lda_model.npz`, `metrics.json`, `predictions.csv`,
`sample_detection.png`, `precision_recall.png`, and `milestone_figure.png`.
`--save-all-detections` also writes `sample_detections/`. Metrics record the
split, training/evaluation filename ranges, counts, settings, mining rounds,
and AP/operating precision/recall at IoU 0.50 and 0.60 by default.

## Evaluation

Predictions are ranked by score and greedily matched one-to-one to unmatched
target boxes in the same image. Tied scores form one precision–recall point.
AP is the all-points interpolated area under the precision–recall envelope.
`--iou` selects the box matching thresholds; it is separate from the LDA
`--score-threshold` used to retain predictions.

The default score cutoff of zero filters windows **before AP is computed**;
it can therefore truncate the recall curve. Lowering it can recover lower-ranked
true detections, but cannot fix a missing window or poor classifier ordering.
NMS and candidate/detection caps also limit the predictions being evaluated.
All metrics use conventional AP, not the official GTSDB matching procedure.

## Milestone report

`reports/milestone.tex` contains the supplied November 13 progress report:
reported AP 0.408 at IoU 0.50 and 0.60 and recall approximately 0.41 on a
reported 300-image evaluation. These are teammate-reported historical results,
not results regenerated by this consolidation.

The caption names `00480.ppm`, which belongs to TRAIN under the current loader,
while the report describes evaluation on 300 images. Verify the original run's
split, image naming, and figure before using it as an evaluation-set example.
Identical AP at two IoUs alone does not establish the cause of missed detections.

Place the **original matching HOG+LDA figure** at
`reports/milestone_figure.png`, then compile:

```bash
cd reports
pdflatex -halt-on-error milestone.tex
pdflatex -halt-on-error milestone.tex
```

Without that figure, the report displays an explicit missing-figure notice.
Existing files directly under `outputs/` are from an older color-detector run
and are preserved as local history; they do not substantiate the 0.408 result
and are not automatically included in this report. New runs go to
`outputs/hog_lda/` by default. Retrain models after this pipeline change.

## Experiments to improve AP

These are hypotheses to test, not measured improvements. First record a
repeatable development baseline. Change one factor at a time and track
AP@0.50, AP@0.60, maximum recall, false positives per image, and runtime.
Reserve the 300-image evaluation set for the final comparison.

| Priority | Experiment | Reason and measurement |
| --- | --- | --- |
| 1 | Diagnose missed ground truth by sign size and pipeline stage. | Measure best window IoU before scoring, recall after score filtering, and recall after NMS. This separates coverage, classification, and suppression failures. |
| 2 | Reduce stride from 10 to 5; test finer scale steps and an upsampled image level separately. | Current windows span nominal side lengths of about 30–170 pixels. A centered 30×30 box around a 16×16 sign has IoU at most 0.284. Smaller signs need smaller effective windows; coarse location and scale grids can also miss larger signs. Finer scale steps must retain the original size range by adding levels. |
| 3 | Lower the retained-score cutoff below zero. | Sweep cutoffs based on training/development score ranges, retaining a sufficiently complete ranked list. Measure how much recall was discarded; changing a display threshold alone does not improve AP. |
| 4 | Try 0, 1, 3, then 10 hard-negative rounds. | The published HOG+LDA baseline uses iterative mining. Inspect whether repeated false positives are reduced without sacrificing recall. Mine only training images. |
| 5 | Check crop-versus-dense feature consistency; augment training crops. | Training and mined crops currently resize independently, while detection computes HOG on the pyramid image. Audit border context/resampling, then try small translations, scale/context jitter, mild blur, and brightness changes. Avoid mirrored digit signs. |
| 6 | Compare no equalization, gamma correction, and CLAHE. | Apply each preprocessing choice consistently to training, mining, and detection, and retrain. Check dim/low-contrast signs separately; contrast enhancement can also amplify background texture. |
| 7 | Tune NMS and candidate caps. | Compare NMS IoU 0.30/0.40/0.50 and larger caps; count true signs lost to suppression or truncation. |
| 8 | Tune LDA regularization and negative sampling. | Compare automatic shrinkage with fixed shrinkage values and balanced versus larger negative sets. Judge ranked AP as well as recall at the chosen score cutoff. |

Recommended order: coverage diagnosis → stride/scale coverage → score cutoff →
mining → illumination and augmentation. [Dalal and Triggs (2005)](https://sites.cc.gatech.edu/classes/AY2016/cs4476_fall/proj5/papers/dalal_triggs_cvpr_2005.pdf)
found block normalization important and only modest benefits from gamma/color
normalization in pedestrian experiments; equalization is worth testing here,
but is not an established cure for the reported recall limit.

## Tests

`uv run pytest` covers dataset validation and splits, HOG dimensions and LDA
scoring/model serialization, dense window geometry, hard-negative mining,
NMS, AP matching, direct/module CLI invocation, and synthetic end-to-end
artifacts. Synthetic checks are not GTSDB performance measurements.
