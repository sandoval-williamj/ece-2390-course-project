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
bins; 900 features; six pyramid levels separated by sqrt(2); 5-pixel stride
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
The default stride is now 5; use `--stride 10` for the original coarse baseline.
After fixing settings on development data, use `--split eval` with the
annotated full release and a distinct output directory for the final run.

Contrast normalization is optional and disabled by default:

```bash
uv run python scripts/run_hog_lda.py \
  --data-dir data/gtsdb --split dev --clahe \
  --clahe-clip-limit 2 --clahe-grid-size 8 \
  --augment-copies 0 --hard-negative-rounds 0 \
  --output-dir outputs/hog_lda_clahe
```

[CLAHE](https://docs.opencv.org/4.x/d5/daf/tutorial_py_histogram_equalization.html)
adapts histogram equalization to local image tiles and limits contrast
amplification. The pipeline converts the full original BGR image to Lab,
applies CLAHE to the lightness channel, and converts back to BGR. It then
extracts training crops or constructs the detection pyramid. This avoids
equalizing each crop independently with a different context. The same policy
also applies to optional augmentation and mining, without double normalization.
The grid is **8 by 8 tiles**, not 8 by 8 pixels; clip limits 2 and 4 are tested
as separate variants. HOG+LDA remains the detector, with no color segmentation.

CLAHE requires retraining; use the same settings when loading a trained model
for inference. Metrics record the method, full-frame processing stage, clip
limit, and tile grid. Source images and annotations are unchanged. Detection
illustrations retain the original image background; experiment previews show
the normalized input separately. Without `--clahe`, preprocessing is an exact
identity and the previous baseline remains available.

Gradient smoothing is also optional:

```bash
uv run python scripts/run_hog_lda.py \
  --data-dir data/gtsdb --split dev --clahe \
  --gradient-sigma 0.5 --augment-copies 0 --hard-negative-rounds 0 \
  --output-dir outputs/hog_lda_gradient
```

`--gradient-sigma` controls Gaussian smoothing immediately before OpenCV HOG's
central-difference derivatives. The default 0 is an exact bypass; experiments
use 0.5 and 1.0 pixels. Sigma is measured in **resized HOG input pixels**:
training crops are resized first, and each detection pyramid level is resized
first. Both then use the same smoothing, with an automatically sized Gaussian
kernel and reflected borders (`BORDER_REFLECT_101`). Optional augmentation and
mining use the same fixed gradient smoothing policy. Retrain LDA when changing it.

This tests gradient scale, not Sobel/Scharr operator replacement. In the
installed OpenCV 4.14 build, changing `derivAperture` among 1, 3, and 5 produced
identical descriptors; its [HOG gradient implementation](https://github.com/opencv/opencv/blob/4.x/modules/objdetect/src/hog.cpp)
uses central differences. The experiment changes actual HOG input pixels while
retaining OpenCV's histogram accumulation, binning, and block normalization.
Training metrics and HOG metadata record sigma and its processing stage.

HOG representation can be varied one parameter at a time:

```bash
uv run python scripts/run_hog_lda.py \
  --data-dir data/gtsdb --split dev --clahe \
  --hog-bins 6 --output-dir outputs/hog_lda_bins6
```

Representation flags are `--hog-bins` (default 9), `--hog-block-cells`
(default 2), `--hog-signed` (default unsigned), and `--hog-l2-hys-threshold`
(default 0.2). The L2-Hys threshold is separate from CLAHE's clip limit.
Models must be retrained for each representation and loaded with matching settings.
Descriptor length is calculated dynamically and recorded with the model metrics.

The independent candidate sets are bins 6/9/12, blocks 2x2/3x3 cells,
unsigned/signed orientations, and L2-Hys clipping 0.1/0.2/0.3. Every case uses
the same 30x30 window, 5x5 cells and block stride, stride-5 scan, CLAHE clip 2,
and no augmentation, extra gradient smoothing, or mining. Signed mode keeps
9 bins but covers 360 rather than 180 degrees, changing the angular bin width
as part of that representation choice. Winners from different groups are not
combined during these comparisons.

`--hog-block-sigma 2.5` fixes the Gaussian spatial weighting within each HOG
block at the baseline value. This is different from input-image smoothing
(`--gradient-sigma`, still zero). OpenCV's automatic block weighting would
change to 3.75 for 3x3-cell blocks; pinning it to 2.5 isolates block size.
The explicit baseline descriptor is bit-for-bit identical to the old defaults.

Run different L2-Hys thresholds in **fresh Python processes**. The installed
OpenCV SIMD implementation caches the first threshold within a process;
reconstructing HOG objects there can leave subsequent thresholds ineffective.
The experiment runner starts a fresh CLI process for every candidate, and
regression checks verify distinct actual features in fresh processes.
Baseline-only refits verify that the new explicit parameters reproduce the
previous CLAHE model before any variants are scored.

Training augmentation is optional and disabled by default:

```bash
uv run python scripts/run_hog_lda.py \
  --data-dir data/gtsdb --split dev --augment-copies 2 \
  --output-dir outputs/hog_lda_augmented
```

`--augment-copies N` adds up to N transformed examples for each original
positive and selected negative training sample, retaining all originals.
Transforms use real-image crop translations up to 8% of box dimensions,
uniform scale changes up to 10%, brightness gains from 0.8 to 1.2, and a
3x3 Gaussian blur with sigma sampled from 0 to 0.6 after resizing.
No flips or rotations are applied. Positive crops retain IoU at least 0.70
with their source annotation; augmented negatives must have IoU below 0.10
with every prohibitory annotation in the training image. Unsafe negative
copies are skipped and actual added counts are recorded in training metrics.

Augmentation uses separate per-sample random streams: the original training
samples and random negative selection are unchanged, runs are reproducible,
and the first two copies are identical in two-copy and four-copy experiments.
Only training images are used; images and annotations on disk, development
images, and evaluation images are not modified. Detection preprocessing and
HOG/LDA settings are unchanged. `metrics.json` records the full augmentation
policy, seed, original sample counts, and added sample counts.

To test denser coverage including smaller signs, use:

```bash
uv run python scripts/run_hog_lda.py \
  --data-dir data/gtsdb --split dev \
  --stride 5 --pyramid-scale 1.2 --pyramid-levels 15 --image-upsample 2 \
  --output-dir outputs/hog_lda_coverage
```

This configuration searches nominal window side lengths of 15–193 pixels,
compared with the default pyramid's 30–170 pixels. Upsampling uses linear interpolation;
downsampling uses area interpolation. Boxes map back to the original image
using the actual resized dimensions. More levels preserve the large-sign range
when using a finer pyramid step. The denser search costs more time and memory;
these flags do not change HOG descriptor geometry, LDA fitting, score cutoff, or NMS.
The broader pyramid remains optional; stride 5 with the original pyramid gave
better development AP than this upsampled configuration.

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

## Window coverage experiment (November 29)

Reducing stride from 10 to 5 with the original six-level sqrt(2) pyramid
improved development AP, so stride 5 is now the default. The same fixed setting
was then evaluated on the 300-image evaluation split:

| Split | Stride | AP@0.50 | AP@0.60 | Recall@0.50 at score 0 |
| --- | ---: | ---: | ---: | ---: |
| Development (480 train / 120 dev) | 10 | 16.46% | 13.22% | 46.94% |
| Development (480 train / 120 dev) | 5 | 39.47% | 33.38% | 81.63% |
| Evaluation (600 train / 300 eval) | 10 | 23.05% | 15.43% | 58.39% |
| Evaluation (600 train / 300 eval) | 5 | 51.00% | 43.47% | 91.30% |

The saved LDA weights and bias match the baseline exactly on both splits.
HOG geometry, training examples/seed, zero mining rounds, score cutoff, NMS,
and detection caps were unchanged. The new box mapping uses actual resized
dimensions to account for integer rounding. More candidates also increased
false positives at score zero: 2,183 to 7,555 on evaluation at IoU 0.50.
The improved ranked AP does not mean the score-zero operating point is precise.

A broader configuration (stride 5, 2x upsampling, 15 levels at scale step 1.2)
raised development recall to 93.88% but reduced AP to 11.33% / 8.06%.
On evaluation it reached AP 21.42% / 18.98%, below the stride-only configuration.
It remains an optional experiment, not the selected default.

Baseline artifacts are under `outputs/hog_lda_reproduction_2026-11-29/`;
coverage artifacts are under `outputs/window_coverage_2026-11-29/`.
The selected runs are `stride_only_dev/` and `stride_only_eval/`, with metrics,
models, predictions, figures, commands, logs, and model equality checks.
The parent `comparison.json` contains all six measured runs and AP differences.
The parent `source_snapshot/` preserves the exact experiment implementation
before promoting stride 5 to the default. Output directories are ignored by Git.

## Training augmentation experiment (November 29)

We tested two and four additional training copies using the policy above,
with stride 5 and all inference, LDA solver, and mining settings unchanged.
The original examples and selected negatives were retained. Zero-augmentation
refits matched the saved development and evaluation baseline models exactly.

| Split | Additional copies | AP@0.50 | AP@0.60 |
| --- | ---: | ---: | ---: |
| Development | 0 | 39.47% | 33.38% |
| Development | 2 | 42.18% | 31.64% |
| Development | 4 | 35.32% | 22.05% |
| Evaluation | 0 | 51.00% | 43.47% |
| Evaluation | 2 | 49.71% | 43.60% |

Two copies were selected by the highest mean development AP across IoU 0.50
and 0.60, then evaluated without further changes. On evaluation, recall at
IoU 0.50 rose from 91.30% to 94.41%, but false positives at score zero rose
from 7,555 to 24,818. Mean evaluation AP decreased. Augmentation therefore
remains **disabled by default**; this combined policy is not a demonstrated
overall improvement. These runs do not isolate individual transform effects.

Artifacts are under `outputs/training_augmentation_2026-11-29/`: development
runs `dev_copies_2/` and `dev_copies_4/`, and the selected `eval_copies_2/` run.
`comparison.json` records measured differences and controls; `run_manifest.json`
records commands, selection policy, dependency versions, source/data checksums,
and timings. `source_snapshot/` preserves the implementation used for the runs.
All outputs remain local and are ignored by Git.

## CLAHE experiment (November 29)

We retrained HOG+LDA with full-frame Lab-lightness CLAHE, using an 8x8 tile
grid and clip limits 2 and 4. Stride remained 5; augmentation and mining were
off. Both disabled-CLAHE control refits matched the saved baseline models
exactly. Training image counts, crop sampling, HOG geometry, pyramid, score
cutoff, NMS, and candidate caps were unchanged.

| Split | Normalization | AP@0.50 | AP@0.60 |
| --- | --- | ---: | ---: |
| Development | None | 39.47% | 33.38% |
| Development | CLAHE, clip 2 | 49.19% | 38.26% |
| Development | CLAHE, clip 4 | 42.82% | 36.68% |
| Evaluation | None | 51.00% | 43.47% |
| Evaluation | CLAHE, clip 2 | 58.28% | 49.42% |

Clip limit 2 had the highest mean development AP across IoU 0.50 and 0.60,
so it was evaluated without further changes. Evaluation AP increased by
7.28 and 5.95 percentage points. At IoU 0.50 and score zero, true positives
remained 147/161 (91.30% recall), while false positives fell from 7,555 to
5,671. The score-zero operating point still has low precision despite the
improved ranked AP. These repeated evaluation runs are exploratory comparisons
using conventional AP, not official GTSDB scoring.

Use `--clahe --clahe-clip-limit 2 --clahe-grid-size 8` for the selected method;
the clip limit and grid are already those defaults when `--clahe` is supplied.
CLAHE remains opt-in so the unnormalized baseline is available. Retrain with
these settings before inference; do not apply CLAHE to a model trained without it.

Artifacts are under `outputs/clahe_2026-11-29/`: `dev_clip_2/`, `dev_clip_4/`,
and `eval_clip_2/` contain models, metrics, predictions, figures, and logs.
`comparison.json` records measured differences; `run_manifest.json` records
commands, selection policy, dependency versions, source/data checksums, and
timings. `source_snapshot/` preserves the experiment code.
`preprocessing_preview.png` shows original versus normalized development
image `00480.ppm`; detection illustrations use the original image background.
Source data and the historical milestone report are unchanged.

## Gradient-scale experiment (November 29)

We tested Gaussian smoothing at sigma 0.5 and 1.0 immediately before HOG's
central differences, using CLAHE clip 2, an 8x8 tile grid, and stride 5.
Augmentation and mining remained off. Each variant retrained LDA with the same
image splits, sample selection, HOG histogram settings, score cutoff, and NMS.
Sigma-zero control refits matched both saved CLAHE baseline models exactly.

| Split | Gradient smoothing sigma | AP@0.50 | AP@0.60 |
| --- | ---: | ---: | ---: |
| Development | 0 | 49.19% | 38.26% |
| Development | 0.5 | 34.93% | 29.83% |
| Development | 1.0 | 29.44% | 20.41% |
| Evaluation | 0 | 58.28% | 49.42% |
| Evaluation | 0.5 | 53.62% | 45.59% |

Among smoothed variants, sigma 0.5 had the highest mean development AP and was
evaluated without further changes. Evaluation AP fell by 4.65 and 3.83
percentage points. At IoU 0.50 and score zero, true positives rose from 147 to
149 (91.30% to 92.55% recall), but false positives increased from 5,671 to
7,634. Neither setting improved development AP, and the selected smoothed
variant did not improve evaluation AP. Extra gradient smoothing therefore
remains **off by default** (`--gradient-sigma 0`). The best tested configuration
continues to use CLAHE clip 2 and stride 5 without augmentation or mining.
This experiment does not establish results for Sobel/Scharr operator replacement.

Artifacts are under `outputs/gradient_smoothing_2026-11-29/`:
`dev_sigma_0p5/`, `dev_sigma_1p0/`, and `eval_sigma_0p5/` contain models,
metrics, predictions, figures, and logs. `comparison.json` records controls
and AP differences; `run_manifest.json` records commands, source/data checksums,
dependency versions, selection policy, and timings. `source_snapshot/` preserves
the implementation. `gradient_preview.png` shows the normalized 30x30 sign
crop from development image `00480.ppm` and gradient magnitudes for all three
sigmas on one shared magnitude scale. Source data and the historical report
are unchanged.

## Independent HOG representation experiments (November 29)

We varied one HOG parameter at a time around the CLAHE clip-2, stride-5
baseline. Window size, cell size, pyramid, gradient computation, LDA settings,
sampling seed, score cutoff, NMS, and candidate caps were held fixed.
Augmentation and mining stayed off. Gaussian spatial weighting inside each
block was fixed at sigma 2.5, including the larger-block variant, so changing
block size did not silently change that weighting too. Baseline refits
reproduced the saved development and evaluation models exactly.

| Development configuration (only named parameter changed) | Features | AP@0.50 | AP@0.60 |
| --- | ---: | ---: | ---: |
| Baseline: 9 bins, 2x2-cell blocks, unsigned, L2-Hys 0.2 | 900 | 49.19% | 38.26% |
| 6 bins | 600 | 11.74% | 9.64% |
| 12 bins | 1,200 | 41.91% | 29.25% |
| 3x3-cell blocks | 1,296 | 48.32% | 45.30% |
| Signed orientations, still 9 bins | 900 | 57.07% | 46.03% |
| L2-Hys clipping 0.1 | 900 | 22.04% | 18.84% |
| L2-Hys clipping 0.3 | 900 | 41.32% | 31.15% |

Each group's winner was selected using mean development AP across IoU 0.50
and 0.60, including the baseline as a candidate. Exact ties prefer the baseline.
Only the selected configuration in each group was evaluated; baseline winners
reuse the verified existing evaluation result. The two changed winners were
evaluated as separate models, not combined:

| Group | Development winner | Evaluation AP@0.50 | Evaluation AP@0.60 |
| --- | --- | ---: | ---: |
| Orientation bins | 9 (baseline) | 58.28% | 49.42% |
| Block size | 3x3 cells | 63.70% | 53.98% |
| Orientation sign | Signed | 62.09% | 56.69% |
| L2-Hys clipping | 0.2 (baseline) | 58.28% | 49.42% |

The block winner trades a small development AP@0.50 decrease for a larger
AP@0.60 increase; it wins by the declared mean-AP rule. Signed orientations
have the highest development mean AP among all tested single changes. On
evaluation at IoU 0.50 and score zero, signed mode retained the baseline's
147 true positives (91.30% recall) while reducing false positives from 5,671
to 3,391. Larger blocks produced 152 true positives (94.41% recall) and 7,638
false positives at the same raw cutoff. Larger blocks have the highest
evaluation AP@0.50; signed mode has the highest AP@0.60. Threshold-specific
counts must be interpreted with recall, not as a substitute for ranked AP.
At matched 80.12% evaluation recall (129/161 true positives), the baseline
had 202 false positives, larger blocks 233, and signed mode 259. The AP gains
therefore do not imply improvement at every precision-recall operating point.

Use `--clahe --hog-block-cells 3` to reproduce the larger-block configuration,
or `--clahe --hog-signed` for the independent signed-orientation configuration.
Other representation defaults are unchanged. No combined-winner model has
been trained or scored.

Artifacts are under `outputs/hog_representation_2026-11-29/`. `dev/` contains
all six non-baseline candidates; `eval/` contains the two changed winners.
`comparison.json` records every result, group winners, configurations, feature
dimensions, and descriptive false-positive counts at matched 80% recall.
`run_manifest.json` records the selection rule, commands, fresh-process feature
checks, baseline controls, source/data checksums, dependencies, and timings.
`source_snapshot/` preserves the implementation. Runs used two concurrent
workers, so timings are not isolated runtime benchmarks. All clipping trials
ran in separate Python processes to avoid OpenCV's cached-threshold behavior.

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
