# Team 11 — Road-Sign Detection

William Sandoval Casas and John Ferguson · ECE 2390

## Setup

Use [uv](https://docs.astral.sh/uv/) to set up **Python 3.12.12**:

```bash
uv venv --python 3.12.12
source .venv/bin/activate
uv pip install -r requirements.txt
```

## Data

Download **FullIJCNN2013.zip** from the [official GTSDB archive](https://sid.erda.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/published-archive.html).
Extract the 900 images and their `gt.txt` together into `data/gtsdb/FullIJCNN2013/`.
Data and pretrained models are not included.

## Run

```bash
python scripts/run_hog_lda.py --data-dir data/gtsdb/FullIJCNN2013
```

This trains with seed **2390**, evaluates the 300 evaluation images, and
regenerates the report figures. Allow about 2–4 minutes.
Outputs are in `outputs/report/`: metrics, predictions, a trained model, and figures.
The precision–recall graph is `figures/precision_recall.pdf`.
Use `--output-dir PATH` to save elsewhere; rerunning overwrites generated outputs.

Expected: **73.49% AP@0.50**, **63.27% AP@0.60**; **148/161** targets found and
**1,078 false positives** at IoU 0.50. The initial **23.05% / 15.43%** comparison is a
historical result; this command does not reproduce it.

These use conventional AP, which differs from official GTSDB scoring.
The evaluation set was inspected repeatedly during development.
See the report for the method, limitations, and references.
Editable report sources are supplied separately in `Team11_LaTeX.zip`.
