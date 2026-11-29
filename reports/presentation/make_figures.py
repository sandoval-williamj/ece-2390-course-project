"""Regenerate presentation evidence from saved predictions; no model retraining."""
from pathlib import Path
import csv
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from roadsign.dataset import load_gtsdb
from roadsign.detection import Detection
from roadsign.evaluate import evaluate_detections, intersection_over_union

OUT = Path(__file__).parent / 'assets'
OUT.mkdir(exist_ok=True)
dataset = load_gtsdb(ROOT / 'data/gtsdb/FullIJCNN2013', 'eval')
records = {r.filename: r for r in dataset.records}
paths = {
    'Stride 10': 'hog_lda_reproduction_2026-11-29/eval',
    'Stride 5': 'window_coverage_2026-11-29/stride_only_eval',
    '+ CLAHE': 'clahe_2026-11-29/eval_clip_2',
    '+ Signed HOG': 'hog_representation_2026-11-29/eval/signed',
}
predictions = {}
plt.rcParams.update({'font.size': 20, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(figsize=(8, 4.5), layout='constrained')
for label, path in paths.items():
    with (ROOT / 'outputs' / path / 'predictions.csv').open() as handle:
        ds = [Detection(r['filename'], tuple(int(r[k]) for k in ['x1','y1','x2','y2']), float(r['confidence'])) for r in csv.DictReader(handle)]
    predictions[label] = ds
    result = evaluate_detections(ds, dataset.target_annotations, .5)
    expected = json.loads((ROOT / 'outputs' / path / 'metrics.json').read_text())['results']['0.50']['average_precision']
    assert abs(result.average_precision - expected) < 1e-7
    ax.step(result.recall, result.precision, where='post', lw=2, label=f'{label}: {expected:.1%}')
ax.set(xlabel='Recall', ylabel='Precision', xlim=(0, 1), ylim=(0, 1))
ax.grid(alpha=.18)
ax.legend(fontsize=16, loc='upper right')
fig.savefig(OUT / 'precision_recall.pdf')
plt.close(fig)

ds = predictions['+ Signed HOG']
result = evaluate_detections(ds, dataset.target_annotations, .5)
tp = [d for d, t in zip(result.matches.detections, result.matches.true_positive) if t]
fp = [d for d, f in zip(result.matches.detections, result.matches.false_positive) if f]

def scene(filename, output, region=None, selected=None):
    record = records[filename]
    image = cv2.cvtColor(cv2.imread(str(record.path)), cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots(figsize=(8, 4.7), layout='constrained')
    ax.imshow(image)
    for a in record.target_annotations:
        x,y,x2,y2 = a.bbox
        ax.add_patch(Rectangle((x,y),x2-x,y2-y,fill=False,edgecolor='#00d68f',lw=2.5))
    shown = selected if selected is not None else [d for d in ds if d.filename == filename]
    for d in shown:
        x,y,x2,y2 = d.bbox
        ax.add_patch(Rectangle((x,y),x2-x,y2-y,fill=False,edgecolor='#ff9c24',lw=2))
    if region:
        x,y,x2,y2=region
        ax.set(xlim=(x,x2),ylim=(y2,y))
    ax.axis('off')
    fig.savefig(OUT / output, dpi=180, bbox_inches='tight', pad_inches=.02)
    plt.close(fig)

scene('00839.ppm', 'success.png', (1080,260,1360,470), [tp[0]])
background_fp = next(d for d in fp if max((intersection_over_union(d.bbox, a.bbox) for a in records[d.filename].annotations), default=0) < .1)
scene(background_fp.filename, 'false_positive.png', (550,140,730,290), [background_fp])
scene('00720.ppm', 'failure_scene.png')
scene('00720.ppm', 'failure_crop.png', (697,389,797,489))
target = next(a for a in records['00720.ppm'].target_annotations if a.bbox==(737,429,757,449))
best = max((intersection_over_union(d.bbox,target.bbox) for d in ds if d.filename==target.filename),default=0)
(OUT / 'evidence.json').write_text(json.dumps({
    'success_image':'00839.ppm','success_prediction':tp[0].bbox,'success_score':tp[0].confidence,
    'false_positive_image':background_fp.filename,'false_positive_prediction':background_fp.bbox,'false_positive_score':background_fp.confidence,
    'failure_image':target.filename,'failure_box':target.bbox,'failure_best_retained_iou':best,
    'failure_max_possible_iou':400/900,
},indent=2)+'\n')
print((OUT / 'evidence.json').read_text())
