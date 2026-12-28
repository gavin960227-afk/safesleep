"""Run the original three models on the 50-photo test set and compare them with the labels.

    python test_set_50/evaluate.py          # from the project root; needs the photos in test_set_50/images/

Uses the same functions and thresholds as src/main.py. Writes results/per_image.csv,
results/summary.json and results/overlays/*.jpg (solid = model, thin white = label).
"""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--project", default=str(HERE.parent), help="the project root (has src/ and models/)")
ap.add_argument("--labels", default="labels.json")
ap.add_argument("--iou", type=float, default=0.5)
args = ap.parse_args()
PROJ = Path(args.project)
sys.path.insert(0, str(PROJ / "src"))
from main import classify_posture, crop, detections, weights  # noqa: E402  same code as the live app
from ultralytics import YOLO  # noqa: E402

data = json.loads((HERE / args.labels).read_text(encoding="utf-8"))
face_model = YOLO(weights("runs/detect/model/face_baby_det_v5/weights/best.pt"))
pillow_model = YOLO(weights("runs/detect/model/pillow/weights/best.pt"))
posture_model = YOLO(weights("runs/classify/model/posture_test_model/weights/best.pt"))
OLD = {"back": "safe", "side": "warning", "stomach": "dangerous", "face_covered": "dangerous"}  # assumption
CONF = {"face": 0.25, "baby": 0.25, "pillow": 0.30}  # main.py defaults
COLOR = {"face": (0, 220, 0), "baby": (255, 160, 0), "pillow": (0, 80, 255)}


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def match(pred, true):
    """Greedy, best confidence first. Returns correct, false alarms, missed, best IoU per label."""
    left, tp = list(true), 0
    for _, _, p in sorted(pred, key=lambda d: -d[1]):
        best = max(left, key=lambda t: iou(p, t), default=None)
        if best is not None and iou(p, best) >= args.iou:
            left.remove(best)
            tp += 1
    return tp, len(pred) - tp, len(left), [max((iou(p[2], t) for p in pred), default=0) for t in true]


out = HERE / "results"
(out / "overlays").mkdir(parents=True, exist_ok=True)
rows, count, conf_mat, loc = [], {}, {}, {}
for d in data:
    img = cv2.imread(str(HERE / "images" / d["file"]))
    h, w = img.shape[:2]
    found = detections(face_model(img, verbose=False)[0], CONF["face"])
    found += [("pillow", c, b) for n, c, b in detections(pillow_model(img, verbose=False)[0], CONF["pillow"]) if n == "pillow"]
    babies = [f for f in found if f[0] == "baby"]
    pic = crop(img, max(babies, key=lambda f: f[1])[2]) if babies else img
    posture, pconf = classify_posture(posture_model, pic, 0.60, img, 0.50)
    want = OLD[d["posture"]]
    groups = ["all", "normal" if d["kind"] == "normal" else "ir"]
    if d["kind"] != "normal":
        groups.append(d["kind"])
    row = {"file": d["file"], "kind": d["kind"], "label_checked": d["checked"]}
    for c in CONF:
        true = [(b[1] * w, b[2] * h, b[3] * w, b[4] * h) for b in d["boxes"] if b[0] == c]
        pred = [f for f in found if f[0] == c]
        tp, fp, fn, best = match(pred, true)
        for g in groups:
            k = count.setdefault(g, {}).setdefault(c, Counter())
            k.update(correct=tp, false_alarm=fp, missed=fn, labels=len(true),
                     img_with=bool(true), img_seen=bool(true and pred), img_without=not true, img_wrong=bool(pred and not true))
            loc.setdefault(g, {}).setdefault(c, []).extend(best)
        row |= {f"{c}_labels": len(true), f"{c}_found": len(pred), f"{c}_correct": tp, f"{c}_false_alarm": fp,
                f"{c}_missed": fn, f"{c}_top_conf": round(max((p[1] for p in pred), default=0), 2),
                f"{c}_best_iou": round(max(best, default=0), 2)}
        for x in true:
            cv2.rectangle(img, (int(x[0]), int(x[1])), (int(x[2]), int(x[3])), (255, 255, 255), 1)
        for _, cf, x in pred:
            cv2.rectangle(img, (int(x[0]), int(x[1])), (int(x[2]), int(x[3])), COLOR[c], 3)
            cv2.putText(img, f"{c} {cf:.2f}", (int(x[0]) + 4, int(x[1]) + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR[c], 2)
    for g in groups:
        conf_mat.setdefault(g, {}).setdefault(want, Counter())[posture or "no answer"] += 1
    row |= {"posture_label": d["posture"], "posture_expected": want, "posture_model": posture or "no answer",
            "posture_conf": round(pconf, 2), "posture_right": posture == want}
    rows.append(row)
    cv2.putText(img, f"posture: {posture} {pconf:.2f} (label {d['posture']})", (8, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.imwrite(str(out / "overlays" / d["file"]), img)

with open(out / "per_image.csv", "w", newline="", encoding="utf-8") as f:
    wr = csv.DictWriter(f, rows[0].keys())
    wr.writeheader()
    wr.writerows(rows)
summary = {"labels_file": args.labels, "labels_checked": sum(d["checked"] for d in data), "iou": args.iou,
           "boxes": {g: {c: dict(k, recall=round(k["correct"] / max(1, k["labels"]), 3),
                                 precision=round(k["correct"] / max(1, k["correct"] + k["false_alarm"]), 3),
                                 mean_best_iou=round(sum(loc[g][c]) / max(1, len(loc[g][c])), 3)) for c, k in v.items()}
                     for g, v in count.items()},
           "posture": {g: {k: dict(v) for k, v in m.items()} for g, m in conf_mat.items()}}
(out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
print(json.dumps(summary, indent=1))
