"""Scores the original pillow and posture models on their test splits, which training never used.

    python src/evaluate_test_splits.py       # from the project root; needs data/pillow and data/test_postures

Pillow: mAP50, then boxes matched at IoU 0.5 with the app's confidence (0.30).
Posture: accuracy and F1 per class on the labeled crops, for the val and test splits.
"""
import tempfile
from pathlib import Path

import yaml
from ultralytics import YOLO

from main import ROOT, weights
from utils import iou

CLASSES = ("dangerous", "warning", "safe")


def f1(tp, fp, fn):
    return 2 * tp / max(1, 2 * tp + fp + fn)


def label_boxes(path, w, h):
    """YOLO label file -> pixel boxes. Polygon labels become the box around them."""
    out = []
    for line in path.read_text().splitlines():
        v = [float(x) for x in line.split()[1:]]
        if len(v) == 4:
            x, y, bw, bh = v
            v = [x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2]
        out.append((min(v[::2]) * w, min(v[1::2]) * h, max(v[::2]) * w, max(v[1::2]) * h))
    return out


def pillow(conf=0.30):
    data = ROOT / "data" / "pillow"
    model = YOLO(weights("runs/detect/model/pillow/weights/best.pt"))
    cfg = Path(tempfile.mkdtemp()) / "pillow_test.yaml"
    cfg.write_text(yaml.safe_dump(dict(path=str(data), train="images/test", val="images/test",
                                       test="images/test", names={0: "pillow"})))
    r = model.val(data=str(cfg), split="test", workers=0, plots=False, verbose=False)
    print(f"pillow test: mAP50 {r.box.map50:.3f}")
    tp = fp = fn = 0
    for photo in sorted((data / "images" / "test").iterdir()):
        r = model(str(photo), conf=conf, verbose=False)[0]
        h, w = r.orig_shape
        left = label_boxes(data / "labels" / "test" / f"{photo.stem}.txt", w, h)
        for _, box in sorted(zip(r.boxes.conf.tolist(), r.boxes.xyxy.tolist()), reverse=True):
            best = max(left, key=lambda t: iou(t, box), default=None)
            if best is not None and iou(best, box) >= 0.5:
                left.remove(best)
                tp += 1
            else:
                fp += 1
        fn += len(left)
    print(f"pillow test at conf {conf}: TP {tp}  FP {fp}  FN {fn}  precision {tp / max(1, tp + fp):.3f}  "
          f"recall {tp / max(1, tp + fn):.3f}  F1 {f1(tp, fp, fn):.3f}")


def posture():
    model = YOLO(weights("runs/classify/model/posture_test_model/weights/best.pt"))
    for split in ("val", "test"):
        pairs = []
        for true in CLASSES:
            for photo in (ROOT / "data" / "test_postures" / split / true).iterdir():
                r = model(str(photo), verbose=False)[0]
                pairs.append((true, r.names[r.probs.top1]))
        scores = [f1(sum(t == p == c for t, p in pairs), sum(p == c != t for t, p in pairs),
                     sum(t == c != p for t, p in pairs)) for c in CLASSES]
        print(f"posture {split}: {sum(t == p for t, p in pairs)}/{len(pairs)} right, macro F1 {sum(scores) / 3:.3f} ("
              + ", ".join(f"{c} {s:.3f}" for c, s in zip(CLASSES, scores)) + ")")


if __name__ == "__main__":
    pillow()
    posture()
