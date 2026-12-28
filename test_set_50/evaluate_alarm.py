"""Does the whole original system alarm on the right photos of the 50-photo test set?

    python test_set_50/evaluate_alarm.py     # from the project root; needs the photos in test_set_50/images/

Each photo is held for 10 s, like a still video, and goes through the same steps as
`python src/webapp.py --pipeline original`. A photo should alarm if the baby is on the stomach or
the face is covered. Writes results/web_alarm_per_photo.csv.
"""
import csv
import json
import sys
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from alarm_logic import ALARM, OK, WARNING, SafetyMonitor  # noqa: E402
from main import classify_posture, crop, detections, weights  # noqa: E402
from ultralytics import YOLO  # noqa: E402

FPS, HOLD_S = 10, 10

face_model = YOLO(weights("runs/detect/model/face_baby_det_v5/weights/best.pt"))
pillow_model = YOLO(weights("runs/detect/model/pillow/weights/best.pt"))
posture_model = YOLO(weights("runs/classify/model/posture_test_model/weights/best.pt"))


def should_be(d):
    if d["posture"] in ("stomach", "face_covered"):
        return ALARM
    return WARNING if d["posture"] == "side" or any(b[0] == "pillow" for b in d["boxes"]) else OK


def web_app(img):
    """Level after HOLD_S seconds of this picture. Every frame is the same, so the models run once."""
    found = detections(face_model(img, verbose=False)[0], 0.25)
    babies = [d for d in found if d[0] == "baby"]
    if not found:                      # no baby and no face: the web app shows "no baby"
        return OK, [], False
    pillows = detections(pillow_model(img, verbose=False)[0], 0.30)
    pic = crop(img, max(babies, key=lambda d: d[1])[2]) if babies else img
    posture, _ = classify_posture(posture_model, pic, 0.60, img, 0.50)
    monitor = SafetyMonitor()
    for i in range(FPS * HOLD_S):
        level, reasons = monitor.update(i / FPS, any(d[0] == "face" for d in found), posture, bool(pillows))
    return level, reasons, True


rows = []
for d in json.loads((HERE / "labels.json").read_text(encoding="utf-8")):
    level, reasons, sees_baby = web_app(cv2.imread(str(HERE / "images" / d["file"])))
    rows.append(dict(photo=d["file"], posture_label=d["posture"], should_be=should_be(d), web_app=level,
                     web_app_sees_baby=sees_baby, reasons="; ".join(reasons)))
(HERE / "results").mkdir(exist_ok=True)
with open(HERE / "results" / "web_alarm_per_photo.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)

count = {(t, p): sum((r["should_be"] == ALARM) == t and (r["web_app"] == ALARM) == p for r in rows)
         for t in (True, False) for p in (True, False)}
tp, fn, fp, tn = count[True, True], count[True, False], count[False, True], count[False, False]
print(f"alarm: TP {tp}  FP {fp}  FN {fn}  TN {tn}  precision {tp / max(1, tp + fp):.3f}  "
      f"recall {tp / max(1, tp + fn):.3f}  F1 {2 * tp / max(1, 2 * tp + fp + fn):.3f}")
