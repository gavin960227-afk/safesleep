"""Turn labels.json into the label files each SafeSleep model needs.

    python test_set_50/make_labels.py          # needs the photos in test_set_50/images/

Run it again whenever the labels change; it rewrites labels/, sets/ and posture/.
"""
import json
import shutil
import sys
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "labels.json"
if not src.exists() and (HERE / src.name).exists():
    src = HERE / src.name
data = json.loads(src.read_text(encoding="utf-8"))

ALL = ["face", "baby", "pillow", "loose_blanket", "stuffed_toy", "bumper"]
SETS = {
    "all": ALL,
    "face_baby": ["face", "baby"],                                           # Gavin's face model
    "pillow": ["pillow"],                                                    # Gavin's pillow model
    "objects": ["baby", "pillow", "loose_blanket", "stuffed_toy", "bumper"],  # Hao's objects model
}
# ASSUMPTION: how the 4 posture classes map to the older 3-class model
OLD = {"back": "safe", "side": "warning", "stomach": "dangerous", "face_covered": "dangerous"}
GROUPS = {"test": lambda d: True, "normal": lambda d: d["kind"] == "normal", "ir": lambda d: d["kind"] != "normal"}

for d in ("sets", "posture", "posture_3class"):
    shutil.rmtree(HERE / d, ignore_errors=True)

for name, classes in SETS.items():
    for group, keep in GROUPS.items():
        (HERE / "sets" / name / "images" / group).mkdir(parents=True, exist_ok=True)
        (HERE / "sets" / name / "labels" / group).mkdir(parents=True, exist_ok=True)
        for d in filter(keep, data):
            lines = [f"{classes.index(c)} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}"
                     for c, x1, y1, x2, y2 in d["boxes"] if c in classes]
            shutil.copy(HERE / "images" / d["file"], HERE / "sets" / name / "images" / group / d["file"])
            (HERE / "sets" / name / "labels" / group / (Path(d["file"]).stem + ".txt")).write_text("\n".join(lines))
        names = "\n".join(f"  {i}: {c}" for i, c in enumerate(classes))
        root = (HERE / "sets" / name).as_posix()
        (HERE / "sets" / name / f"{group}.yaml").write_text(
            f"path: {root}\ntrain: images/{group}\nval: images/{group}\ntest: images/{group}\nnames:\n{names}\n",
            encoding="utf-8")

for folder, classes in (("posture", list(OLD)), ("posture_3class", ["dangerous", "safe", "warning"])):
    for c in classes:
        (HERE / folder / "val" / c).mkdir(parents=True, exist_ok=True)   # Ultralytics needs every class folder to exist
        (HERE / folder / "train" / c).mkdir(parents=True, exist_ok=True)
for d in data:
    baby = next((b for b in d["boxes"] if b[0] == "baby"), None)
    img = cv2.imread(str(HERE / "images" / d["file"]))
    if baby is None or img is None:
        print("skipped, no baby box:", d["file"])
        continue
    h, w = img.shape[:2]
    crop = img[int(baby[2] * h):int(baby[4] * h), int(baby[1] * w):int(baby[3] * w)]
    cv2.imwrite(str(HERE / "posture" / "val" / d["posture"] / d["file"]), crop)
    cv2.imwrite(str(HERE / "posture_3class" / "val" / OLD[d["posture"]] / d["file"]), crop)

print(f"{len(data)} images, {sum(d['checked'] for d in data)} marked as checked by a person")
