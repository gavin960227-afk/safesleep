from pathlib import Path
from ultralytics import YOLO
import numpy as np

# 使用相同的原始測試資料集
image_dir = Path("data/objects2/images/test")
label_dir = Path("data/objects2/labels/test")

# 三個模型
models = {
    "v2": "models/objects_v2/weights/best.pt",
    "v3": "models/objects_v3/weights/best.pt",
    "v4": "models/objects_v4/weights/best.pt",
    "v5": "models/objects_v5/weights/best.pt"
}

# 固定評估門檻
PILLOW_CONF = 0.30
BABY_CONF = 0.25
IOU_THRESHOLD = 0.50

# 讀取 Ground Truth
def read_labels(path):

    labels = []

    for line in path.read_text().splitlines():

        if not line.strip():
            continue

        cls, x, y, w, h = map(float, line.split())

        box = [
            x - w / 2,
            y - h / 2,
            x + w / 2,
            y + h / 2
        ]

        labels.append((int(cls), box))

    return labels


# 計算 IoU
def iou(a, b):

    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    inter = max(0, x2-x1) * max(0, y2-y1)

    area_a = (a[2]-a[0]) * (a[3]-a[1])
    area_b = (b[2]-b[0]) * (b[3]-b[1])

    union = area_a + area_b - inter

    return inter / union if union > 0 else 0


# 篩選 Baby + Pillow 圖片
samples = []

for path in sorted(label_dir.glob("*.txt")):

    labels = read_labels(path)

    classes = {cls for cls, box in labels}

    if 0 in classes and 1 in classes:

        image_path = image_dir / (path.stem + ".jpg")

        if not image_path.exists():
            raise FileNotFoundError(image_path)

        samples.append((image_path, labels))

print("Baby + Pillow test images:", len(samples))

if not samples:
    raise SystemExit("找不到符合條件的測試圖片")


# 將預測框與 Ground Truth 一對一匹配
def match_boxes(predictions, ground_truth):

    predictions = sorted(
        predictions,
        key=lambda x: x[0],
        reverse=True
    )

    matched = set()
    records = []

    for conf, pred_box in predictions:

        best_iou = 0
        best_idx = -1

        for i, gt_box in enumerate(ground_truth):

            if i in matched:
                continue

            score = iou(pred_box, gt_box)

            if score > best_iou:
                best_iou = score
                best_idx = i

        if best_iou >= IOU_THRESHOLD:

            matched.add(best_idx)
            records.append((conf, 1))

        else:
            records.append((conf, 0))

    return records


# 101-point interpolated AP50
def calculate_ap(records, total_gt):

    if not records or total_gt == 0:
        return 0.0

    records = sorted(
        records,
        key=lambda x: x[0],
        reverse=True
    )

    tp = np.array([r[1] for r in records])
    fp = 1 - tp

    tp = np.cumsum(tp)
    fp = np.cumsum(fp)

    recall = tp / total_gt
    precision = tp / (tp + fp)

    ap = 0.0

    for r in np.linspace(0, 1, 101):

        valid = precision[recall >= r]

        if len(valid) > 0:
            ap += np.max(valid)

    return ap / 101


# 依序評估三個模型
for version, weight_path in models.items():

    print("\n" + "=" * 45)
    print("Evaluating:", version)
    print("=" * 45)

    model = YOLO(weight_path)

    TP = 0
    FP = 0
    FN = 0

    baby_success = 0
    pillow_success = 0
    both_success = 0

    total_pillows = 0
    all_records = []

    output_dir = Path("pillow_test_results") / version
    output_dir.mkdir(parents=True, exist_ok=True)

    for image_path, labels in samples:

        # Ground Truth
        gt_baby = [
            box for cls, box in labels if cls == 0
        ]

        gt_pillow = [
            box for cls, box in labels if cls == 1
        ]

        total_pillows += len(gt_pillow)

        # 保留低信心預測，供 AP50 計算
        result = model.predict(
            source=str(image_path),
            conf=0.001,
            imgsz=640,
            device=0,
            verbose=False
        )[0]

        pred_baby = []
        pred_pillow = []

        for box in result.boxes:

            cls = int(box.cls.item())
            conf = float(box.conf.item())
            coords = box.xyxyn[0].cpu().tolist()

            if cls == 0 and conf >= BABY_CONF:
                pred_baby.append((conf, coords))

            elif cls == 1:
                pred_pillow.append((conf, coords))

        # 評估 Baby
        baby_records = match_boxes(
            pred_baby, gt_baby
        )

        baby_found = any(
            correct for conf, correct in baby_records
        )

        # 評估 Pillow
        pillow_records = match_boxes(
            pred_pillow, gt_pillow
        )

        all_records.extend(pillow_records)

        # 固定 Confidence = 0.30
        filtered = [
            correct
            for conf, correct in pillow_records
            if conf >= PILLOW_CONF
        ]

        current_tp = sum(filtered)
        current_fp = len(filtered) - current_tp
        current_fn = len(gt_pillow) - current_tp

        TP += current_tp
        FP += current_fp
        FN += current_fn

        pillow_found = current_tp > 0

        if baby_found:
            baby_success += 1

        if pillow_found:
            pillow_success += 1

        if baby_found and pillow_found:
            both_success += 1

        # 儲存預測圖片，只畫出符合門檻的 Baby 和 Pillow
        cls = result.boxes.cls
        conf = result.boxes.conf

        keep = (
            ((cls == 0) & (conf >= BABY_CONF)) |
            ((cls == 1) & (conf >= PILLOW_CONF))
        )

        result[keep].save(
            filename=str(output_dir / image_path.name)
        )

    # 計算各項指標
    precision = TP / (TP + FP) if TP + FP else 0
    recall = TP / (TP + FN) if TP + FN else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    ap50 = calculate_ap(all_records, total_pillows)

    n = len(samples)

    print(f"Total images: {n}")
    print(f"Total pillow boxes: {total_pillows}")

    print(f"TP: {TP}")
    print(f"FP: {FP}")
    print(f"FN: {FN}")

    print(f"Pillow Precision: {precision:.4f}")
    print(f"Pillow Recall:    {recall:.4f}")
    print(f"Pillow F1:        {f1:.4f}")
    print(f"Pillow AP50:      {ap50:.4f}")

    print(f"Baby detected:    {baby_success}/{n}")
    print(f"Pillow detected:  {pillow_success}/{n}")
    print(f"Both detected:    {both_success}/{n}")

    print(
        f"Both detection rate: "
        f"{both_success / n * 100:.2f}%"
    )