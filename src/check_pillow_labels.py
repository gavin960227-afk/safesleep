import cv2
from pathlib import Path

root = Path("data/objects3")

image_dir = root / "images/train"
label_dir = root / "labels/train"

output_dir = Path("pillow_review")
output_dir.mkdir(exist_ok=True)

names = [
    "baby",
    "pillow",
    "loose_blanket",
    "stuffed_toy",
    "bumper"
]

colors = [
    (0, 255, 0),      # Baby：綠色
    (0, 0, 255),      # Pillow：紅色
    (255, 0, 0),      # Blanket：藍色
    (0, 255, 255),    # Toy：黃色
    (255, 0, 255)     # Bumper：紫色
]

count = 0

for label_path in label_dir.glob("*.txt"):

    lines = label_path.read_text().splitlines()

    classes = {
        int(line.split()[0])
        for line in lines if line.strip()
    }

    if 0 not in classes or 1 not in classes:
        continue

    image_path = image_dir / (label_path.stem + ".jpg")

    image = cv2.imread(str(image_path))

    if image is None:
        continue

    h, w = image.shape[:2]

    for line in lines:

        if not line.strip():
            continue

        cls, x, y, bw, bh = map(float, line.split())
        cls = int(cls)

        x1 = int((x - bw / 2) * w)
        y1 = int((y - bh / 2) * h)
        x2 = int((x + bw / 2) * w)
        y2 = int((y + bh / 2) * h)

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            colors[cls],
            3
        )

        cv2.putText(
            image,
            names[cls],
            (x1, max(y1 - 10, 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            colors[cls],
            2
        )

    cv2.imwrite(str(output_dir / image_path.name), image)

    count += 1

print("Total images:", count)