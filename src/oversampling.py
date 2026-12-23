from pathlib import Path
import shutil
import yaml


MULTIPLIER = 3

source = Path("data/objects3")
target = Path("data/objects4")


if target.exists():
    raise FileExistsError("objects4 已存在，請先確認資料夾內容")


shutil.copytree(source, target)

image_dir = target / "images/train"
label_dir = target / "labels/train"

count = 0
added = 0


label_files = list(label_dir.glob("*.txt"))

for label_path in label_files:

    lines = label_path.read_text().splitlines()

    classes = {
        int(line.split()[0])
        for line in lines if line.strip()
    }

    if 0 not in classes or 1 not in classes:
        continue

    image_path = image_dir / (label_path.stem + ".jpg")

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    count += 1

    for i in range(1, MULTIPLIER):

        new_name = f"{label_path.stem}_oversample_{i}"

        shutil.copy2(
            image_path,
            image_dir / f"{new_name}.jpg"
        )

        shutil.copy2(
            label_path,
            label_dir / f"{new_name}.txt"
        )

        added += 1

yaml_path = target / "data.yaml"

with open(yaml_path, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

config["path"] = target.resolve().as_posix()

with open(yaml_path, "w", encoding="utf-8") as f:
    yaml.safe_dump(config, f, sort_keys=False)

for cache in target.rglob("*.cache"):
    cache.unlink()

total = len(list(image_dir.glob("*.jpg")))

print("Original training images:", total - added)
print("Baby + Pillow images:", count)
print("Added images:", added)
print("Total training images:", total)
print("Oversampling multiplier:", MULTIPLIER)
print("Baby + Pillow ratio:",
      round(count * MULTIPLIER / total * 100, 2), "%")