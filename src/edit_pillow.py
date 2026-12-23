import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk
from pathlib import Path
import shutil

# 資料集路徑
root = Path("data/objects3")
image_dir = root / "images/train"
label_dir = root / "labels/train"

# 備份資料夾
backup_dir = Path("pillow_review/original_labels")
backup_dir.mkdir(parents=True, exist_ok=True)

names = [
    "baby",
    "pillow",
    "loose_blanket",
    "stuffed_toy",
    "bumper"
]

colors = [
    "lime",
    "red",
    "blue",
    "yellow",
    "magenta"
]


list_path = Path("pillow_review/review_list.txt")
progress_path = Path("pillow_review/progress.txt")

files = []

if not list_path.exists():

    for path in sorted(label_dir.glob("*.txt")):

        lines = path.read_text().splitlines()

        classes = {
            int(line.split()[0])
            for line in lines if line.strip()
        }

        if 0 in classes and 1 in classes:
            files.append(path.name)

    if files:
        list_path.write_text("\n".join(files))

else:
    files = list_path.read_text().splitlines()

if not files:
    raise SystemExit("找不到同時包含 baby 和 pillow 的圖片")

print("Total images:", len(files))

# 讀取上次進度
index = 0

if progress_path.exists():
    index = int(progress_path.read_text())
    index = min(index, len(files) - 1)

# 建立視窗
window = tk.Tk()
window.title("Pillow Label Editor")

canvas = tk.Canvas(
    window,
    bg="black",
    highlightthickness=0
)
canvas.pack()

status = tk.Label(
    window,
    font=("Microsoft JhengHei", 12)
)
status.pack()

instructions = tk.Label(
    window,
    text="左鍵新增 | 右鍵刪除 | A 上一張 | D 下一張 | S 儲存 | Z 復原 | ESC 離開",
    font=("Microsoft JhengHei", 11)
)
instructions.pack()

labels = []
history = []
start_point = None
modified = False



def load_image():

    global photo, w, h, labels
    global history, modified, start_point

    label_path = label_dir / files[index]
    image_path = image_dir / (label_path.stem + ".jpg")

    image = Image.open(image_path).convert("RGB")


    max_w = window.winfo_screenwidth() - 150
    max_h = window.winfo_screenheight() - 220

    scale = min(
        max_w / image.width,
        max_h / image.height,
        2
    )

    w = int(image.width * scale)
    h = int(image.height * scale)

    image = image.resize((w, h))

    photo = ImageTk.PhotoImage(image)

    canvas.config(width=w, height=h)

    labels = [
        line for line in label_path.read_text().splitlines()
        if line.strip()
    ]

    history = []
    modified = False
    start_point = None

    progress_path.write_text(str(index))

    draw()



def get_box(line):

    cls, x, y, bw, bh = map(float, line.split())

    x1 = int((x - bw / 2) * w)
    y1 = int((y - bh / 2) * h)
    x2 = int((x + bw / 2) * w)
    y2 = int((y + bh / 2) * h)

    return int(cls), x1, y1, x2, y2



def draw():

    canvas.delete("all")

    canvas.create_image(
        0, 0,
        anchor="nw",
        image=photo
    )

    for line in labels:

        cls, x1, y1, x2, y2 = get_box(line)

        canvas.create_rectangle(
            x1, y1, x2, y2,
            outline=colors[cls],
            width=3
        )

        canvas.create_text(
            x1 + 5,
            max(y1 - 12, 15),
            text=names[cls],
            fill=colors[cls],
            anchor="w",
            font=("Arial", 15, "bold")
        )

    pillow_count = sum(
        line.split()[0] == "1"
        for line in labels
    )

    window.title(
        f"Pillow Editor - {index + 1}/{len(files)}"
        f" - {files[index]}"
    )

    state = "尚未儲存" if modified else "已同步"

    status.config(
        text=f"第 {index + 1}/{len(files)} 張"
             f"    枕頭數量：{pillow_count}"
             f"    {state}",
        fg="red" if modified else "green"
    )



def mouse_down(event):

    global start_point

    start_point = (event.x, event.y)



def mouse_drag(event):

    if start_point is None:
        return

    canvas.delete("preview")

    canvas.create_rectangle(
        start_point[0],
        start_point[1],
        event.x,
        event.y,
        outline="red",
        width=2,
        dash=(5, 5),
        tags="preview"
    )



def mouse_up(event):

    global start_point, modified

    if start_point is None:
        return

    sx, sy = start_point

    ex = max(0, min(event.x, w))
    ey = max(0, min(event.y, h))

    start_point = None

    canvas.delete("preview")

    x1 = min(sx, ex)
    y1 = min(sy, ey)
    x2 = max(sx, ex)
    y2 = max(sy, ey)


    if x2 - x1 < 5 or y2 - y1 < 5:
        return

    history.append(labels.copy())


    x = (x1 + x2) / (2 * w)
    y = (y1 + y2) / (2 * h)

    bw = (x2 - x1) / w
    bh = (y2 - y1) / h

    labels.append(
        f"1 {x:.6f} {y:.6f} {bw:.6f} {bh:.6f}"
    )

    modified = True

    draw()



def delete_box(event):

    global modified

    candidates = []

    for i, line in enumerate(labels):

        cls, x1, y1, x2, y2 = get_box(line)

        if cls != 1:
            continue

        if x1 <= event.x <= x2 and y1 <= event.y <= y2:

            area = (x2 - x1) * (y2 - y1)

            candidates.append((area, i))

    if candidates:

        history.append(labels.copy())


        _, i = min(candidates)

        labels.pop(i)

        modified = True

        draw()



def undo():

    global labels, modified

    if history:

        labels = history.pop()

        modified = True

        draw()



def save():

    global modified

    label_path = label_dir / files[index]
    backup_path = backup_dir / files[index]

    if not backup_path.exists():
        shutil.copy2(label_path, backup_path)

    temp_path = label_path.with_suffix(".tmp")

    temp_path.write_text(
        "\n".join(labels) + "\n"
    )

    temp_path.replace(label_path)

    modified = False

    print("Saved:", files[index])

    draw()


def confirm_save():

    if not modified:
        return True

    result = messagebox.askyesnocancel(
        "尚未儲存",
        "是否儲存目前的修改？"
    )

    if result is None:
        return False

    if result:
        save()

    return True


def change_image(step):

    global index

    new_index = index + step

    if not 0 <= new_index < len(files):
        messagebox.showinfo(
            "提示",
            "已經是第一張或最後一張圖片"
        )
        return

    if not confirm_save():
        return

    index = new_index

    load_image()


def close():

    if confirm_save():
        window.destroy()


def key_press(event):

    key = event.keysym.lower()

    if key == "a":
        change_image(-1)

    elif key == "d":
        change_image(1)

    elif key == "s":
        save()

    elif key == "z":
        undo()

    elif key == "escape":
        close()


canvas.bind("<Button-1>", mouse_down)
canvas.bind("<B1-Motion>", mouse_drag)
canvas.bind("<ButtonRelease-1>", mouse_up)
canvas.bind("<Button-3>", delete_box)

window.bind("<Key>", key_press)
window.protocol("WM_DELETE_WINDOW", close)

load_image()

window.mainloop()