# SafeSleep: Infant Sleep Safety Monitor

A camera watches a sleeping baby and raises an alarm when something looks dangerous: the face is no longer visible, the sleeping posture is unsafe, or there is a pillow on the bed. Three fine-tuned YOLOv8 models look at each frame, and time-based rules decide when to warn. A small web app lets parents watch the live video and keep a sleep and feeding log.

The repository has two monitors. `src/main.py` is the original three-model monitor described first below. `main.py` in the project root runs the [integrated pipeline](#integrated-pipeline-mainpy-and-web-app), which adds a 4-class posture model (`back`, `side`, `stomach`, `face_covered`), a detector for pillows, loose blankets, stuffed toys and bumpers, and an evaluation on held-out and real-world photos. The web app runs the integrated pipeline by default and the original one with `--pipeline original`.

Final project by Gavin (許維恆) and team.

> **Not a medical device.** This is a student machine-learning project. It must never replace safe-sleep practice (baby on its back, bare firm crib, no loose bedding) or adult supervision. Do not rely on it to protect a real infant.

## How it works

```
camera / video
   ├── face + baby detector ──> is a face visible? where is the baby?
   │                                └── baby crop ──> posture classifier
   └── pillow detector ───────> is there a pillow?
                     │
                     ▼
        alarm rules over time ──> OK / WARNING / ALARM
```

If no baby box is found, the posture classifier gets the full frame. If a baby box is found, it checks the baby crop and the full frame, and the frame counts as `dangerous` if either one gives `dangerous` a probability of at least 0.50 (`--danger-conf`).

| Model | Type | Classes |
|---|---|---|
| Face + baby | YOLOv8n detection | `face`, `baby` |
| Pillow | YOLOv8n detection | `pillow` |
| Posture | YOLOv8n classification | `dangerous`, `safe`, `warning` (temporary, see [Status](#status-and-results)) |

### Alarm rules

A rule fires when its condition is true in at least 80% of the frames in its time window (60% for a `dangerous` posture), so one bad frame doesn't trigger it.

| Condition | Default time | Level |
|---|---|---|
| No face visible | 5 s (`--hold`) | **ALARM** (beeps) |
| `dangerous` posture | 5 s (`--hold`) | **ALARM** (beeps) |
| `warning` posture | 5 s (`--hold`) | WARNING |
| Pillow visible | 1 s (`--pillow-hold`) | WARNING |

We prefer false alarms over missed dangers, so recall matters more than precision.

**Why `dangerous` has its own limits.** At first a baby could lie in a dangerous posture while the banner stayed green: the model's answer was dropped below 0.60 confidence, the baby box was often the wrong size, and 80% of the frames was too strict for an answer that flickers. Lowering the limit to 0.50 and also checking the full frame raised the dangerous validation photos caught from 10 to 13 of 16, with no false alarm on the 24 safe ones.

**Baby not visible (web app, both pipelines).** If a baby who was on the bed is not detected for 5 s (`--missing-after`), the web app raises **ALARM**, because the baby may be covered. Parents press **Leaving with baby** before they pick the baby up. See [src/presence.py](src/presence.py).

### Integrated pipeline (`main.py` and web app)

```
camera frame
 ├── objects detector (YOLOv8s) ──> infant box + pillow / loose_blanket / stuffed_toy / bumper
 ├── face + baby detector (above) ──> face boxes on screen
 │                       infant crop ──> posture: YOLOv8s-cls + CLIP ViT-L/14, averaged
 │                                       back / side / stomach / face_covered
 ▼
 per-frame judgement (DANGER / WARNING / OK / NO_BABY) ──> time-window rules ──> OK / WARNING / ALARM
```

If the objects detector misses the infant, a COCO `person` detector is tried, then the face model's baby box. Models, thresholds and timing are in [config.yaml](config.yaml).

| Rule | Condition in a frame | Result |
|---|---|---|
| `danger_seconds: 3` | stomach probability ≥ 0.35, or face covered ≥ 0.45 | **ALARM** (beeps) |
| `face_missing_seconds: 5` | infant found but no face visible; off by default (`face_rule: false`, see [results](#integrated-pipeline-results)) | **ALARM** (beeps) |
| `warning_seconds: 3` | hazard object within 15% of the infant box | WARNING |

A rule fires when at least 60% of the frames in its window meet the condition and clears below 20%. Side sleeping is OK by default (`side_is_warning: false`). An empty bed stays quiet.

## Setup (Windows, PowerShell)

You need 64-bit Python 3.10 to 3.13 (developed on 3.11; the integrated pipeline's reference runs used 3.13.5 with PyTorch 2.6.0 + CUDA 12.4). An NVIDIA GPU is recommended. The training scripts use `device=0` (the GPU); change it to `"cpu"` if you have none.

**1. Clone the project and create a virtual environment**

```powershell
git clone https://github.com/gavin960227-afk/safesleep.git
cd safesleep
python -m venv .venv
.venv\Scripts\activate
```

If activation is blocked, run this once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

**2. Install PyTorch first.** Pick the command for your machine at https://pytorch.org, for example:

```powershell
# NVIDIA GPU (CUDA 12.1)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

```powershell
# CPU only
pip install torch torchvision
```

**3. Install the other packages**

```powershell
pip install -r requirements.txt
```

`requirements.txt` does not list PyTorch, so it keeps the build from step 2. It adds CLIP and scikit-learn for the integrated pipeline.

**4. Check the installation**

```powershell
python src/check_env.py      # CUDA available: True (False on a CPU-only install)
python src/alarm_logic.py    # alarm self-test, needs no models or camera
python src/presence.py       # self-test of the baby-not-visible alarm
python tests/test_alarm_logic.py   # integrated pipeline's alarm rules, no models needed
```

### Model weights

The weights of both pipelines are **in this repository**, so a fresh clone runs as is. The integrated pipeline reads them at the paths in [config.yaml](config.yaml):

| File | Model | Size |
|---|---|---|
| `models/posture_s/weights/best.pt` | A: posture, YOLOv8s-cls | 9.8 MB |
| `models/posture_clip.joblib` | A: posture, CLIP + logistic regression (CLIP ViT-L/14 itself downloads on first run) | 25 KB |
| `models/objects_v2/weights/best.pt` | B: baby and bed objects | 21.5 MB |
| `models/face_baby_det_v5/weights/best.pt` | C: face and baby | 6.2 MB |
| `models/yolov8n.pt` | COCO person, fallback baby box | 6.2 MB |

The original monitor (`src/main.py`, or the web app with `--pipeline original`) uses these. Pass another path with the flag to use your own:

| File | Model | Flag |
|---|---|---|
| `models/face_baby_det_v5/weights/best.pt` | Face and baby (same file as above) | `--face-model` |
| `models/pillow/weights/best.pt` | Pillow, YOLOv8n | `--pillow-model` |
| `models/posture_test_model/weights/best.pt` | 3-class posture, YOLOv8n-cls | `--posture-model` |

If the same model also exists under `runs/`, where older training runs saved it, that copy is used first.

All of them can be rebuilt with the commands in [Reproduce the integrated pipeline](#reproduce-the-integrated-pipeline). The face model and the COCO fallback are optional: if one is missing, the app prints a notice and runs without it.

## Run

Run everything from the project root.

### Live monitor

```powershell
python src/main.py                                                # webcam 0
python src/main.py --source path\to\video.mp4 --save out.mp4      # video file, save the result
```

Press `q` in the video window to quit.

Integrated pipeline, with settings from `config.yaml`:

```powershell
python main.py                                     # webcam 0
python main.py --source clip.mp4 --save out.mp4    # video file
python main.py --source photo.jpg                  # one photo, saves photo_out.jpg
```

It takes `--stride`, `--save`, `--no-show`, `--no-sound` and `--config`. One frame takes about 0.1 s on an RTX 4070 SUPER.

| Flag | Default | Meaning |
|---|---|---|
| `--source` | `0` | Camera number or path to a video |
| `--face-conf` / `--pillow-conf` / `--posture-conf` | 0.25 / 0.30 / 0.60 | Minimum confidence for each model |
| `--danger-conf` | 0.50 | A frame is `dangerous` at or above this probability, on the crop or the full frame |
| `--hold` / `--pillow-hold` | 5 / 1 | Seconds before the rules fire |
| `--stride` | 1 | Process every Nth frame (raise it on a slow PC) |
| `--save` | off | Write the annotated video to this path |
| `--no-show` / `--no-sound` | off | No window / no beep |

### Parent web app

```powershell
python src/webapp.py                        # then open http://127.0.0.1:8000
python src/webapp.py --pipeline original    # the original three models instead
python src/webapp.py --no-camera            # website only, no models needed
```

It adds a login, the baby's profile, live video with warnings, a 7-day sleep log, and sleep and hunger estimates. Monitoring starts once a parent logs in. By default the web app runs the integrated pipeline with `config.yaml`; `--pipeline original` runs the three models of `src/main.py`. Unlike `src/main.py`, it only raises alarms once a baby has been detected, so an empty bed stays quiet. [WEBAPP.md](WEBAPP.md) has all options, how each feature works, and the known limits.

The site uses plain HTTP, so keep it on your home network.

## Status and results

- [x] Face + baby detector, including infrared-style and dark images (v5)
- [x] First pillow detector
- [x] Alarm logic, live monitor and parent web app
- [x] Real posture model with 4 classes: `back`, `stomach`, `side`, `face_covered` (integrated pipeline)
- [ ] Better pillow detector (the objects detector covers pillows, but finds few on real home photos)
- [x] Other bed objects: `loose_blanket`, `stuffed_toy`, `bumper` (integrated pipeline)
- [ ] Test on real night-vision footage

| Model | Validation images | Result |
|---|---|---|
| Face + baby v5, colour + grayscale | 40 (20 photos, each in colour and grayscale) | mAP50 0.80, recall 0.72 |
| Face + baby v5, simulated dark infrared | 20 | mAP50 0.64, recall 0.69 (v3: 0.22 and 0.25) |
| Pillow | 50 | mAP50 0.49, recall 0.44 |
| Posture (3-class) | 74 | macro F1 0.81 (59/74 correct) |

What these numbers mean:

- **The validation sets are small**, so treat the results as rough. The infrared images are converted colour photos, not real night-vision footage.
- **The pillow detector misses more than half of the pillows** in its validation set.
- **The 3-class posture model is a stand-in** used by `src/main.py`. The integrated pipeline uses the 4-class model below.

### Original pipeline: test splits and 50 new photos

Test splits of the same datasets, never used in training (`python src/evaluate_test_splits.py`):

| Model | Test images | Result |
|---|---|---|
| Pillow | 50 photos, 139 pillows | mAP50 0.58; at confidence 0.30: precision 0.62, recall 0.53, F1 0.57 |
| Posture (3-class) | 61 crops | macro F1 0.82 (`dangerous` 0.92, `warning` 0.69, `safe` 0.86); all 6 dangerous crops found |

50 new photos from another source (25 normal, 25 infrared-style), described in [test_set_50/](test_set_50/README.md):

| What | Result |
|---|---|
| Face / baby / pillow boxes | AP50 0.46 / 0.71 / 0.06 |
| Posture (3-class) | macro F1 0.39 |
| Whole system: ALARM when the baby is on the stomach or the face is covered | 4 of 7 dangerous photos caught, 20 of 43 other photos also alarmed, F1 0.26 |

The models do much worse on new photos than on their own test splits. The pillow detector reported a pillow in 32 of the 41 photos that have none. These numbers and the integrated pipeline's come from different photos, so they can't be compared with each other.

### Integrated pipeline results

All figures are per photo. The CLIP head is fitted on the training split only.

| Held-out test split | Result |
|---|---|
| Posture ensemble on 49 real photo crops (back, side, stomach) | 33/49 correct |
| Stomach photos judged DANGER, trained detector alone / with COCO fallback | 11/13 / 12/13 |
| Back or side photos judged DANGER, trained detector alone / with COCO fallback | 9/36 / 10/36 |
| Objects detector on 255 test images | mAP50 0.644, mAP50–95 0.426 |

The test split has AI-assigned posture labels pending human review. Face-covering examples were made digitally.

**External photos.** 42 photos of sleeping infants were collected by early-childhood education students. They played no part in training or threshold selection and are not distributed. [data/external/labels.csv](data/external/labels.csv) holds AI-assigned labels pending human review, keyed by SHA-256: 16 back, 10 side, 16 stomach, 6 marked `ambiguous`.

| External photos (42) | Trained detector alone | With COCO fallback (live app) |
|---|---:|---:|
| Infant found | 32/42 | 41/42 |
| Stomach photos judged DANGER | 6/16 | 10/16 |
| Back or side photos judged DANGER | 3/26 | 3/26 |
| Posture correct, among photos where the infant was found | 18/32 | 26/41 |

These photos show three weaknesses that the test split did not. The objects detector missed the infant in 10 of 42 photos; the COCO fallback recovers almost all of them. 6 of 9 side photos were classified as back. Bed objects were found in few photos: pillows 5/18, stuffed toys 4/8, loose blankets 1/17, bumpers 0/5.

**Face rule.** Each photo held for 10 s as a still video (`python src/evaluate_face.py`):

| Setting | Test: stomach | Test: back/side | External: stomach | External: back/side |
|---|---:|---:|---:|---:|
| No-face rule off (default) | 12/13 | 10/36 | 10/16 | 3/26 |
| No-face rule on, 5 s | 12/13 | 17/36 | 13/16 | 14/26 |

A visible face does not separate stomach from back sleeping in these photos: prone infants usually turn the head to one side (face found in 10 of 13 test stomach photos), and side sleepers often face away (3 of 10 external side photos). Lowering the face threshold does not help on the validation split, so the rule is off by default. As a fallback for finding the infant, the face model's baby box gave the right posture on 2 of the 10 external photos the objects detector missed, against 8 for COCO `person`, so it is tried last. These are still photos, so real video may behave differently.

Per-photo results are in [results/](results/).

## Training your own models

### Data

No images are in this repository: they are large, have their own licenses, and may show real infants. Each dataset is a Roboflow export in **YOLOv8** format, unzipped into `data/raw/`. Ask Gavin for access to the Roboflow workspace.

| Folder | Labels in the export |
|---|---|
| `data/raw/roboflow_face/` | `baby`, `open eye`, `close eye`, `nose` |
| `data/raw/roboflow_pillow/` | `pillow` and other objects |
| `data/raw/roboflow_posture/` | `dangerous`, `safe`, `warning` |

Class definitions for labeling are in [data/LABELING_GUIDE.md](data/LABELING_GUIDE.md).

**Privacy and safety:** never put a real infant in a dangerous position or near pillows or loose blankets for a photo; use a doll. Only use footage of real infants with the parents' consent, and never commit it.

### Face + baby detector

The face box is computed from the eye and nose labels.

```powershell
python src/make_face_dataset.py --keep-negatives --keep-baby
python src/train_objects.py --data data/face/face.yaml --name face_baby_det_v3
python src/train_face_baby_v4_ir.py --out .        # adds grayscale copies
python src/train_face_baby_v5_hardir.py --out .    # adds dark, blurry, noisy copies
```

Run the steps in this order. Each step saves to `models/<name>/` and reads the previous weights from there, so v5 ends up at `models/face_baby_det_v5/weights/best.pt`, where `config.yaml` looks for it. For `src/main.py`, pass that path with `--face-model`.

### Pillow detector

```powershell
python src/make_pillow_dataset_v2.py
python src/train_objects.py --data data/pillow/pillow.yaml --name pillow
```

`train_objects_map50.py` takes the same options but picks `best.pt` by mAP50.

### Posture classifier

```powershell
python src/make_posture_dataset.py
python src/train_posture.py --data data/test_postures
```

Each training run prints where it saved the weights (`models/<name>/`). For `src/main.py`, pass the path with `--face-model`, `--pillow-model` or `--posture-model`.

### Reproduce the integrated pipeline

```powershell
python src/restore_datasets.py       # posture and objects datasets from recorded image hosts, checked by pixel hash
python src/train_posture.py --model yolov8s-cls.pt --name posture_s --epochs 100 --imgsz 256 --batch 32
python src/train_objects.py --model yolov8s.pt --data data/objects2/data.yaml --name objects_v2 --epochs 60 --imgsz 640 --batch 8
python src/posture_clip.py fit
python src/eval_ensemble.py
python src/evaluate_pipeline.py --split test                 # add --fallback for the live-app setting
python src/evaluate_external.py --images path\to\photos      # add --fallback for the live-app setting
python src/evaluate_face.py                                  # needs the face model; writes results/face.csv
```

Training uses seed 42. Sources and credits for the restored photos are in [data/sources.csv](data/sources.csv), and [data/snapshot](data/snapshot) fixes images, boxes, crops, splits and hashes. Nine Wikimedia files come from the [snapshot release](https://github.com/cs113062273-bot/safesleep/releases/tag/repro-data-v1). Checkpoints behind the figures (SHA-256):

| Checkpoint | SHA-256 |
|---|---|
| `models/posture_s/weights/best.pt` | `b7919152d4b9f0311f8231eb98128b2d2c4ac56384b552ba580bdfdfd484690c` |
| `models/objects_v2/weights/best.pt` | `87e8c7f518b443ff39c016bcf8615c7ef214a28d228dff6ca50b1c909fa344f6` |
| `models/face_baby_det_v5/weights/best.pt` | `f3a8259260826f81fae4460bfce2e417aa5a6dfdd0deb562ef7e10de933a1ab8` |

## Project structure

```
safesleep/
├── main.py                            # integrated live monitor (config.yaml)
├── src/
│   ├── main.py                        # original three-model live monitor
│   ├── pipeline.py, utils.py          # integrated pipeline: detectors + posture ensemble per frame
│   ├── alarm_logic.py                 # OK / WARNING / ALARM rules (both monitors) + self-test
│   ├── alarm.py                       # beeper for main.py
│   ├── webapp.py                      # web server and API
│   ├── monitor_service.py             # camera + integrated pipeline for the web app
│   ├── monitor_original.py            # the same with the original three models (--pipeline original)
│   ├── presence.py                    # alarm when the baby is no longer visible (web app) + self-test
│   ├── sleep_routine.py, hunger.py    # sleep and hunger estimates + self-tests
│   ├── web_store.py                   # SQLite database (accounts, sleeps, feeds)
│   ├── web/                           # HTML, CSS and JavaScript pages
│   ├── make_face_dataset.py           # Roboflow export -> face + baby training set
│   ├── make_face_val_ir.py            # grayscale copy of the face validation set
│   ├── make_pillow_dataset_v1.py      # older: pillow / not_pillow classification folders
│   ├── make_pillow_dataset_v2.py      # Roboflow export -> pillow detection set
│   ├── make_posture_dataset.py        # Roboflow export -> posture crops
│   ├── train_objects.py, train_objects_map50.py
│   ├── train_face_baby_v4_ir.py, train_face_baby_v5_hardir.py
│   ├── train_posture.py
│   ├── posture_clip.py, restore_datasets.py, build_*.py, collect_images.py, ...   # integrated datasets + training
│   ├── evaluate_*.py, eval_ensemble.py   # evaluation
│   └── check_env.py, smoke_test.py    # check CUDA / the webcam
├── tests/                             # integrated pipeline's alarm-rule tests
├── results/                           # per-photo predictions behind the figures (integrated pipeline)
├── test_set_50/                       # 50 new photos: labels, evaluation scripts, results (no photos)
├── data/LABELING_GUIDE.md             # class definitions
├── data/external/labels.csv, data/snapshot/, data/sources.csv   # labels, manifests, credits (no photos)
├── WEBAPP.md                          # web app guide
├── config.yaml                        # integrated pipeline: models, thresholds, alarm timing
└── requirements.txt                   # packages besides PyTorch
```

Not in git: `data/` (except the files above), `runs/`, `webdata/`, images, videos, and every weight file in `models/` except the seven listed under [Model weights](#model-weights).

## Troubleshooting

- **`CUDA available: False` on a GPU machine:** update the NVIDIA driver (`nvidia-smi` should work), then run `pip uninstall -y torch torchvision` and repeat step 2 of the setup.
- **`WinError 193` when importing torch:** Python is probably 32-bit. `python -c "import struct; print(struct.calcsize('P')*8)"` should print `64`.
- **Training hangs on Windows:** set `workers=0` in the training script.
- **`Cannot open source: 0`:** another app is using the camera, or it has a different number. Try `--source 1`.

## Credits and licenses

- Posture data: [Infant-Safe-Sleep-Detection](https://universe.roboflow.com/bhone-min-thant/infant-safe-sleep-detection-f2dvm) by `bhone-min-thant` on Roboflow Universe, CC BY 4.0.
- Face and pillow data: Roboflow projects, CC BY 4.0 according to their exports.
- Integrated pipeline photos: Wikimedia Commons and Openverse, per-photo credits in [data/sources.csv](data/sources.csv). Pillow and stuffed-toy boxes: [Open Images](https://storage.googleapis.com/openimages/web/download.html), CC BY 4.0. The posture ensemble uses OpenAI CLIP.
- The 50-photo test set: Open Images (Flickr), CC BY 2.0, author and link per photo in [test_set_50/labels.json](test_set_50/labels.json).
- Models are built with [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0). Check its terms before distributing this project.
