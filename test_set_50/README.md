# 50-photo test set

25 normal photos and 25 infrared-style photos of babies that played no part in training. They were used to test the original three models (`src/main.py`) on photos from another source.

**The photos are not in this repository**, because they show real babies. [labels.json](labels.json) has the author, link and Open Images ID of each one (Flickr, CC BY 2.0). To run the scripts, put the photos in `test_set_50/images/` under the names in `labels.json` (ask Gavin for the folder).

```powershell
python test_set_50/evaluate.py          # boxes and posture per photo -> results/per_image.csv, summary.json
python test_set_50/evaluate_alarm.py    # does the whole system alarm? -> results/web_alarm_per_photo.csv
python test_set_50/make_labels.py       # labels in YOLO format, for `yolo detect val`
```

## Labels

Each photo has boxes for face, baby, pillow, loose blanket, stuffed toy and bumper, and one posture: `back`, `side`, `stomach` or `face_covered`. AI made the first labels, and Gavin then looked through them and added one box. For the 3-class posture model we count back as safe, side as warning, and stomach or face covered as dangerous.

## Limits

- Only `ir_01` is a real infrared photo. The other 24 are colour photos converted with the functions in `src/train_face_baby_v5_hardir.py`: 12 clear, 12 dark and blurry.
- There are few dangerous photos: 5 stomach and 2 face covered, against 30 back and 13 side.
- Many photos are close-ups, not a view from above a crib.
- In `evaluate_alarm.py` each photo is held for 10 s, so it tests the rules on still pictures, not on real video.
