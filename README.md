# YOLO26 person counting by instance segmentation

Individual project for student ID **2410101043**. Its last three digits give `43 mod 7 = 1`, so the required task is instance segmentation. The prototype counts visible people in still photographs and draws a separate predicted mask for each person. It compares the official COCO-pretrained `yolo26n-seg.pt` and `yolo26s-seg.pt` on identical held-out images. No fine-tuning is performed because `person` is already a pretrained COCO class.

## Reproduce the experiment

Tested on Windows with Python 3.13 and CPU. Create a virtual environment and install `requirements.txt`. The exact installed versions are recorded in `outputs/environment.txt` after evaluation.

```powershell
uv venv --python 3.13 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

Download the official [COCO 2017 train/val annotations](http://images.cocodataset.org/annotations/annotations_trainval2017.zip) to `data/raw/annotations_trainval2017.zip`, then run:

```powershell
.venv\Scripts\python.exe src\prepare_data.py
.venv\Scripts\python.exe src\run_experiment.py --model yolo26n-seg.pt
.venv\Scripts\python.exe src\run_experiment.py --model yolo26s-seg.pt
.venv\Scripts\python.exe src\evaluate.py
.venv\Scripts\python.exe src\make_artifacts.py
```

Run the selected prototype on another photo:

```powershell
.venv\Scripts\python.exe src\predict.py --image path\to\photo.jpg --output outputs\predictions\photo.png
```

The two model weights download automatically on first use. The data preparation script chooses 200 COCO `val2017` images using seed `2410101043`: 50 images each with 0, 1, 2–3, and 4+ annotated people. It removes images with `iscrowd=1` person annotations, reserves 10 per stratum for development and 40 per stratum for testing, and downloads only those images. The selected IDs and source URLs are in `outputs/manifest.csv`. Downloaded photos and weights are excluded from Git; consult each image's COCO `license_id` before redistribution.

## Measurement

Both models run on the same CPU, at 640-pixel input size, with person class filtering and identical NMS settings. The development split chooses a count confidence threshold separately for each model from 0.10 to 0.90 in 0.05 increments, minimizing count MAE. The test split is evaluated once after thresholds are fixed.

- **Mask mAP50–95:** COCO segmentation evaluation for the `person` category across the full saved score range, on the 160 held-out images.
- **Count MAE:** mean absolute difference between thresholded predicted person count and non-crowd annotated person count per test image.
- **Latency:** mean of Ultralytics preprocessing, inference, and postprocessing timings per test image, in milliseconds. File loading and rendering are excluded. One warmup inference is discarded.

The predeclared decision rule chooses `n` when its MAE is within 0.25 person/image of `s`, its mask mAP is within 0.02 of `s`, and it is faster; otherwise it chooses `s`. Results and per-image errors are in `outputs/metrics.json` and `outputs/per_image.csv`.

| Model | Mask mAP50–95 | Count MAE | Mean latency |
| --- | ---: | ---: | ---: |
| YOLO26n-seg | 0.466 | 0.731 people/image | 105.3 ms/image |
| YOLO26s-seg | 0.523 | 0.531 people/image | 195.2 ms/image |

**Chosen model: `yolo26s-seg.pt`.** Its mask mAP advantage exceeds the predeclared 0.02 tolerance, and it has lower count MAE. Both latency figures are CPU measurements from this computer.

## Deliverables

- `report/YOLO26_Person_Counting_2410101043.pdf`: eight-page Indonesian report in Times New Roman, with methods, results, error analysis, and supporting links.
- `demo/YOLO26_Person_Counting_2410101043.mp4`: 2–3 minute captioned demonstration.
- `src/`: dataset preparation, inference, evaluation, and artifact generation.

The demo and report show two accurate examples, two errors, and a photo outside the selected 200-image experiment. They are intended to communicate model behavior, not to redefine the quantitative test set.

The [Google Drive supporting folder](https://drive.google.com/drive/folders/1BEr1t7GYK-sce54F5MpXO_BcFCeazdsL?usp=drive_link) also contains the report, code, results, and demo under its `YOLO` subfolder. The public GitHub repository is the canonical code copy.

## Sources and licensing

- The original assignment PDF is supplied separately by the course.
- [Ultralytics YOLO26 models](https://docs.ultralytics.com/models/yolo26) and [instance segmentation usage](https://docs.ultralytics.com/tasks/segment).
- [COCO 2017](https://cocodataset.org/#download) supplies images, masks, and license metadata. Images originate from Flickr under their individual licenses. This repository does not distribute the raw dataset.
- The illustrated photos in the report and video are selected from COCO images marked [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/); their source URLs appear in the report. This license allows adapted overlays with attribution.

This project code uses the AGPL-3.0 license, consistent with the open-source Ultralytics package used by the prototype.
