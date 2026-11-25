"""Run one YOLO26 segmentation variant and save every person prediction."""
import argparse
import csv
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from pycocotools import mask as mask_utils
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["yolo26n-seg.pt", "yolo26s-seg.pt"], required=True)
    parser.add_argument("--data", default="data/coco_person")
    parser.add_argument("--out", default="outputs/raw_predictions")
    args = parser.parse_args()
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    data = Path(args.data)
    with (data / "manifest.csv").open(newline="", encoding="utf-8") as file:
        items = list(csv.DictReader(file))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{Path(args.model).stem}.jsonl"
    done = set()
    if out_file.exists():
        with out_file.open(encoding="utf-8") as file:
            done = {json.loads(line)["image_id"] for line in file if line.strip()}
    model = YOLO(args.model)
    # A discarded warmup run avoids measuring model initialization as latency.
    first = cv2.imread(str(data / "images" / items[0]["file_name"]))
    model.predict(first, imgsz=640, device="cpu", classes=[0], conf=0.001,
                  iou=0.7, max_det=300, retina_masks=True, verbose=False)
    with out_file.open("a", encoding="utf-8") as file:
        for index, item in enumerate(items, 1):
            image_id = int(item["image_id"])
            if image_id in done:
                continue
            image = cv2.imread(str(data / "images" / item["file_name"]))
            if image is None:
                raise FileNotFoundError(item["file_name"])
            result = model.predict(image, imgsz=640, device="cpu", classes=[0],
                                   conf=0.001, iou=0.7, max_det=300,
                                   retina_masks=True, verbose=False)[0]
            predictions = []
            if result.boxes is not None and len(result.boxes):
                if result.masks is None:
                    raise RuntimeError("Segmentation model returned boxes without masks")
                scores = result.boxes.conf.cpu().numpy()
                masks = result.masks.data.cpu().numpy()
                if len(scores) != len(masks):
                    raise RuntimeError("Box and mask counts differ")
                for score, binary in zip(scores, masks):
                    if binary.shape != image.shape[:2]:
                        binary = cv2.resize(binary, (image.shape[1], image.shape[0]),
                                            interpolation=cv2.INTER_NEAREST)
                    encoded = mask_utils.encode(np.asfortranarray((binary > 0.5).astype(np.uint8)))
                    encoded["counts"] = encoded["counts"].decode("ascii")
                    predictions.append({"image_id": image_id, "category_id": 1,
                                        "score": float(score), "segmentation": encoded})
            record = {"image_id": image_id, "split": item["split"],
                      "ground_truth_count": int(item["person_count"]),
                      "speed_ms": result.speed, "predictions": predictions}
            file.write(json.dumps(record, separators=(",", ":")) + "\n")
            file.flush()
            if index % 10 == 0 or index == len(items):
                print(f"{args.model}: {index}/{len(items)}", flush=True)


if __name__ == "__main__":
    main()
