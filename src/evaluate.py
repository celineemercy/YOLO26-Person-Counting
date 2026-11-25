"""Tune count thresholds on dev and evaluate COCO person masks on held-out test."""
import csv
import io
import json
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

DATA = Path("data/coco_person")
RAW = Path("outputs/raw_predictions")
OUT = Path("outputs")
THRESHOLDS = [round(x / 100, 2) for x in range(10, 91, 5)]


def count_errors(rows, threshold):
    return [len([p for p in row["predictions"] if p["score"] >= threshold])
            - row["ground_truth_count"] for row in rows]


def main():
    OUT.mkdir(exist_ok=True)
    with (DATA / "manifest.csv").open(newline="", encoding="utf-8") as file:
        manifest = list(csv.DictReader(file))
    test_ids = [int(x["image_id"]) for x in manifest if x["split"] == "test"]
    with redirect_stdout(io.StringIO()):
        coco = COCO(str(DATA / "instances_val2017.json"))
    results = {}
    per_image = []
    for model_name in ("yolo26n-seg", "yolo26s-seg"):
        with (RAW / f"{model_name}.jsonl").open(encoding="utf-8") as file:
            rows = [json.loads(line) for line in file if line.strip()]
        if len(rows) != 200 or len({x["image_id"] for x in rows}) != 200:
            raise RuntimeError(f"Expected 200 unique predictions for {model_name}, got {len(rows)}")
        dev = [x for x in rows if x["split"] == "dev"]
        test = [x for x in rows if x["split"] == "test"]
        threshold = min(THRESHOLDS, key=lambda t: (np.mean(np.abs(count_errors(dev, t))), t))
        errors = count_errors(test, threshold)
        detections = [p for row in test for p in row["predictions"]]
        with redirect_stdout(io.StringIO()):
            predicted = coco.loadRes(detections)
            evaluator = COCOeval(coco, predicted, "segm")
            evaluator.params.imgIds = test_ids
            evaluator.params.catIds = [1]
            evaluator.evaluate()
            evaluator.accumulate()
            evaluator.summarize()
        speeds = [sum(row["speed_ms"][key] for key in ("preprocess", "inference", "postprocess"))
                  for row in test]
        results[model_name] = {
            "threshold": threshold,
            "dev_mae": round(float(np.mean(np.abs(count_errors(dev, threshold)))), 4),
            "test_count_mae": round(float(np.mean(np.abs(errors))), 4),
            "test_exact_count_accuracy": round(float(np.mean(np.array(errors) == 0)), 4),
            "test_mask_map50_95": round(float(evaluator.stats[0]), 4),
            "test_mask_map50": round(float(evaluator.stats[1]), 4),
            "test_latency_mean_ms": round(float(np.mean(speeds)), 2),
            "test_latency_median_ms": round(float(np.median(speeds)), 2),
            "test_images": len(test), "dev_images": len(dev),
            "test_gt_people": sum(row["ground_truth_count"] for row in test),
        }
        for row, error, speed in zip(test, errors, speeds):
            per_image.append({"model": model_name, "image_id": row["image_id"],
                              "ground_truth": row["ground_truth_count"],
                              "predicted": row["ground_truth_count"] + error,
                              "error": error, "latency_ms": round(speed, 2)})
    n, s = results["yolo26n-seg"], results["yolo26s-seg"]
    choose_n = (n["test_count_mae"] <= s["test_count_mae"] + 0.25
                and n["test_mask_map50_95"] >= s["test_mask_map50_95"] - 0.02
                and n["test_latency_mean_ms"] < s["test_latency_mean_ms"])
    results["chosen_model"] = "yolo26n-seg" if choose_n else "yolo26s-seg"
    results["selection_rule"] = "Choose n if MAE <= s+0.25, mask mAP >= s-0.02, and n latency < s; else s"
    (OUT / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    with (OUT / "per_image.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=per_image[0].keys())
        writer.writeheader()
        writer.writerows(per_image)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
