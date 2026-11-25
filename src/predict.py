"""Run the selected person-segmentation prototype on an arbitrary photo."""
import argparse
import json
from pathlib import Path

import cv2
from ultralytics import YOLO

from make_artifacts import make_panel


def main():
    parser = argparse.ArgumentParser(description="Count and segment people in one photo")
    parser.add_argument("--image", required=True, help="Input photo")
    parser.add_argument("--output", default="outputs/predictions/result.png")
    parser.add_argument("--model", choices=["yolo26n-seg", "yolo26s-seg"])
    parser.add_argument("--threshold", type=float)
    args = parser.parse_args()
    metrics = json.loads(Path("outputs/metrics.json").read_text(encoding="utf-8"))
    model_name = args.model or metrics["chosen_model"]
    threshold = args.threshold if args.threshold is not None else metrics[model_name]["threshold"]
    if not 0 <= threshold <= 1:
        raise ValueError("Confidence threshold must be between 0 and 1")
    image = cv2.imread(args.image)
    if image is None:
        raise FileNotFoundError(args.image)
    model = YOLO(model_name + ".pt")
    result = model.predict(image, imgsz=640, device="cpu", classes=[0], conf=0.001,
                           iou=0.7, max_det=300, retina_masks=True, verbose=False)[0]
    output = Path(args.output)
    count = make_panel(image, result, threshold, "unknown", "Prediction", output)
    print(json.dumps({"model": model_name, "people": count, "threshold": threshold,
                      "output": str(output), "speed_ms": result.speed}, indent=2))


if __name__ == "__main__":
    main()
