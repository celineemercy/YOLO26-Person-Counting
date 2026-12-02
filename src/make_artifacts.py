"""Create example overlays, the Indonesian report, and a captioned demo video."""
import csv
import json
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

from make_report import create_report

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/coco_person"
OUT = ROOT / "outputs"
REPORT = ROOT / "report/YOLO26_Person_Counting_2410101043.pdf"
VIDEO = ROOT / "demo/YOLO26_Person_Counting_2410101043.mp4"
FONT = "C:/Windows/Fonts/arial.ttf"
BOLD = "C:/Windows/Fonts/arialbd.ttf"


def load_rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def select_examples(metrics, per_image, manifest):
    chosen = metrics["chosen_model"]
    by_id = {int(row["image_id"]): row for row in manifest}
    # The public report/video contain derivative overlays; use CC BY photos only.
    rows = [r for r in per_image if r["model"] == chosen
            and by_id[int(r["image_id"])]["license_id"] == "4"]
    successes = sorted((r for r in rows if int(r["error"]) == 0 and int(r["ground_truth"]) >= 2),
                       key=lambda r: (-int(r["ground_truth"]), int(r["image_id"])))[:2]
    failures = sorted((r for r in rows if int(r["error"]) != 0 and int(r["ground_truth"]) >= 1),
                      key=lambda r: (-abs(int(r["error"])), int(r["image_id"])))[:2]
    if len(successes) < 2 or len(failures) < 2:
        raise RuntimeError("Need two success and two failure examples")
    examples = []
    for kind, group in (("Berhasil", successes), ("Gagal", failures)):
        for row in group:
            example = dict(row)
            example.update(by_id[int(row["image_id"])])
            example["kind"] = kind
            examples.append(example)
    return examples


def make_panel(image, result, threshold, ground_truth, title, path):
    h, w = image.shape[:2]
    overlay = image.copy()
    count = 0
    palette = [(255, 148, 0), (0, 180, 255), (100, 220, 90), (210, 60, 230)]
    if result.boxes is not None and result.masks is not None:
        for i, (score, binary) in enumerate(zip(result.boxes.conf.cpu().numpy(),
                                                 result.masks.data.cpu().numpy())):
            if score < threshold:
                continue
            if binary.shape != image.shape[:2]:
                binary = cv2.resize(binary, (w, h), interpolation=cv2.INTER_NEAREST)
            color = np.array(palette[count % len(palette)], dtype=np.float32)
            mask = binary > 0.5
            overlay[mask] = (0.52 * overlay[mask] + 0.48 * color).astype(np.uint8)
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, contours, -1, tuple(int(x) for x in color), 2)
            count += 1
    target_w, target_h = 560, 390
    def fit(frame):
        scale = min(target_w / frame.shape[1], target_h / frame.shape[0])
        fitted = cv2.resize(frame, None, fx=scale, fy=scale)
        base = np.full((target_h, target_w, 3), 242, dtype=np.uint8)
        y = (target_h - fitted.shape[0]) // 2
        x = (target_w - fitted.shape[1]) // 2
        base[y:y + fitted.shape[0], x:x + fitted.shape[1]] = fitted
        return base
    left, right = fit(image), fit(overlay)
    panel = np.full((450, 1160, 3), 255, dtype=np.uint8)
    panel[55:445, 10:570] = left
    panel[55:445, 590:1150] = right
    cv2.putText(panel, "INPUT", (18, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (35, 42, 55), 2)
    cv2.putText(panel, f"OUTPUT: {count} people | GT: {ground_truth}", (598, 37),
                cv2.FONT_HERSHEY_SIMPLEX, 0.69, (35, 42, 55), 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), panel)
    return count


def slide(title, lines, panel=None):
    image = Image.new("RGB", (1280, 720), "#f7f9fb")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 1280, 74), fill="#163b5f")
    font_title = ImageFont.truetype(BOLD, 38)
    font_body = ImageFont.truetype(FONT, 26)
    draw.text((48, 17), title, font=font_title, fill="white")
    if panel:
        visual = Image.open(panel).convert("RGB")
        visual.thumbnail((1160, 450))
        image.paste(visual, ((1280 - visual.width) // 2, 110))
        baseline = 600
    else:
        baseline = 175
    for index, line in enumerate(lines):
        draw.text((60, baseline + index * 41), line, font=font_body, fill="#203447")
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def create_video(metrics, examples, external, paths):
    VIDEO.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(VIDEO), cv2.VideoWriter_fourcc(*"mp4v"), 12, (1280, 720))
    if not writer.isOpened():
        raise RuntimeError("Could not create MP4 video")
    chosen = metrics["chosen_model"]
    n, s = metrics["yolo26n-seg"], metrics["yolo26s-seg"]
    scenes = [
        ("Proyek YOLO26", ["Segmentasi instans untuk menghitung orang", "NIM 2410101043 | 43 mod 7 = 1"], None, 14),
        ("Input dan keluaran", ["Input: satu foto. Output: mask per orang dan jumlah.", "Tujuan: hitung orang yang terlihat pada citra diam."], None, 16),
        ("Data dan pemisahan", ["COCO 2017: 200 citra, 40 pengembangan, 160 uji.", "Empat kelompok jumlah: 0, 1, 2-3, dan 4+ orang."], None, 16),
        ("Proses inferensi", ["Foto -> YOLO26-seg -> mask tiap orang -> hitungan.", "Kedua model diuji pada CPU dan input 640 piksel."], None, 16),
        ("Perbandingan model", [f"n: mAP {n['test_mask_map50_95']:.3f}, MAE {n['test_count_mae']:.3f}, {n['test_latency_mean_ms']:.1f} ms",
                               f"s: mAP {s['test_mask_map50_95']:.3f}, MAE {s['test_count_mae']:.3f}, {s['test_latency_mean_ms']:.1f} ms"], None, 18),
    ]
    for index, example in enumerate(examples[:2], 1):
        scenes.append((f"Contoh berhasil {index}", [f"Ground truth {example['ground_truth']} | Prediksi {example['predicted']}"],
                       paths[example["image_id"]], 17))
    video_reasons = ["Bagian tubuh terpisah dapat terhitung sebagai orang tambahan.",
                     "Figur kecil di latar belakang menambah hitungan."]
    for index, example in enumerate(examples[2:4], 1):
        scenes.append((f"Contoh gagal {index}", [f"Ground truth {example['ground_truth']} | Prediksi {example['predicted']}",
                                             video_reasons[index-1]],
                       paths[example["image_id"]], 17))
    scenes.extend([
        ("Foto tambahan", [f"Di luar 200 citra evaluasi | Prediksi {external['predicted']} orang"],
         paths[external["image_id"]], 17),
        ("Pilihan akhir", [f"Model terpilih: {chosen}.pt", "Foto contoh CC BY 2.0; sumber dan analisis ada di laporan."], None, 15),
    ])
    for title, lines, panel, duration in scenes:
        frame = slide(title, lines, panel)
        for _ in range(duration * 12):
            writer.write(frame)
    writer.release()
    print(f"Created {VIDEO} ({sum(scene[3] for scene in scenes)} seconds)")


def main():
    metrics = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
    manifest = load_rows(DATA / "manifest.csv")
    examples = select_examples(metrics, load_rows(OUT / "per_image.csv"), manifest)
    chosen = metrics["chosen_model"]
    threshold = metrics[chosen]["threshold"]
    model = YOLO(chosen + ".pt")
    paths = {}
    for example in examples:
        image = cv2.imread(str(DATA / "images" / example["file_name"]))
        result = model.predict(image, imgsz=640, device="cpu", classes=[0], conf=0.001,
                               iou=0.7, max_det=300, retina_masks=True, verbose=False)[0]
        path = OUT / "examples" / f"{example['kind']}_{example['image_id']}.png"
        count = make_panel(image, result, threshold, example["ground_truth"], example["kind"], path)
        if count != int(example["predicted"]):
            raise RuntimeError("Example count differs from saved evaluation")
        paths[example["image_id"]] = path

    selected_ids = {int(x["image_id"]) for x in manifest}
    all_data = json.loads((DATA / "instances_val2017.json").read_text(encoding="utf-8"))
    counts = {x["id"]: 0 for x in all_data["images"]}
    crowd = set()
    for annotation in all_data["annotations"]:
        if annotation["category_id"] == 1:
            if annotation["iscrowd"]:
                crowd.add(annotation["image_id"])
            else:
                counts[annotation["image_id"]] += 1
    extra = next(x for x in sorted(all_data["images"], key=lambda x: x["id"])
                 if x["id"] not in selected_ids and x["id"] not in crowd
                 and x["license"] == 4 and counts[x["id"]] >= 2)
    external_path = DATA / "images" / extra["file_name"]
    if not external_path.exists():
        with urllib.request.urlopen(extra["coco_url"].replace("https://", "http://"), timeout=60) as response:
            external_path.write_bytes(response.read())
    image = cv2.imread(str(external_path))
    result = model.predict(image, imgsz=640, device="cpu", classes=[0], conf=0.001,
                           iou=0.7, max_det=300, retina_masks=True, verbose=False)[0]
    path = OUT / "examples" / f"Tambahan_{extra['id']}.png"
    predicted = make_panel(image, result, threshold, counts[extra["id"]], "Tambahan", path)
    external = {"image_id": extra["id"], "ground_truth": counts[extra["id"]],
                "predicted": predicted, "flickr_url": extra.get("flickr_url", ""),
                "license_id": extra["license"]}
    paths[extra["id"]] = path
    (OUT / "examples.json").write_text(json.dumps({"examples": examples, "external": external}, indent=2),
                                        encoding="utf-8")
    create_report(metrics, examples, external, paths)
    create_video(metrics, examples, external, paths)
    print(f"Created {REPORT}")


if __name__ == "__main__":
    main()
