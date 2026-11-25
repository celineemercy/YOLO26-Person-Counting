"""Create a reproducible, balanced COCO 2017 person-counting subset."""
import argparse
import csv
import json
import random
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

SEED = 2410101043
STRATA = ("0", "1", "2-3", "4+")


def stratum(count):
    return "0" if count == 0 else "1" if count == 1 else "2-3" if count <= 3 else "4+"


def download_image(item, directory):
    destination = directory / item["file_name"]
    if destination.is_file() and destination.stat().st_size > 0:
        return
    url = item["coco_url"].replace("https://", "http://")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=40) as response:
                content = response.read()
            if len(content) < 1000:
                raise ValueError("image download is unexpectedly small")
            destination.write_bytes(content)
            return
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", default="data/raw/annotations_trainval2017.zip")
    parser.add_argument("--output", default="data/coco_person")
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.archive) as archive:
        name = "annotations/instances_val2017.json"
        raw = archive.read(name)
    annotations = json.loads(raw)
    (out / "instances_val2017.json").write_bytes(raw)
    person_id = next(x["id"] for x in annotations["categories"] if x["name"] == "person")
    counts = {image["id"]: 0 for image in annotations["images"]}
    crowd_images = set()
    for annotation in annotations["annotations"]:
        if annotation["category_id"] != person_id:
            continue
        if annotation["iscrowd"]:
            crowd_images.add(annotation["image_id"])
        else:
            counts[annotation["image_id"]] += 1

    groups = {key: [] for key in STRATA}
    for image in annotations["images"]:
        if image["id"] not in crowd_images:
            groups[stratum(counts[image["id"]])].append(image)
    rng = random.Random(SEED)
    manifest = []
    for group in STRATA:
        candidates = sorted(groups[group], key=lambda x: x["id"])
        if len(candidates) < 50:
            raise RuntimeError(f"Only {len(candidates)} eligible images in stratum {group}; need 50")
        chosen = rng.sample(candidates, 50)
        rng.shuffle(chosen)
        for index, image in enumerate(chosen):
            manifest.append({
                "image_id": image["id"], "file_name": image["file_name"],
                "split": "dev" if index < 10 else "test", "stratum": group,
                "person_count": counts[image["id"]], "coco_url": image["coco_url"],
                "flickr_url": image.get("flickr_url", ""), "license_id": image["license"],
            })
    manifest.sort(key=lambda x: x["image_id"])
    with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=manifest[0].keys())
        writer.writeheader()
        writer.writerows(manifest)
    (out / "selection.json").write_text(json.dumps({
        "seed": SEED, "person_category_id": person_id, "selected": len(manifest),
        "dev": 40, "test": 160, "per_stratum": 50,
        "strata": list(STRATA), "excluded": "all images with iscrowd=1 person annotations",
        "licenses": annotations["licenses"],
    }, indent=2), encoding="utf-8")
    image_dir = out / "images"
    image_dir.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(download_image, item, image_dir) for item in manifest]
        for future in as_completed(futures):
            future.result()
    print(f"Prepared {len(manifest)} images: 40 dev and 160 test in {out}")


if __name__ == "__main__":
    main()
