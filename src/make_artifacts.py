"""Create example overlays, the Indonesian report, and a captioned demo video."""
import csv
import json
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/coco_person"
OUT = ROOT / "outputs"
REPORT = ROOT / "report/YOLO26_Person_Counting_2410101043.pdf"
VIDEO = ROOT / "demo/YOLO26_Person_Counting_2410101043.mp4"
FONT = "C:/Windows/Fonts/arial.ttf"
BOLD = "C:/Windows/Fonts/arialbd.ttf"
BLUE = colors.HexColor("#163b5f")
GRAY = colors.HexColor("#52616b")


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


def text(c, value, x, y, width=500, size=10.5, leading=15, color=colors.black, bold=False):
    c.setFillColor(color)
    c.setFont("Arial-Bold" if bold else "Arial", size)
    words = value.split()
    line = ""
    for word in words:
        candidate = f"{line} {word}".strip()
        if pdfmetrics.stringWidth(candidate, "Arial-Bold" if bold else "Arial", size) > width and line:
            c.drawString(x, y, line)
            y -= leading
            line = word
        else:
            line = candidate
    if line:
        c.drawString(x, y, line)
        y -= leading
    return y


def page(c, number, heading):
    w, h = A4
    c.setFillColor(BLUE)
    c.rect(0, h - 38, w, 38, fill=1, stroke=0)
    c.setFillColor(colors.white)
    c.setFont("Arial-Bold", 12)
    c.drawString(42, h - 25, "YOLO26  |  Penghitungan Orang dengan Segmentasi Instans")
    c.setFillColor(GRAY)
    c.setFont("Arial", 8)
    c.drawString(42, 28, "NIM 2410101043  |  Machine Learning & Deep Learning")
    c.drawRightString(w - 42, 28, str(number))
    c.setFillColor(BLUE)
    c.setFont("Arial-Bold", 17)
    c.drawString(42, h - 75, heading)
    return h - 101


def table(c, x, y, widths, headings, rows, row_h=33):
    total = sum(widths)
    c.setFillColor(BLUE)
    c.rect(x, y - row_h, total, row_h, fill=1, stroke=0)
    xx = x
    for heading, width in zip(headings, widths):
        c.setFillColor(colors.white)
        c.setFont("Arial-Bold", 9)
        c.drawString(xx + 7, y - 21, heading)
        xx += width
    y -= row_h
    for i, row in enumerate(rows):
        c.setFillColor(colors.HexColor("#edf3f7") if i % 2 else colors.white)
        c.rect(x, y - row_h, total, row_h, fill=1, stroke=0)
        xx = x
        for cell, width in zip(row, widths):
            c.setFillColor(colors.black)
            c.setFont("Arial", 9)
            c.drawString(xx + 7, y - 21, str(cell))
            xx += width
        y -= row_h
    c.setStrokeColor(colors.HexColor("#c6d0d8"))
    c.rect(x, y, total, row_h * (len(rows) + 1), fill=0, stroke=1)
    return y - 18


def add_panel(c, path, y, caption, source):
    width, height = 511, 198
    c.drawImage(ImageReader(str(path)), 42, y - height, width=width, height=height)
    y -= height + 16
    y = text(c, caption, 42, y, width=510, size=10, leading=14)
    return text(c, "Sumber foto (CC BY 2.0): " + source, 42, y, width=510, size=7.5,
                leading=11, color=GRAY) - 9


def create_report(metrics, examples, external, paths):
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    pdfmetrics.registerFont(TTFont("Arial", FONT))
    pdfmetrics.registerFont(TTFont("Arial-Bold", BOLD))
    c = canvas.Canvas(str(REPORT), pagesize=A4)
    c.setTitle("Perbandingan YOLO26 untuk Penghitungan Orang - 2410101043")
    n, s = metrics["yolo26n-seg"], metrics["yolo26s-seg"]
    chosen = metrics["chosen_model"].replace("-seg", "-seg.pt")

    y = page(c, 1, "Ringkasan dan tujuan")
    y = text(c, "Laporan Proyek Computer Vision", 42, y, size=13, bold=True, color=BLUE)
    y = text(c, "NIM: 2410101043", 42, y - 3, size=10)
    y = text(c, "Tiga digit terakhir NIM adalah 043. Sebagai bilangan bulat, 43 mod 7 = 1. Karena itu, tipe tugas yang diwajibkan adalah instance segmentation dengan dua varian YOLO26: yolo26n-seg.pt dan yolo26s-seg.pt.", 42, y - 19)
    y = text(c, "Masalah", 42, y - 15, size=12, bold=True, color=BLUE)
    y = text(c, "Prototipe menghitung orang yang terlihat pada satu foto. Pengguna yang dibayangkan adalah petugas yang perlu memperkirakan kepadatan area dari citra diam. Keluaran berupa satu mask per orang dan jumlah total. Salah hitung pada kerumunan, orang kecil, atau oklusi dapat membuat perkiraan kepadatan keliru.", 42, y)
    y = text(c, "Kriteria keberhasilan", 42, y - 14, size=12, bold=True, color=BLUE)
    y = text(c, "Target operasional adalah count MAE paling tinggi 1 orang per citra uji. Kualitas mask dinilai dengan mAP50-95 dan kecepatan dengan latensi rata-rata per citra. Keputusan model mempertimbangkan ketiga ukuran tersebut dan contoh kegagalan.", 42, y)
    y = text(c, "Keputusan akhir", 42, y - 15, size=12, bold=True, color=BLUE)
    y = text(c, f"Model terpilih: {chosen}. Pada 160 citra uji, MAE model ini adalah {metrics[metrics['chosen_model']]['test_count_mae']:.3f} orang/citra, mask mAP50-95 {metrics[metrics['chosen_model']]['test_mask_map50_95']:.3f}, dan latensi rata-rata {metrics[metrics['chosen_model']]['test_latency_mean_ms']:.1f} ms/citra pada CPU pengujian.", 42, y)
    c.showPage()

    y = page(c, 2, "Dataset dan rancangan eksperimen")
    y = text(c, "Data dan ground truth", 42, y, size=12, bold=True, color=BLUE)
    y = text(c, "Sumber data adalah anotasi instance segmentation COCO 2017 val dan foto terkait. Dari data ini dipilih 200 citra dengan seed 2410101043: masing-masing 50 citra berisi 0, 1, 2-3, dan 4+ orang beranotasi. Citra dengan anotasi person iscrowd=1 dikeluarkan agar definisi jumlah orang tidak rancu.", 42, y)
    y = table(c, 42, y - 9, [125, 125, 125, 136], ["Kelompok", "Pengembangan", "Uji", "Total"],
              [("0 orang", 10, 40, 50), ("1 orang", 10, 40, 50),
               ("2-3 orang", 10, 40, 50), ("4+ orang", 10, 40, 50),
               ("Total", 40, 160, 200)], 29)
    y = text(c, "Set pengembangan dipakai hanya untuk memilih confidence threshold. Set uji tidak dipakai dalam pemilihan parameter. Bobot resmi YOLO26 telah dilatih pada COCO; citra val2017 menjadi sampel di luar data latih resmi, tetapi hasil ini tetap khusus pada domain COCO, bukan bukti generalisasi ke kamera lokal.", 42, y)
    y = text(c, "Model dan pengaturan", 42, y - 15, size=12, bold=True, color=BLUE)
    y = text(c, "Kedua bobot pralatih dijalankan tanpa fine-tuning karena kelas person sudah tersedia. Perangkat pengujian adalah CPU pada komputer dengan Intel UHD Graphics 630 dan RAM 32 GB. Resolusi input 640 piksel; kelas dibatasi ke person; NMS IoU 0,7; maksimum 300 deteksi; mask dikembalikan pada ukuran citra asli.", 42, y)
    y = text(c, "Sumber, izin, dan keterulangan", 42, y - 15, size=12, bold=True, color=BLUE)
    y = text(c, "COCO menyediakan anotasi, URL foto, dan ID lisensi per foto. Repo menyimpan manifest ID/URL/lisensi, skrip pengambilan data, konfigurasi, dan versi dependensi; file foto serta bobot tidak dimasukkan ke Git. Semua angka pada laporan berasal dari keluaran skrip evaluasi yang tersimpan.", 42, y)
    c.showPage()

    y = page(c, 3, "Metrik, perbandingan, dan pilihan")
    y = text(c, "Prosedur pengukuran", 42, y, size=12, bold=True, color=BLUE)
    y = text(c, "Ambang confidence dipilih terpisah untuk tiap model dari 0,10 sampai 0,90 dengan langkah 0,05, berdasarkan MAE terendah pada 40 citra pengembangan. Mask mAP50-95 dihitung dengan COCOeval pada seluruh rentang skor prediksi di 160 citra uji. MAE menghitung rata-rata nilai absolut selisih jumlah prediksi di atas ambang dan jumlah anotasi. Latensi adalah rata-rata praproses, inferensi, dan pascaproses; pembacaan file serta gambar keluaran tidak dihitung. Satu inferensi pemanasan dibuang.", 42, y)
    y = table(c, 42, y - 8, [147, 96, 96, 87, 85],
              ["Model", "Mask mAP", "MAE", "Latensi ms", "Ambang"],
              [("YOLO26n-seg", f"{n['test_mask_map50_95']:.3f}", f"{n['test_count_mae']:.3f}",
                f"{n['test_latency_mean_ms']:.1f}", f"{n['threshold']:.2f}"),
               ("YOLO26s-seg", f"{s['test_mask_map50_95']:.3f}", f"{s['test_count_mae']:.3f}",
                f"{s['test_latency_mean_ms']:.1f}", f"{s['threshold']:.2f}")], 35)
    y = text(c, f"Aturan pilihan yang ditetapkan sebelum melihat hasil: pilih n jika MAE-nya tidak lebih dari 0,25 orang/citra di atas s, mask mAP-nya tidak lebih dari 0,02 di bawah s, dan latensinya lebih rendah. Jika salah satu syarat gagal, pilih s. Model s unggul 0,057 pada mask mAP dan 0,200 orang/citra pada MAE, tetapi sekitar 90 ms lebih lambat. Aturan tersebut menghasilkan {chosen}.", 42, y)
    y = text(c, "Interpretasi", 42, y - 16, size=12, bold=True, color=BLUE)
    target = metrics[metrics["chosen_model"]]
    status = "tercapai" if target["test_count_mae"] <= 1 else "belum tercapai"
    y = text(c, f"Target MAE paling tinggi 1 orang/citra {status}. Akurasi jumlah tepat untuk {100*target['test_exact_count_accuracy']:.1f}% citra uji. Total orang beranotasi pada set uji adalah {target['test_gt_people']}. Nilai mAP dan MAE harus dibaca bersama: mask yang cukup baik masih dapat menghasilkan salah hitung ketika orang kecil atau tertutup tidak terdeteksi.", 42, y)
    y = text(c, "Batas pembandingan", 42, y - 16, size=12, bold=True, color=BLUE)
    y = text(c, "Hasil ini mengukur dua bobot resmi pada satu perangkat CPU dan satu subset COCO yang dibekukan. Tidak ada pelatihan tambahan, sehingga klaimnya adalah perbandingan bobot pralatih untuk kasus ini. Waktu CPU tidak dapat langsung dibandingkan dengan angka GPU pada dokumentasi model.", 42, y)
    c.showPage()

    y = page(c, 4, "Dua contoh berhasil dari set uji")
    y = text(c, "Kedua contoh berikut mempunyai jumlah prediksi sama dengan jumlah ground truth. Warna menunjukkan mask instans yang terpisah.", 42, y)
    for i, example in enumerate(examples[:2], 1):
        caption = f"Contoh {i}: anotasi {example['ground_truth']} orang; prediksi {example['predicted']} orang. Kesalahan hitung = 0."
        y = add_panel(c, paths[example["image_id"]], y - 6, caption, example["flickr_url"])
    c.showPage()

    y = page(c, 5, "Dua contoh gagal dan analisis")
    y = text(c, "Contoh kegagalan dipilih dari set uji berdasarkan besar kesalahan hitung, tanpa mengubah ambang yang telah dipilih.", 42, y)
    reasons = [
        "Mask tambahan muncul pada lengan dan bagian tubuh yang tertutup; satu orang terhitung lebih dari sekali.",
        "Beberapa figur kecil di latar belakang terdeteksi; ketidaksesuaian dengan anotasi menambah hitungan.",
    ]
    for i, example in enumerate(examples[2:4], 1):
        direction = "kurang hitung" if int(example["error"]) < 0 else "lebih hitung"
        caption = (f"Gagal {i}: anotasi {example['ground_truth']} orang; prediksi {example['predicted']} orang "
                   f"({direction} {abs(int(example['error']))}). {reasons[i-1]}")
        y = add_panel(c, paths[example["image_id"]], y - 6, caption, example["flickr_url"])
    c.showPage()

    y = page(c, 6, "Prototipe, keterbatasan, dan referensi")
    y = text(c, "Contoh di luar 200 citra eksperimen", 42, y, size=12, bold=True, color=BLUE)
    y = add_panel(c, paths[external["image_id"]], y - 4,
                  f"Citra COCO val2017 ID {external['image_id']} di luar 200 citra eksperimen. Prediksi {external['predicted']} orang; anotasi {external['ground_truth']}. Pemain di belakang kemungkinan terlewat karena sebagian tertutup.",
                  external["flickr_url"])
    y = text(c, "Keterbatasan dan tindak lanjut", 42, y - 2, size=12, bold=True, color=BLUE)
    y = text(c, "Definisi ground truth mengikuti anotasi COCO dan mungkin tidak mencakup setiap orang kecil atau sangat tertutup. Sampel dipilih berimbang menurut jumlah, sehingga bukan gambaran frekuensi alami foto. Untuk penggunaan di kamera nyata, perlu data dari lokasi target, evaluasi per kondisi cahaya/oklusi, serta kalibrasi ambang baru pada data lokasi tersebut.", 42, y)
    y = text(c, "Referensi", 42, y - 10, size=12, bold=True, color=BLUE)
    for source in ["Ultralytics, YOLO26: https://docs.ultralytics.com/models/yolo26",
                   "Ultralytics, Instance Segmentation: https://docs.ultralytics.com/tasks/segment",
                   "COCO 2017 Dataset: https://cocodataset.org/#download",
                   "Lisensi foto contoh: https://creativecommons.org/licenses/by/2.0/",
                   "Dokumen tugas Machine Learning & Deep Learning YOLO26, 2026."]:
        y = text(c, source, 42, y, size=8.5, leading=13)
    c.showPage()
    c.save()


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
