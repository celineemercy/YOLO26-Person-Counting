"""Produce the formal eight-page Times New Roman assignment report."""
import csv
import json
from collections import defaultdict
from pathlib import Path

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
REPORT = ROOT / "report/YOLO26_Person_Counting_2410101043.pdf"
FONT_DIR = Path("C:/Windows/Fonts")
DRIVE_URL = "https://drive.google.com/drive/folders/1BEr1t7GYK-sce54F5MpXO_BcFCeazdsL?usp=drive_link"
GITHUB_URL = "https://github.com/celineemercy/yolo26-person-counting-2410101043"
PAGE_W, PAGE_H = A4
LEFT, RIGHT = 56, PAGE_W - 56
TEXT_W = RIGHT - LEFT
INK = colors.HexColor("#202020")
MUTED = colors.HexColor("#555555")
RULE = colors.HexColor("#aaaaaa")


def register_fonts():
    for name, filename in (("TimesNewRoman", "times.ttf"),
                           ("TimesNewRoman-Bold", "timesbd.ttf"),
                           ("TimesNewRoman-Italic", "timesi.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(FONT_DIR / filename)))


def wrapped(c, value, y, *, x=LEFT, width=TEXT_W, size=11.5, leading=16.3,
            font="TimesNewRoman", color=INK, after=7):
    """Draw a paragraph and return the next baseline."""
    c.setFont(font, size)
    c.setFillColor(color)
    line = ""
    for word in str(value).split():
        candidate = (line + " " + word).strip()
        if line and pdfmetrics.stringWidth(candidate, font, size) > width:
            c.drawString(x, y, line)
            y -= leading
            line = word
        else:
            line = candidate
    if line:
        c.drawString(x, y, line)
        y -= leading
    return y - after


def heading(c, label, y, *, size=14):
    c.setFont("TimesNewRoman-Bold", size)
    c.setFillColor(INK)
    c.drawString(LEFT, y, label)
    return y - 23


def bullet(c, label, y):
    c.setFont("TimesNewRoman", 12)
    c.drawString(LEFT + 7, y, "•")
    return wrapped(c, label, y, x=LEFT + 21, width=TEXT_W - 21, after=4)


def page_start(c, number, title):
    c.setStrokeColor(RULE)
    c.setLineWidth(0.7)
    c.line(LEFT, PAGE_H - 49, RIGHT, PAGE_H - 49)
    c.setFont("TimesNewRoman", 9)
    c.setFillColor(MUTED)
    c.drawString(LEFT, PAGE_H - 38, "Laporan Proyek Computer Vision dengan YOLO26")
    c.drawRightString(RIGHT, PAGE_H - 38, "NIM 2410101043")
    c.setFillColor(INK)
    c.setFont("TimesNewRoman-Bold", 17)
    c.drawString(LEFT, PAGE_H - 82, title)
    c.setStrokeColor(RULE)
    c.line(LEFT, 47, RIGHT, 47)
    c.setFont("TimesNewRoman", 9)
    c.setFillColor(MUTED)
    c.drawString(LEFT, 33, "Celine Mercy Taasiringan  |  2026")
    c.drawRightString(RIGHT, 33, f"{number} / 8")
    return PAGE_H - 108


def finish(c, y, label):
    if y < 65:
        raise RuntimeError(f"Content overflow on {label}: final y={y:.1f}")
    c.showPage()


def draw_table(c, headers, rows, widths, y, *, row_h=27, font_size=10.2):
    total = sum(widths)
    assert abs(total - TEXT_W) < 2
    c.setStrokeColor(RULE)
    c.setFillColor(colors.HexColor("#eeeeee"))
    c.rect(LEFT, y - row_h, total, row_h, fill=1, stroke=1)
    x = LEFT
    for header, width in zip(headers, widths):
        c.setFont("TimesNewRoman-Bold", font_size)
        c.setFillColor(INK)
        c.drawString(x + 6, y - 17, str(header))
        x += width
    y -= row_h
    for row_index, row in enumerate(rows):
        c.setFillColor(colors.white if row_index % 2 == 0 else colors.HexColor("#f7f7f7"))
        c.rect(LEFT, y - row_h, total, row_h, fill=1, stroke=1)
        x = LEFT
        for cell, width in zip(row, widths):
            c.setFont("TimesNewRoman", font_size)
            c.setFillColor(INK)
            c.drawString(x + 6, y - 17, str(cell))
            x += width
        y -= row_h
    return y - 17


def draw_example(c, example, y, number, path, analysis):
    c.setFont("TimesNewRoman-Bold", 11)
    c.setFillColor(INK)
    c.drawString(LEFT, y, f"Gambar {number}. Citra COCO ID {example['image_id']}")
    y -= 17
    c.setFont("TimesNewRoman-Bold", 9.8)
    c.drawString(LEFT + 4, y, "Citra masukan")
    c.drawString(LEFT + TEXT_W / 2 + 9, y, "Mask dan prediksi")
    y -= 5
    # Remove the OpenCV UI label strip; every word visible in the report uses TNR.
    image = Image.open(path).convert("RGB").crop((0, 55, 1160, 450))
    figure_h = 165
    c.drawImage(ImageReader(image), LEFT, y - figure_h, width=TEXT_W, height=figure_h)
    y -= figure_h + 12
    y = wrapped(c, f"Anotasi {example['ground_truth']} orang; prediksi {example['predicted']} orang. {analysis}",
                y, size=10.5, leading=14.2, after=2)
    y = wrapped(c, f"Sumber foto: {example['flickr_url']} (CC BY 2.0)", y,
                size=8.4, leading=11, color=MUTED, after=14)
    return y


def add_link(c, label, url, y):
    c.setFont("TimesNewRoman-Bold", 11)
    c.setFillColor(INK)
    c.drawString(LEFT, y, label)
    y -= 15
    display = url.replace("?usp=drive_link", "")
    # URLs may exceed the margin. Split at path boundaries and keep both lines clickable.
    if pdfmetrics.stringWidth(display, "TimesNewRoman", 9.7) > TEXT_W:
        head, tail = display.rsplit("/", 1)
        parts = [head + "/", tail]
    else:
        parts = [display]
    for part in parts:
        c.setFont("TimesNewRoman", 9.7)
        c.setFillColor(colors.HexColor("#1c4e74"))
        c.drawString(LEFT, y, part)
        c.linkURL(url, (LEFT, y - 3, LEFT + pdfmetrics.stringWidth(part, "TimesNewRoman", 9.7), y + 11),
                  relative=0)
        y -= 13
    return y - 6


def group_mae(per_image, manifest):
    strata = {int(r["image_id"]): r["stratum"] for r in manifest}
    grouped = defaultdict(list)
    for row in per_image:
        grouped[(row["model"], strata[int(row["image_id"])] )].append(abs(int(row["error"])))
    return {key: sum(values) / len(values) for key, values in grouped.items()}


def create_report(metrics, examples, external, paths):
    register_fonts()
    manifest = list(csv.DictReader((OUT / "manifest.csv").open(newline="", encoding="utf-8")))
    per_image = list(csv.DictReader((OUT / "per_image.csv").open(newline="", encoding="utf-8")))
    strata_mae = group_mae(per_image, manifest)
    n, s = metrics["yolo26n-seg"], metrics["yolo26s-seg"]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(REPORT), pagesize=A4)
    c.setTitle("Perbandingan YOLO26 untuk Segmentasi dan Penghitungan Orang")
    c.setAuthor("Celine Mercy Taasiringan")
    c.setSubject("Laporan proyek Machine Learning dan Deep Learning, NIM 2410101043")

    # Page 1: formal title and abstract.
    y = page_start(c, 1, "Perbandingan YOLO26 untuk Penghitungan Orang")
    y = wrapped(c, "Analisis segmentasi instans, kesalahan jumlah, dan latensi pada citra COCO 2017",
                y, size=12.5, font="TimesNewRoman-Italic", after=15)
    y = wrapped(c, "Nama: Celine Mercy Taasiringan     NIM: 2410101043", y, size=11.5, after=5)
    y = wrapped(c, "Mata kuliah: Machine Learning dan Deep Learning     Tahun: 2026", y, after=20)
    y = heading(c, "Abstrak", y)
    y = wrapped(c, "Tiga digit terakhir NIM adalah 043; 43 mod 7 = 1, sehingga tugas ini menggunakan segmentasi instans. Penelitian terapan ini membandingkan bobot pralatih YOLO26n-seg dan YOLO26s-seg untuk menghitung orang yang terlihat pada satu foto. Sebanyak 200 citra COCO 2017 dipilih secara berimbang menurut jumlah orang. Empat puluh citra digunakan untuk memilih ambang kepercayaan dan 160 citra yang terpisah digunakan untuk evaluasi akhir. Kualitas mask diukur dengan mAP50-95, akurasi jumlah dengan mean absolute error (MAE), dan efisiensi dengan latensi praproses, inferensi, serta pascaproses pada CPU yang sama.", y)
    y = wrapped(c, f"YOLO26s-seg memperoleh mask mAP50-95 {s['test_mask_map50_95']:.3f} dan count MAE {s['test_count_mae']:.3f} orang/citra, dibanding {n['test_mask_map50_95']:.3f} dan {n['test_count_mae']:.3f} untuk YOLO26n-seg. Model n lebih cepat ({n['test_latency_mean_ms']:.1f} versus {s['test_latency_mean_ms']:.1f} ms/citra), tetapi s dipilih karena peningkatan kualitas mask dan penurunan besaran kesalahan jumlah. Keunggulan s terutama terlihat pada citra berisi empat orang atau lebih. Kedua model masih dapat salah menghitung ketika tubuh tertutup atau figur kecil muncul di latar belakang.", y, after=17)
    y = wrapped(c, "Kata kunci: YOLO26, segmentasi instans, penghitungan orang, COCO 2017, mAP, MAE.",
                y, size=10.5, font="TimesNewRoman-Italic", after=23)
    y = heading(c, "Ringkasan hasil", y)
    y = draw_table(c, ["Varian", "Mask mAP50-95", "Count MAE", "Latensi"],
                   [["YOLO26n-seg", "0.466", "0.731", "105.3 ms"],
                    ["YOLO26s-seg", "0.523", "0.531", "195.2 ms"]],
                   [135, 125, 110, TEXT_W - 370], y, row_h=29)
    finish(c, y, "page 1")

    # Page 2: problem and objective.
    y = page_start(c, 2, "1. Pendahuluan dan rumusan masalah")
    y = heading(c, "1.1 Latar belakang", y)
    y = wrapped(c, "Menghitung orang secara manual dari foto memerlukan perhatian tinggi ketika objek saling menutupi atau berukuran kecil. Segmentasi instans menghasilkan mask untuk setiap orang, sehingga keluaran dapat diperiksa secara visual dan jumlah dapat diperoleh dari banyaknya instans yang terdeteksi. Prototipe yang dibuat di sini ditujukan untuk estimasi kepadatan area dari citra diam, misalnya dokumentasi ruang publik. Hasilnya bukan ukuran keselamatan atau kapasitas ruang yang siap dipakai tanpa verifikasi manusia.", y)
    y = heading(c, "1.2 Pengguna, masukan, dan keluaran", y)
    y = bullet(c, "Pengguna yang dibayangkan: petugas yang memeriksa foto area dan membutuhkan perkiraan jumlah orang.", y)
    y = bullet(c, "Masukan: satu citra RGB. Keluaran: mask berwarna untuk tiap instans person dan jumlah prediksi.", y)
    y = bullet(c, "Kesalahan paling berdampak: orang tidak terdeteksi sehingga kepadatan diremehkan; duplikasi mask dapat membesarkan hitungan.", y)
    y = heading(c, "1.3 Pertanyaan dan kriteria keberhasilan", y)
    y = wrapped(c, "Pertanyaan utama adalah varian YOLO26 mana yang lebih sesuai untuk prototipe pada perangkat pengujian yang tersedia. Kriteria operasionalnya ialah count MAE tidak melebihi satu orang per citra uji. Mask mAP50-95 dipakai untuk mengukur ketepatan instans, sedangkan latensi rata-rata dipakai untuk menilai biaya komputasi. Keputusan akhir mempertimbangkan ketiganya dan analisis kegagalan, bukan satu angka saja.", y)
    y = heading(c, "1.4 Ruang lingkup", y)
    y = wrapped(c, "Penelitian menggunakan bobot resmi pralatih tanpa fine-tuning karena kelas person sudah terdapat pada data pralatih COCO. Pengamatan dibatasi pada citra diam dan subset COCO 2017 yang dipilih secara deterministik. Penghitungan orang yang melintasi garis pada video tidak diuji; hal itu adalah masalah berbeda yang memerlukan tracking dan aturan hitung lintasan.", y)
    finish(c, y, "page 2")

    # Page 3: data provenance and selection.
    y = page_start(c, 3, "2. Dataset dan ground truth")
    y = heading(c, "2.1 Sumber dan anotasi", y)
    y = wrapped(c, "Dataset berasal dari COCO 2017 val2017 dan berkas instances_val2017.json resmi. Setiap citra memiliki ID, URL sumber, ID lisensi, serta anotasi instans berupa kategori, mask, dan penanda iscrowd. Kategori person bernomor 1 dalam anotasi COCO. Jumlah acuan dihitung dari anotasi person non-crowd per citra. Foto yang memuat anotasi person iscrowd=1 dikeluarkan agar satu region kerumunan tidak disalahartikan sebagai satu orang.", y)
    y = heading(c, "2.2 Pengambilan sampel dan pemisahan", y)
    y = wrapped(c, "Dengan seed 2410101043, dipilih 50 citra untuk setiap kelompok jumlah: 0, 1, 2-3, dan 4+ orang. Di setiap kelompok, 10 citra ditetapkan sebagai data pengembangan dan 40 citra sebagai data uji. Totalnya 40 citra pengembangan dan 160 citra uji. ID, URL, lisensi, kelompok, dan split disimpan dalam manifest.csv sehingga pemilihan dapat diulang. Pemisahan pada tingkat citra mencegah satu citra berada di kedua split.", y)
    y = draw_table(c, ["Jumlah orang", "Pengembangan", "Uji", "Total"],
                   [["0", "10", "40", "50"], ["1", "10", "40", "50"],
                    ["2-3", "10", "40", "50"], ["4+", "10", "40", "50"],
                    ["Total", "40", "160", "200"]],
                   [130, 135, 100, TEXT_W - 365], y, row_h=26)
    y = heading(c, "2.3 Validitas dan izin penggunaan", y)
    y = wrapped(c, "Bobot resmi telah dilatih pada COCO, sedangkan citra yang dipakai berasal dari bagian validasi 2017, sehingga tidak sama dengan citra train2017 resmi. Namun, hasil ini tetap mengukur domain COCO dan bukan jaminan kinerja pada kamera lokal. Pengambilan sampel yang berimbang juga mengubah frekuensi alami jumlah orang: MAE yang dilaporkan adalah MAE pada sampel berimbang tersebut. Hanya foto dengan lisensi CC BY 2.0 yang dipakai sebagai ilustrasi publik; URL sumber dicantumkan pada tiap gambar. Dataset mentah dan bobot model tidak didistribusikan dalam repositori.", y)
    finish(c, y, "page 3")

    # Page 4: implementation and evaluation protocol.
    y = page_start(c, 4, "3. Metode dan prosedur evaluasi")
    y = heading(c, "3.1 Implementasi prototipe", y)
    y = wrapped(c, "Dua model yang dibandingkan adalah yolo26n-seg.pt dan yolo26s-seg.pt. Keduanya menerima citra dengan ukuran input 640 piksel dan hanya mengeluarkan kelas person. Pengaturan pascaproses yang sama digunakan pada kedua model: NMS IoU 0,7, maksimum 300 deteksi, dan mask dikembalikan pada resolusi citra asal. Jumlah orang dihitung sebagai banyaknya prediksi person dengan skor kepercayaan melampaui ambang model. Program predict.py menerima foto baru dan menghasilkan panel citra masukan, mask, serta jumlah.", y)
    y = heading(c, "3.2 Pemilihan ambang tanpa kebocoran uji", y)
    y = wrapped(c, "Kedua model dijalankan terlebih dahulu pada 40 citra pengembangan. Ambang kepercayaan dicari pada nilai 0,10 sampai 0,90 dengan langkah 0,05. Untuk setiap model dipilih nilai dengan MAE pengembangan terendah; jika seri, dipilih nilai yang lebih rendah. Ambang yang diperoleh adalah 0,30 untuk n dan 0,25 untuk s. Setelah itu ambang dibekukan; citra uji tidak digunakan untuk memilih atau mengubah parameter.", y)
    y = heading(c, "3.3 Definisi metrik", y)
    y = bullet(c, "Mask mAP50-95: rata-rata average precision mask person pada ambang IoU 0,50 sampai 0,95 menurut COCOeval; seluruh rentang skor prediksi digunakan.", y)
    y = bullet(c, "Count MAE: rata-rata |jumlah prediksi - jumlah anotasi| pada 160 citra uji setelah ambang kepercayaan diterapkan.", y)
    y = bullet(c, "Akurasi jumlah tepat: proporsi citra yang memiliki jumlah prediksi sama persis dengan anotasi.", y)
    y = bullet(c, "Latensi: rata-rata durasi praproses + inferensi + pascaproses per citra. Pembacaan file, inisialisasi model, dan visualisasi dikeluarkan; satu inferensi pemanasan dibuang.", y)
    y = heading(c, "3.4 Lingkungan pengujian", y)
    y = wrapped(c, "Eksperimen dijalankan pada komputer dengan CPU, RAM sekitar 32 GB, dan Intel UHD Graphics 630. Paket utama meliputi Python 3.13, Ultralytics 8.4.219, PyTorch 2.15.0+cpu, serta pycocotools 2.0.11. Versi lengkap, checksum arsip anotasi dan bobot, manifest, prediksi per citra, dan skrip evaluasi tersedia bersama kode agar prosedur dapat diulang.", y)
    finish(c, y, "page 4")

    # Page 5: findings and decision.
    y = page_start(c, 5, "4. Hasil dan pemilihan model")
    y = heading(c, "4.1 Hasil utama pada 160 citra uji", y)
    y = draw_table(c, ["Model", "mAP50-95", "MAE", "Tepat", "ms/citra"],
                   [["YOLO26n-seg", f"{n['test_mask_map50_95']:.3f}", f"{n['test_count_mae']:.3f}",
                     f"{100*n['test_exact_count_accuracy']:.1f}%", f"{n['test_latency_mean_ms']:.1f}"],
                    ["YOLO26s-seg", f"{s['test_mask_map50_95']:.3f}", f"{s['test_count_mae']:.3f}",
                     f"{100*s['test_exact_count_accuracy']:.1f}%", f"{s['test_latency_mean_ms']:.1f}"]],
                   [122, 100, 77, 85, TEXT_W - 384], y, row_h=31)
    y = wrapped(c, "Semua model diuji pada citra, perangkat, dan ukuran input yang sama. Total orang beranotasi pada set uji adalah 437. Model s menaikkan mask mAP50-95 sebesar 0,057 dan menurunkan MAE sebesar 0,200 orang/citra, tetapi latensinya sekitar 90 ms/citra lebih tinggi. Angka latensi ini khusus untuk CPU pengujian dan tidak sebanding langsung dengan benchmark GPU.", y)
    y = heading(c, "4.2 Kesalahan menurut kepadatan citra", y)
    order = ("0", "1", "2-3", "4+")
    y = draw_table(c, ["Orang/citra", "Citra uji", "MAE n", "MAE s"],
                   [[group, "40", f"{strata_mae[('yolo26n-seg', group)]:.3f}",
                     f"{strata_mae[('yolo26s-seg', group)]:.3f}"] for group in order],
                   [133, 116, 115, TEXT_W - 364], y, row_h=27)
    y = wrapped(c, "Perbedaan utama terletak pada kelompok 4+ orang: MAE s 1,325 dan n 2,300. Pada kelompok 0, 1, dan 2-3 orang, n sedikit lebih baik. Proporsi citra dengan jumlah tepat juga sedikit lebih tinggi pada n (68,1% versus 66,9%), tetapi kesalahan n pada citra ramai lebih besar, sehingga MAE keseluruhannya lebih buruk. Kriteria keberhasilan MAE paling tinggi satu orang/citra tercapai oleh kedua model pada sampel uji berimbang.", y)
    y = heading(c, "4.3 Keputusan", y)
    y = wrapped(c, "Aturan yang ditetapkan sebelum evaluasi memilih n hanya bila MAE-nya tidak lebih dari 0,25 di atas s, mask mAP-nya tidak lebih dari 0,02 di bawah s, dan latensinya lebih rendah. Selisih mAP sebesar 0,057 melampaui toleransi kualitas tersebut. Karena itu, yolo26s-seg.pt dipilih untuk prototipe, dengan biaya latensi yang dilaporkan secara terbuka.", y)
    finish(c, y, "page 5")

    # Page 6: successes.
    y = page_start(c, 6, "5. Analisis dua contoh berhasil")
    y = wrapped(c, "Kedua citra berikut berasal dari set uji dan memiliki jumlah prediksi sama dengan anotasi. Kesesuaian jumlah tidak otomatis berarti setiap batas mask sempurna; karena itu mask ditampilkan agar keluaran dapat diperiksa.", y, after=12)
    y = draw_example(c, examples[0], y, "1", paths[examples[0]["image_id"]],
                     "Sepuluh orang dalam foto kelompok dikenali dengan mask yang terpisah meskipun posisi tubuh berdekatan.")
    y = draw_example(c, examples[1], y, "2", paths[examples[1]["image_id"]],
                     "Tujuh pemain tetap terhitung ketika beberapa tangan dan tubuh saling tumpang tindih.")
    finish(c, y, "page 6")

    # Page 7: failures.
    y = page_start(c, 7, "6. Analisis dua contoh gagal")
    y = wrapped(c, "Dua kesalahan dari set uji dipilih berdasarkan besar selisih jumlah, dengan ambang prediksi yang sudah dibekukan. Penyebab berikut merupakan interpretasi visual atas mask, bukan pembuktian kausal dari satu gambar.", y, after=12)
    y = draw_example(c, examples[2], y, "3", paths[examples[2]["image_id"]],
                     "Prediksi lebih dua orang. Mask tambahan muncul pada lengan dan bagian tubuh yang tertutup; satu orang kemungkinan terhitung lebih dari sekali. Dampaknya, estimasi kepadatan menjadi terlalu tinggi.")
    y = draw_example(c, examples[3], y, "4", paths[examples[3]["image_id"]],
                     "Prediksi lebih dua orang. Beberapa figur kecil di latar belakang terdeteksi; ketidaksesuaian dengan anotasi menambah hitungan. Pemeriksaan mask dan acuan manual diperlukan pada foto ramai.")
    finish(c, y, "page 7")

    # Page 8: external sample, limitations, references, and support links.
    y = page_start(c, 8, "7. Prototipe, kesimpulan, dan lampiran digital")
    y = wrapped(c, "Prototipe juga dijalankan pada citra COCO val2017 ID 872 yang tidak termasuk dalam 200 citra eksperimen. Model memprediksi satu orang, sementara anotasi berisi dua orang. Orang di belakang kemungkinan terlewat karena sebagian tubuhnya tertutup. Contoh ini mengingatkan bahwa MAE rata-rata yang rendah tidak meniadakan kegagalan pada foto tertentu.", y, after=8)
    c.setFont("TimesNewRoman-Bold", 10.5)
    c.setFillColor(INK)
    c.drawString(LEFT, y, "Gambar 5. Uji prototipe pada citra tambahan")
    y -= 15
    c.drawString(LEFT + 4, y, "Citra masukan")
    c.drawString(LEFT + TEXT_W / 2 + 9, y, "Mask dan prediksi")
    y -= 5
    extra_image = Image.open(paths[external["image_id"]]).convert("RGB").crop((0, 55, 1160, 450))
    c.drawImage(ImageReader(extra_image), LEFT, y - 115, width=TEXT_W, height=115)
    y -= 126
    y = wrapped(c, f"Sumber foto: {external['flickr_url']} (CC BY 2.0)", y,
                size=8.4, leading=11, color=MUTED, after=7)
    y = heading(c, "7.1 Keterbatasan dan tindak lanjut", y)
    y = wrapped(c, "Definisi jumlah mengikuti anotasi COCO, yang dapat berbeda dari pengamatan manusia untuk orang sangat kecil atau tertutup. Sampel yang berimbang tidak mencerminkan frekuensi alami foto. Tidak ada pengujian lintas kamera atau lokasi dan tidak dilakukan fine-tuning. Untuk penggunaan nyata, kumpulkan foto lokasi target dengan izin yang sesuai, evaluasi terpisah menurut kepadatan, cahaya, dan oklusi, lalu kalibrasi ambang hanya pada data pengembangan lokasi tersebut.", y)
    y = heading(c, "7.2 Kesimpulan", y)
    y = wrapped(c, "YOLO26s-seg adalah pilihan untuk prototipe penghitungan orang pada pengujian ini karena mask mAP50-95 dan count MAE lebih baik, terutama pada citra ramai. YOLO26n-seg tetap relevan jika batas waktu inferensi lebih ketat. Hasil perlu diverifikasi kembali sebelum dipakai di luar domain COCO.", y)
    y = heading(c, "7.3 Kode, data pendukung, dan demo", y)
    y = add_link(c, "Repositori kode dan hasil evaluasi (publik)", GITHUB_URL, y)
    y = add_link(c, "Folder Google Drive untuk kode, laporan, keluaran, dan video", DRIVE_URL, y)
    y = heading(c, "Referensi", y, size=12.5)
    for source in ("Ultralytics. YOLO26 Model Documentation. docs.ultralytics.com/models/yolo26/.",
                   "Ultralytics. Instance Segmentation Guide. docs.ultralytics.com/tasks/segment/.",
                   "COCO Consortium. COCO 2017 Dataset. cocodataset.org/#download.",
                   "Creative Commons. Attribution 2.0 Generic License. creativecommons.org/licenses/by/2.0/.",
                   "Dokumen tugas Proyek Computer Vision dengan YOLO26, 2026."):
        y = wrapped(c, source, y, size=9.8, leading=12.3, after=2)
    finish(c, y, "page 8")
    c.save()
    return REPORT


if __name__ == "__main__":
    metrics = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
    details = json.loads((OUT / "examples.json").read_text(encoding="utf-8"))
    examples = details["examples"]
    external = details["external"]
    paths = {row["image_id"]: OUT / "examples" / f"{row['kind']}_{row['image_id']}.png"
             for row in examples}
    paths[external["image_id"]] = OUT / "examples" / f"Tambahan_{external['image_id']}.png"
    print(create_report(metrics, examples, external, paths))
