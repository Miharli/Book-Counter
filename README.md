# Book Counter

Program untuk **menghitung jumlah punggung buku di rak perpustakaan** dari foto atau kamera langsung, dengan computer vision. Fokus proyek ini adalah membandingkan beberapa pendekatan yang **tidak membutuhkan data training**, lalu melihat sejauh mana batasnya.

> Nama, mata kuliah, dan dosen: *(isi sendiri)*

## Metode yang tersedia

| Metode | Perlu training? | Cara kerja singkat |
|---|---|---|
| `edge` | Tidak | Deteksi tepi vertikal (Sobel) lalu mencari puncak pada profil kolom untuk menemukan batas antar buku |
| `yoloworld` | Tidak | YOLO-World (open-vocabulary): mendeteksi "book" lewat prompt teks, lalu kotak disaring khusus rak buku |
| `yoloworld-sam` | Tidak | Kotak dari YOLO-World dijadikan petunjuk untuk SAM agar menghasilkan mask yang mengikuti bentuk dan kemiringan buku |
| `yolo` | Ya / model siap pakai | Model YOLO terlatih (bobot sendiri, atau model COCO bawaan dengan `--coco-book`) |
| `seg` | Ya | Model segmentasi (`-seg`) atau kotak miring (`-obb`) hasil training sendiri |

## Instalasi

Butuh Python 3.9 atau lebih baru.

```bash
# 1. buat dan aktifkan virtual environment
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows

# 2. pasang dependensi
pip install -r requirements.txt
```

Bobot model (`yolov8s-worldv2.pt`, `mobile_sam.pt`, `sam_b.pt`, `yolo11s.pt`) **terunduh otomatis** saat pertama kali dipakai, jadi run pertama butuh internet. Metode `edge` tidak membutuhkan model.

Jika punya GPU NVIDIA, pasang PyTorch versi CUDA terlebih dahulu dari pytorch.org sebelum menjalankan `pip install -r requirements.txt`.

## Cara memakai

```bash
# Foto tunggal
python book_counter.py --source rak.jpg --method yoloworld

# Kamera langsung (0 = kamera bawaan)
python book_counter.py --source 0 --method yoloworld

# YOLO-World + SAM (mask mengikuti kemiringan buku)
python book_counter.py --source rak.jpg --method yoloworld-sam
python book_counter.py --source rak.jpg --method yoloworld-sam --sam-weights sam_b.pt

# Metode edge (akan diminta menarik kotak di sekitar satu baris rak, lalu ENTER)
python book_counter.py --source rak.jpg --method edge

# Model hasil training sendiri
python book_counter.py --source rak.jpg --method yolo --weights best.pt
python book_counter.py --source rak.jpg --method seg  --weights best-seg.pt

# Model COCO bawaan (hanya kelas "book")
python book_counter.py --source rak.jpg --method yolo --weights yolo11s.pt --coco-book
```

Tombol: `q` keluar, `r` memilih ulang area rak (metode `edge`). Untuk gambar diam, tekan sembarang tombol untuk menutup jendela.

## Parameter penting

| Parameter | Fungsi | Saran penyetelan |
|---|---|---|
| `--conf` | Ambang keyakinan deteksi | Turunkan jika buku tidak terdeteksi, naikkan jika banyak kotak liar |
| `--iou` | Ambang NMS bawaan model | Turunkan jika buku berdempetan saling menghapus |
| `--imgsz` | Resolusi inferensi | Naikkan (misalnya 1920) agar buku tipis lebih terlihat |
| `--prompt` | Teks yang dicari YOLO-World | Default `book`; `book spine` terbukti kurang cocok pada foto uji |
| `--min-aspect` | Rasio tinggi/lebar minimum | Turunkan untuk buku tipis |
| `--x-overlap` | Tumpang tindih horizontal maksimum (kotak) | Turunkan jika masih ada kotak ganda; naikkan untuk foto miring |
| `--mask-overlap` | Tumpang tindih mask maksimum (SAM/seg) | Turunkan jika masih ada mask ganda |
| `--max-tilt` | Kemiringan punggung maksimum dari garis tegak (derajat) | Naikkan jika ada buku yang miring ekstrem |
| `--max-area-ratio` | Buang mask yang jauh lebih luas dari tipikal (mask gabungan) | Turunkan jika dua buku tergabung |
| `--no-filter` | Tampilkan deteksi mentah tanpa penyaringan | Berguna untuk diagnosis |
| `--display-width/height` | Ukuran jendela tampilan | Hanya memengaruhi tampilan, bukan akurasi |

Daftar lengkap: `python book_counter.py --help`.

## Hasil uji

Hasil dari beberapa foto rak yang diuji selama pengembangan. Kolom "perkiraan visual" adalah hitungan kasar dari melihat gambar, **bukan hitungan manual yang teliti**. Ganti dengan hitungan manualmu sendiri sebelum dipakai di laporan.

| Foto | Metode | Hasil program | Perkiraan visual | Catatan |
|---|---|---|---|---|
| `trial1.jpeg` | `edge` | 12-14 (tergantung parameter) | sekitar 25 | Garis sering jatuh di tengah punggung, terganggu teks besar dan stiker label |
| `trial.jpg` | `yoloworld` (`--conf 0.03`, tanpa filter) | 22 | sekitar 14-15 | Banyak kotak ganda dan kotak berkeyakinan sangat rendah |
| `trial2.jpeg` | `yoloworld` (dengan filter kotak) | 19 | sekitar 30 | Foto miring: kotak tegak saling menumpuk, filter ikut membuang buku valid |
| `trial1.jpeg` | `yoloworld-sam` | 13 | sekitar 25 | Mask rapi, tetapi banyak buku tidak pernah mendapat kotak dari YOLO-World |
| `trial2.jpeg` | `yoloworld-sam` | 23 | sekitar 30 | Kontur mengikuti kemiringan buku dengan baik, sebagian buku tetap terlewat |

Catatan: buku yang sisi halamannya menghadap kamera (bukan punggung) tidak dihitung sebagai punggung buku.

## Kesimpulan dan keterbatasan

- Metode tanpa training bisa menghasilkan angka yang masuk akal pada foto yang mudah, tetapi **tidak konsisten** pada rak padat, buku miring, atau punggung tipis.
- `edge` rapuh terhadap teks dan stiker. `yoloworld` kurang presisi di rak padat. `yoloworld-sam` memperbaiki bentuk dan kemiringan, tetapi **tidak bisa menemukan buku yang tidak diberi kotak oleh YOLO-World**.
- Hambatan utama ada pada tahap pencarian awal, yang tidak bisa diatasi hanya dengan menyetel parameter.
- Posisi kamera memengaruhi hasil: usahakan menghadap lurus ke rak, dengan pencahayaan merata.

## Pengembangan lanjutan

1. Kumpulkan 100-300 foto rak. Gunakan `yoloworld-sam` untuk membuat label awal, lalu koreksi manual di Roboflow atau CVAT.
2. Latih model segmentasi:
   ```bash
   yolo segment train data=data.yaml model=yolo11s-seg.pt epochs=100 imgsz=1280 batch=8
   ```
3. Jalankan dengan `--method seg --weights runs/segment/train/weights/best.pt` dan bandingkan hasilnya dengan metode tanpa training.

## Struktur proyek

```
book_counter/
├── book_counter.py     # program utama
├── requirements.txt    # dependensi Python
├── README.md
├── .gitignore
└── trial*.jpg|jpeg     # foto contoh (opsional)
```

Folder `venv/` dan berkas `*.pt` tidak ikut di-upload (lihat `.gitignore`).

## Pemecahan masalah

- **Jendela tidak muncul atau muncul peringatan `Could not find the Qt platform plugin "wayland"`** (Linux dengan Wayland): jalankan dengan `QT_QPA_PLATFORM=xcb`, misalnya `env QT_QPA_PLATFORM=xcb python book_counter.py ...`.
- **Hanya sebagian gambar yang terlihat**: foto beresolusi besar. Versi program terbaru sudah menyesuaikan ukuran tampilan otomatis, atur dengan `--display-width` dan `--display-height`.
- **Hasil `Buku: 0`**: turunkan `--conf` (misalnya 0.05) dan coba `--prompt "book"`.
- **Error soal `clip` pada YOLO-World**: pasang dengan `pip install git+https://github.com/ultralytics/CLIP.git` (butuh Git).
- **Kamera tidak terbuka**: coba `--source 1` atau `--source 2`, dan tutup aplikasi lain yang memakai kamera.