# 🚗 SIDIK — Sistem Deteksi dan Identifikasi Kendaraan

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1QfXjKHldzNArSyi5mXvf9BRjka3xMF2l?usp=sharing)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF?logo=yolo&logoColor=black)
![TensorFlow](https://img.shields.io/badge/ResNet--50-TensorFlow%2FKeras-FF6F00?logo=tensorflow&logoColor=white)
![EasyOCR](https://img.shields.io/badge/OCR-EasyOCR-4CAF50)
![OpenCV](https://img.shields.io/badge/OpenCV-Image%20Processing-5C3EE8?logo=opencv&logoColor=white)

**SIDIK (Sistem Deteksi dan Identifikasi Kendaraan)** adalah sistem *computer vision* dan pengolahan citra terintegrasi untuk mendeteksi serta mengidentifikasi karakteristik kendaraan secara otomatis dari citra visual — mencakup **jenis kendaraan**, **warna dominan bodi**, **pembacaan nomor plat (OCR)**, hingga **asal wilayah registrasi plat nomor Indonesia**.

Proyek ini dikembangkan untuk **Mata Kuliah Pengolahan Citra**, Program Studi Teknik Informatika, Fakultas Matematika dan Ilmu Pengetahuan Alam, **Universitas Negeri Semarang (UNNES)** Tahun 2026.

---

## 🔗 Tautan Materi Online

| Materi | Tautan | File di Repository |
|---|---|---|
| 📄 **Laporan Project** | [Buka di Google Docs](https://docs.google.com/document/d/1L7ZQXUAS98XGbssezHsfeRW6s0bLby5MgVv0fCov-Uc/edit?usp=sharing) | [`docs/Laporan_Project_SIDIK.pdf`](docs/Laporan_Project_SIDIK.pdf) · [`Laporan_Project_SIDIK.docx`](docs/Laporan_Project_SIDIK.docx) |
| 📊 **Slide Presentasi (PPT)** | [Buka di Canva](https://canva.link/9ybf58gxqujr9dk) | [`docs/Presentasi_SIDIK.pdf`](docs/Presentasi_SIDIK.pdf) · [`Presentasi_SIDIK.pptx`](docs/Presentasi_SIDIK.pptx) |
| 💻 **Source Code (Notebook)** | [Buka di Google Colab](https://colab.research.google.com/drive/1QfXjKHldzNArSyi5mXvf9BRjka3xMF2l?usp=sharing) | [`notebooks/SIDIK_Deteksi_Plat_Jenis_Warna_Kendaraan.ipynb`](notebooks/SIDIK_Deteksi_Plat_Jenis_Warna_Kendaraan.ipynb) |

---

## 🎯 Tujuan & Fitur Utama

1. **Deteksi & Klasifikasi Jenis Kendaraan (`YOLOv8`)**
   Melokalisasi objek kendaraan pada citra menggunakan bounding box beserta klasifikasi jenis (Mobil, Motor, Truk/Kendaraan Berat) dengan rekonstruksi kontras **CLAHE** pada ruang warna LAB.
2. **Deteksi Area Plat Nomor Indonesia (`YOLOv8s`)**
   Model YOLOv8s (800×800 px, 100 epoch, AdamW, augmentasi offline Albumentations 4×) yang dilatih khusus untuk plat nomor Indonesia, lengkap dengan margin *padding* (20% horizontal, 35% vertikal).
3. **Pembacaan Karakter & Identifikasi Wilayah (`EasyOCR` + Regex)**
   Ekstraksi karakter plat melalui EasyOCR dengan *deskewing*, pembersihan regex (`re.sub(r"[^A-Z0-9]", "", text)`), serta pencocokan kode wilayah nasional dengan **prioritas 2 huruf terlebih dahulu** (mis. `AB` → Yogyakarta sebelum `A` → Banten).
4. **Identifikasi Warna Dominan Hybrid (`ResNet-50` + Voting Patch `HSV`)**
   Klasifikasi 11 kelas warna menggunakan transfer learning **ResNet-50** (input 224×224 px) pada *selective crop* area bodi kendaraan (32%–82% tinggi, 15%–85% lebar), divalidasi oleh mekanisme **koreksi voting multi-patch pada ruang warna HSV** untuk mengatasi bias pencahayaan.

---

## 🏗️ Arsitektur Pipeline Sistem

```mermaid
flowchart TD
    A["Input Citra Kendaraan (RGB)"] --> B["Preprocessing (BGR→RGB, Resize, Normalisasi, CLAHE)"]
    B --> C["YOLOv8 Deteksi Kendaraan"]
    B --> D["YOLOv8s Deteksi Plat Nomor"]

    C --> E["Klasifikasi Jenis Kendaraan & Bounding Box"]
    C --> F["Selective Crop Area Bodi (32–82% H, 15–85% W)"]
    F --> G["ResNet-50 Klasifikasi Warna (11 Kelas)"]
    F --> H["Analisis & Voting 4-Patch HSV"]
    G --> I["Koreksi Warna Hybrid"]
    H --> I

    D --> J["Crop Area Plat (+Padding 20% H, 35% V)"]
    J --> K["EasyOCR + Pembersihan Regex"]
    K --> L["Pencocokan Kode Wilayah (Prioritas 2 Huruf)"]

    E --> M["Integrasi Output Gabungan (Visualisasi Bounding Box & Tabel Terstruktur)"]
    I --> M
    L --> M
```

---

## 📦 Dataset yang Digunakan

| No | Modul / Kegunaan | Nama Dataset | Sumber |
|---:|---|---|---|
| 1 | **Deteksi Plat Nomor Indonesia** | Indonesia License Plate Computer Vision (v10) | [Roboflow Universe](https://universe.roboflow.com/alfian-fc0es/indonesia-license-plate/browse?queryText=&pageSize=50&startingIndex=0&browseQuery=true) |
| 2 | **Deteksi Jenis Kendaraan** | Indonesia Vehicle Computer Vision Model | [Roboflow Universe](https://universe.roboflow.com/arkhsat-project/indonesia-vehicle-ww6hv) |
| 3 | **Klasifikasi Warna Kendaraan** | Vehicle-Color-Classification-Dataset | [Hugging Face](https://huggingface.co/datasets/WandererGuy/vehicle-color-classification-dataset) |

---

## 📊 Hasil Pengujian & Visualisasi

### 1. Pengujian Deteksi Gabungan (Truk Kuning — `AB 8567 FC`)

| Komponen | Hasil | Model / Metode | Confidence | Keterangan |
|---|---|---|---|---|
| **Jenis Kendaraan** | `Truk` | YOLOv8 | `84.77%` | Bounding box `(15, 62, 703, 1029)` |
| **Warna Kendaraan** | `Kuning` | ResNet-50 + HSV Patch Voting | `35.99%` *(awal)* | Dikoreksi dari `Abu-abu` menjadi `Kuning` oleh voting HSV |
| **Nomor Plat** | `AB8567FC` | YOLOv8s + EasyOCR | `86.18%` (deteksi) / `48.43%` (OCR) | Crop + padding + pembersihan regex |
| **Wilayah Plat** | `Yogyakarta` | Pencocokan Kode Wilayah | — | Prioritas 2 huruf (`AB`) |

<p align="center">
  <img src="assets/hasil_deteksi_gabungan.png" alt="Visualisasi Deteksi Gabungan SIDIK" width="680" />
</p>

### 2. Dashboard Evaluasi Deteksi & OCR Plat Nomor (Data Validasi)

Pada evaluasi batch terhadap data validasi (62 plat terdeteksi), model mencapai **71% format valid**, rata-rata *confidence* deteksi YOLOv8s sebesar **76.87%**, dan rata-rata *confidence* OCR sebesar **66.91%**.

<p align="center">
  <img src="assets/dashboard_evaluasi_plat.png" alt="Dashboard Evaluasi Deteksi Plat Nomor" width="820" />
</p>

---

## 📁 Struktur Repository

```text
sidik/
├── README.md
├── requirements.txt
├── .gitignore
├── assets/
│   ├── hasil_deteksi_gabungan.png
│   └── dashboard_evaluasi_plat.png
├── docs/
│   ├── Laporan_Project_SIDIK.pdf
│   ├── Laporan_Project_SIDIK.docx
│   ├── Presentasi_SIDIK.pdf
│   └── Presentasi_SIDIK.pptx
└── notebooks/
    └── SIDIK_Deteksi_Plat_Jenis_Warna_Kendaraan.ipynb
```

---

## 🚀 Cara Menjalankan

### Opsi 1 — Google Colab (Direkomendasikan)
1. Klik tombol **Open in Colab** di bagian atas README ini, atau unggah [`notebooks/SIDIK_Deteksi_Plat_Jenis_Warna_Kendaraan.ipynb`](notebooks/SIDIK_Deteksi_Plat_Jenis_Warna_Kendaraan.ipynb) ke Google Colab.
2. Pilih runtime dengan akselerator **GPU (T4)**.
3. Atur environment variable atau isi `ROBOFLOW_API_KEY` dengan API key Roboflow Anda sendiri pada cell pengunduhan dataset:
   ```python
   import os
   os.environ["ROBOFLOW_API_KEY"] = "YOUR_ROBOFLOW_API_KEY"
   ```
4. Jalankan cell secara berurutan dari atas ke bawah.

### Opsi 2 — Lingkungan Lokal (Jupyter)
```bash
git clone https://github.com/Lichtttt211/sidik.git
cd sidik
pip install -r requirements.txt
jupyter notebook notebooks/SIDIK_Deteksi_Plat_Jenis_Warna_Kendaraan.ipynb
```

> **Catatan:** API key Roboflow telah dihapus dari notebook di repository ini demi keamanan. Gunakan API key pribadi Anda melalui environment variable `ROBOFLOW_API_KEY`.

---

## 👥 Tim Pengembang

**Mata Kuliah:** Pengolahan Citra — Teknik Informatika, FMIPA, Universitas Negeri Semarang (2026)  
**Dosen Pengampu:** Endang Sugiharti, S.Si., M.Kom.

| No | Nama | NIM |
|---:|---|---|
| 1 | Muh. Daffa Shidqi A. | `2404130016` |
| 2 | Fiko Hilmy Dzaky | `2404130017` |
| 3 | Cahya Din Ramadhan | `2404130018` |
| 4 | Rashya Farellyndo R. | `2404130132` |
| 5 | Muhammad Farhan | `2404130135` |
| 6 | Fathan Nabil Rahman | `2404130140` |
| 7 | Muhammad Nabil F. | `2404130167` |
