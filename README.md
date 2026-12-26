<div align="center">

# Kvasir-v2 Gastrointestinal Endoscopy Classifier

[![Built by](https://img.shields.io/badge/Built_by-Muhammad_Ahza-0284c7?style=for-the-badge&logo=github&logoColor=white)](https://github.com/Joko213)
[![Release](https://img.shields.io/badge/Release-v1.0.0--jalur--a-16a34a?style=for-the-badge)](https://github.com/Joko213/kvasir-endoscopy-cnn/releases/tag/v1.0.0-jalur-a)
[![License](https://img.shields.io/badge/License-MIT-d97706?style=for-the-badge)](LICENSE)
[![Status](https://img.shields.io/badge/Model_v2-Coming_Soon-6366f1?style=for-the-badge)](#model-v2-coming-soon)

![Python](https://img.shields.io/badge/Python-3.12%20%7C%203.13-3776ab?style=flat-square&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow_CPU-2.22.0-ff6f00?style=flat-square&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-3.15.1-d00000?style=flat-square&logo=keras&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115.6-009688?style=flat-square&logo=fastapi&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Headless-5c3ee8?style=flat-square&logo=opencv&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ed?style=flat-square&logo=docker&logoColor=white)
![Frontend](https://img.shields.io/badge/Frontend-HTML%20·%20CSS%20·%20JS-38bdf8?style=flat-square&logo=html5&logoColor=white)

**Kvasir-v2 Endoscopy Classifier** adalah prototipe aplikasi web berbasis *deep learning* untuk mengklasifikasikan citra endoskopi saluran pencernaan ke dalam tiga kelas target (**`esophagitis`**, **`normal-cecum`**, **`ulcerative-colitis`**) menggunakan **EfficientNetB0** (*Transfer Learning*), dilengkapi deteksi **Out-of-Distribution (OOD)** ganda terkalibrasi (**k-NN Cosine Distance** + **Energy Score**) serta visualisasi **Grad-CAM**.

> **Disclaimer:** Proyek ini dibuat untuk tujuan pembelajaran, riset, dan dokumentasi rekayasa sistem *machine learning*. Sistem **bukan** alat diagnosis medis dan tidak ditujukan untuk pengambilan keputusan klinis nyata.

<p>
  <a href="#deskripsi">Deskripsi</a> ·
  <a href="#fitur-utama">Fitur Utama</a> ·
  <a href="#arsitektur-sistem">Arsitektur Sistem</a> ·
  <a href="#evaluasi-dan-keterbatasan">Evaluasi</a> ·
  <a href="#dokumentasi-laporan">Dokumentasi</a> ·
  <a href="#panduan-instalasi">Panduan Instalasi</a> ·
  <a href="#struktur-direktori">Struktur Direktori</a> ·
  <a href="#lisensi-dan-kredit-dataset">Lisensi dan Kredit</a> ·
  <a href="#penulis">Penulis</a>
</p>

</div>

---

## Deskripsi

Model klasifikasi citra medis berbasis *softmax* tertutup (*closed-set*) cenderung memaksa setiap masukan—termasuk gambar non-endoskopi maupun kelainan saluran cerna di luar kelas latih—ke salah satu label target dengan keyakinan tinggi (*overconfidence*).

Repositori ini mendokumentasikan **Model v1 (Jalur A)**, yaitu *baseline* awal **EfficientNetB0** yang awalnya dibangun untuk memvalidasi alur kerja *end-to-end* (kurasi dataset, pelatihan, *explainability* Grad-CAM, hingga API web terpisah). Setelah audit menyeluruh menemukan keterbatasan pada deteksi citra di luar domain serta efisiensi inferensi, arsitektur inferensinya diperkuat secara *post-hoc* (tanpa *retraining* bobot CNN) melalui:

1. **Deteksi OOD Ganda Berbasis Fitur & Energi:** Menggabungkan jarak kosinus *k-NN* pada *embedding* 1.280 dimensi dan *Energy Score* terkalibrasi (*Temperature Scaling* `T = 0,7416`) guna mencegat citra *Far-OOD* maupun sebagian *Near-OOD*.
2. **Validasi Citra Pra-Inferensi & Penanganan Format Aman:** Memeriksa orientasi EXIF, kanal transparansi (`RGBA/LA/P` → `RGB`), resolusi minimum `32×32 px`, batas unggah `10 MB`, serta memblokir citra polos/gelap sebelum masuk ke model.
3. **Visualisasi Grad-CAM Terkalibrasi:** Menggunakan gradien logit pra-*softmax* dengan *unpadding* koordinat dari *letterbox* `224×224` kembali ke rasio aspek gambar asli serta *caching* sub-model saat *startup*.
4. **Arsitektur Web Terpisah & Siap Kontainer:** Memisahkan antarmuka statis (`frontend/`) dari layanan inferensi `FastAPI` (`backend/`) berbasis Docker agar siap di-*deploy* secara modular.

---

## Fitur Utama

* **Klasifikasi Endoskopi 3 Kelas (Kvasir-v2):**
  * `esophagitis` — Peradangan/erosi pada lapisan esofagus.
  * `normal-cecum` — Jaringan sekum normal.
  * `ulcerative-colitis` — Inflamasi/ulkus pada mukosa kolon.
* **Reject Option Terkalibrasi (Preset `5pct`):** Menolak otomatis citra di luar domain dengan aturan `k-NN Cosine (k=10) > 0,2506` **ATAU** `Energy Score > −1,4555` menggunakan artefak ringan `ood_detector.npz` (`4,62 MB`).
* **Filter Validasi Input Ganda (Klien & Server):** Mendukung `.jpg`, `.jpeg`, `.png`, `.webp`, dan `.jfif` (maks. `10 MB`), menolak file kosong/rusak, dimensi `< 32×32 px`, dan gambar tanpa kontras visual (`std grayscale < 5,0`).
* **Grad-CAM Kompatibel Keras 3:** Menampilkan *heatmap* area fokus jaringan secara proporsional hanya ketika citra berstatus `DITERIMA`.
* **Antarmuka Web Aman dari Misinterpretasi:**
  * Tersinkronisasi otomatis dengan `GET /health` backend (otomatis mengunci/menyembunyikan *slider* manual ketika `ood_detector.npz` aktif).
  * Menampilkan tiga status keluaran yang jelas: **Hijau (`DITERIMA`)**, **Amber (`DITOLAK — Di Luar Domain 3 Kelas`)** dengan bar probabilitas diredupkan dan chip skor pemicu, serta **Merah (`DITOLAK — Gambar Tidak Valid`)** tanpa bar probabilitas.
  * Dilengkapi *retry* otomatis saat menghadapi *cold start* server.
* **API Terdokumentasi & Siap Docker:** Endpoint RESTful (`GET /`, `GET /health`, `POST /predict`), batas pembacaan stream byte, *threading pool* non-blokir, konfigurasi CORS berbasis *environment variable* (`ALLOWED_ORIGINS`), serta `Dockerfile` satu *worker* hemat RAM.

---

## Arsitektur Sistem

Sistem menggunakan arsitektur *decoupled client–server*: browser pengguna hanya menangani tampilan dan unggahan citra, sedangkan seluruh komputasi inferensi dijalankan oleh layanan backend Python.

```text
                       [ Browser Pengguna / Frontend ]
                     HTML · CSS · JavaScript (Static UI)
                     • Drag & drop (JPG/PNG/WebP/JFIF)
                     • Validasi format & maks. 10 MB
                                     │
         GET /health                 │        POST /predict
  (sinkronisasi mode OOD)            │     (multipart/form-data)
                                     ▼
                    [ Backend API — FastAPI + Uvicorn ]
                         (backend/main.py, --workers 1)
                                     │
                                     ▼
               [ Validasi File & Pra-Filter Citra (utils.py) ]
              • EXIF transpose & RGBA/LA/P → RGB (kanvas hitam)
              • Cek resolusi ≥ 32×32 px & kontras (std ≥ 5,0)
                         │                       │
                    (Tidak valid)             (Valid)
                         │                       ▼
                         │         [ Resize Letterbox (pad) ]
                         │        224×224 float32, skala [0, 255]
                         │                       │
                         │                       ▼
                         │     [ EfficientNetB0 + Dense(3) (Cached) ]
                         │         │                           │
                         │         ▼                           ▼
                         │   Embedding 1.280-d             Logit 3-d
                         │ (GlobalAveragePooling2D)     (W · gap + b)
                         │         │                           │
                         │         ▼                           ▼
                         │  k-NN Cosine Distance      Temperature Scaling
                         │  (k=10, ood_detector.npz)     (T = 0,7416)
                         │         │                           │
                         │         │                           ▼
                         │         │                     Energy Score
                         │         └─────────────┬─────────────┘
                         │                       ▼
                         │        [ Reject Option — Preset 5pct ]
                         │      k-NN > 0,2506 ATAU Energy > −1,4555 ?
                         │             │                   │
                         │           (Ya)               (Tidak)
                         │             │                   ▼
                         │             │          [ Grad-CAM Bypass ]
                         │             │     Logit → top_conv → unpad
                         │             │        overlay JPEG Base64
                         ▼             ▼                   │
                 HTTP 200 JSON  HTTP 200 JSON       HTTP 200 JSON
               status: rejected status: rejected    status: accepted
                 invalid_image  (OOD k-NN/Energy)    + gradcam_base64
                         │             │                   │
                         └─────────────┴───────────────────┘
                                       ▼
                        [ Render Hasil di Frontend ]
                     Merah (Invalid) · Amber (OOD) · Hijau
```

### Ringkasan Endpoint API

| Method | Endpoint | Fungsi |
| :--- | :--- | :--- |
| `GET` | `/` | Status dasar layanan, daftar kelas target, dan informasi pemuatan OOD. |
| `GET` | `/health` | Memeriksa `model_loaded`, `ood_loaded`, `resize_mode`, serta konfigurasi ambang `ood_config`. |
| `POST` | `/predict` | Menerima file gambar (`multipart/form-data`, field `file`), mengembalikan `status`, `predicted_class`, `confidence`, `entropy`, `probabilities`, `ood_scores`, `rejection_reason`, `message`, dan `gradcam_base64` (hanya saat `accepted`). |

---

## Evaluasi dan Keterbatasan

### Ringkasan Baseline Model v1 & Kalibrasi Jalur A

* **Dataset:** 3.002 citra awal Kvasir-v2 → **2.980 citra bersih** (`esophagitis`: 996, `normal-cecum`: 995, `ulcerative-colitis`: 989; 22 file duplikat dibuang). Partisi `70/15/15`: Train `2.086`, Validation `447`, Test `447`.
* **Pelatihan Baseline:** `EfficientNetB0` (*frozen backbone* / *linear probing*), total `4.053.414` parameter (`15,46 MB`), **trainable hanya `3.843` (`0,0948%`)**.
* **Evaluasi Test Set (`447` citra):** Akurasi **`97,54%`**, Test Loss **`0,0688`**, Macro/Weighted Avg F1 **`0,98`** (`esophagitis` F1 `0,99`, `normal-cecum` F1 `0,98`, `ulcerative-colitis` F1 `0,96`).
* **Kalibrasi OOD Post-Hoc (`val_df` = 447, `near_ood` = 86, `far_ood` = 53):**
  * **Preset `5pct` (aktif):** `k-NN ≤ 0,2506` **OR** `Energy ≤ −1,4555` (`T = 0,7416`) → `ValReject = 4,70%` (`21/447`), `NearTolak = 41,86%` (`36/86`), `FarTolak = 100%` (`53/53`).
  * **Uji Diagnostik 8 Kasus (verifikasi folder asal Kvasir-v2):** **`7/8` keputusan tepat (`87,5%`)**, **`0` *False Accept*** (3/3 *Far-OOD*, 1/1 hitam polos, dan 2/2 *Near-OOD* ditolak: `dyed-lifted-polyps` dicegat `k-NN = 0,3284` dan `dyed-resection-margins` dicegat `Energy ≈ −1,349`), serta `1` *False Reject* tipis pada `ulcerative-colitis` (`k-NN = 0,2754` vs batas `0,2506`, meski `Energy = −5,3453` dan probabilitas internal `100,00%`).

### Mengapa Model v1 Diarsipkan & Apa Kekurangannya?

Model v1 sengaja dipublikasikan di repositori ini sebagai **arsip *baseline* dan bahan pembelajaran terbuka**, sementara *deployment* publik jangka panjang difokuskan pada **Model v2** setelah seluruh kelemahan struktural berikut dibenahi:

1. **Kebocoran Data Tingkat Sekuens Video (*Data Leakage*):** `41` *Group ID* hasil audit belum diterapkan pada `train_test_split` acak awal, meninggalkan **`20` frame sekuens video** pada data uji kelas `ulcerative-colitis` (`13,51%` uji kelas tersebut / `4,47%` total test set), sehingga angka `97,54%` berpotensi terlalu optimistis.
2. **Backbone Beku Penuh (*Linear Probing Only*):** Fitur konvolusi `EfficientNetB0` belum di-*fine-tune* ke tekstur mukosa medis, sehingga model berisiko *overconfident* pada *Near-OOD* dan rentan *shortcut learning* terhadap artefak non-anatomi (kotak hijau *ScopeGuide*, bingkai hitam, stempel waktu).
3. **Batas Deteksi *Near-OOD*:** Pada populasi kalibrasi Preset `5pct`, sekitar **`58,14%`** citra *Near-OOD* masih berpotensi lolos pada Model v1.
4. **Kompromi Logika Boolean `OR`:** Aturan keras `OR` dapat menolak sampel *in-domain* yang berada sedikit di luar batas salah satu metrik (contoh kasus *False Reject* pada `ulcerative-colitis` dengan selisih `+0,0248`).
5. **Konsumsi Memori Runtime:** Paket `tensorflow-cpu` penuh umumnya membutuhkan alokasi RAM lega, sehingga kurang ideal untuk kontainer gratis `512 MB RAM` (pengembangan selanjutnya mempertimbangkan konversi **ONNX Runtime / TFLite**).
6. **Cakupan Verifikasi Sampel:** Nama UUID 4 citra endoskopi pada uji diagnostik terbaru tidak terekam saat pemilihan folder, dan pengujian skala penuh terhadap seluruh 54 skenario web awal belum direkap ke CSV.

---

## Dokumentasi Laporan

Seluruh rincian audit dataset, pembuktian matematis, tabel perbandingan strategi OOD, analisis *Grad-CAM*, kajian teori, dan peta jalan Model v2 tersedia langsung dalam format PDF di folder [`docs/`](docs/):

| Dokumen | Ringkasan Isi | Akses Cepat |
| :--- | :--- | :--- |
| **Laporan Evaluasi & Audit Baseline (v1)** | Audit dataset Kvasir-v2 (`3.002 → 2.980`), konfigurasi *training*, temuan *bug* skala piksel `[0,1]` vs `[0,255]`, forensik 20 frame bocor, serta audit kode `utils.py` awal. | [Buka PDF Laporan 1](docs/laporan-audit-baseline-v1.pdf) |
| **Laporan Lengkap Evaluasi & Perbaikan (Jalur A)** | Implementasi `k-NN + Energy` (`T = 0,7416`), pembaruan UX frontend, evaluasi 8 kasus uji dengan *ground truth* folder, kajian teori OOD, serta peta jalan Model v1.1 dan v2. | [Buka PDF Laporan 2](docs/laporan-evaluasi-perbaikan-jalur-a.pdf) |

<details>
<summary><b>Catatan navigasi PDF di GitHub</b></summary>

Klik tautan **Buka PDF Laporan** di atas untuk langsung membukanya pada penampil PDF bawaan GitHub. Anda juga dapat menekan tombol *Download raw file* di pojok kanan atas halaman pratinjau PDF bila ingin menyimpan salinan lokalnya.

</details>

---

## Panduan Instalasi

> Catatan lingkungan: pelatihan dan kalibrasi dijalankan di **Python 3.13 / TensorFlow 2.22.0 / Keras 3.15.1**. Pengujian lokal backend berjalan di `.venv` **Python 3.12.7**, sedangkan `Dockerfile` menargetkan `python:3.13-slim`.

### 1. Kloning Repositori

```bash
git clone [https://github.com/Joko213/kvasir-endoscopy-cnn.git](https://github.com/Joko213/kvasir-endoscopy-cnn.git)
cd kvasir-endoscopy-cnn
```

### 2. Konfigurasi Lingkungan Virtual & Dependensi Backend

Masuk ke folder `backend/`, buat *virtual environment*, aktifkan sesuai sistem operasi, lalu pasang pustaka yang dibutuhkan:

**Windows (PowerShell):**
```powershell
cd backend
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Windows (Command Prompt):**
```cmd
cd backend
python -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Menjalankan Backend API (FastAPI)

Dari dalam folder `backend/` dengan `.venv` aktif:

```bash
uvicorn main:app --host 127.0.0.1 --port 8000 --workers 1
```

Buka `http://127.0.0.1:8000/health` di browser dan pastikan respons menampilkan `"model_loaded": true` serta `"ood_loaded": true`.

*(Opsional via Docker pada mesin yang sudah terpasang Docker Engine)*:
```bash
cd backend
docker build -t kvasir-backend .
docker run --rm -p 8000:8000 -e ALLOWED_ORIGINS="[http://127.0.0.1:5500](http://127.0.0.1:5500)" kvasir-backend
```

### 4. Menjalankan Antarmuka Web (Frontend)

Pastikan konstanta `API_URL` di `frontend/app.js` mengarah ke `http://127.0.0.1:8000`, lalu jalankan *static server* di terminal baru:

```bash
cd frontend
python -m http.server 5500
```

Buka `http://127.0.0.1:5500` di browser (atau gunakan ekstensi **Live Server** di VS Code pada `frontend/index.html`).

---

## Struktur Direktori

```text
kvasir-endoscopy-cnn/
│
├── backend/
│   ├── models/
│   │   ├── best_model_kvasir.keras     # Bobot EfficientNetB0 baseline v1 (~15,5 MB)
│   │   └── ood_detector.npz            # Embedding k-NN & parameter kalibrasi (4,62 MB)
│   ├── .dockerignore                   # Pengecualian konteks build Docker
│   ├── Dockerfile                      # Spesifikasi image python:3.13-slim (--workers 1)
│   ├── main.py                         # Server FastAPI (/ , /health, /predict)
│   ├── requirements.txt                # Daftar dependensi Python backend
│   └── utils.py                        # Preprocessing, OOD detector, & Grad-CAM bypass
│
├── docs/
│   ├── laporan-audit-baseline-v1.pdf             # Laporan evaluasi & audit baseline v1
│   └── laporan-evaluasi-perbaikan-jalur-a.pdf    # Laporan lengkap pasca-perbaikan Jalur A
│
├── frontend/
│   ├── app.js                          # Logika fetch API, sinkronisasi OOD, & render hasil
│   ├── index.html                      # Struktur halaman web statis
│   ├── README.md                       # Metadata & dokumentasi khusus static Space
│   └── style.css                       # Tema gelap & gaya 3 status visual
│
├── .gitignore                          # Pengecualian file lokal (.venv, dataset, .xlsx)
└── README.md                           # Dokumentasi utama repositori
```

---

## Lisensi dan Kredit Dataset

### Lisensi Kode Sumber vs. Artefak Turunan Dataset
* **Kode sumber aplikasi** (`backend/`, `frontend/`, `Dockerfile`, dan skrip pendukung) dirilis di bawah lisensi **[MIT](LICENSE)**.
* **Dataset dan artefak model turunan:** Lisensi MIT **tidak berlaku** untuk citra dataset Kvasir maupun artefak model yang diturunkan darinya (`backend/models/best_model_kvasir.keras` dan `backend/models/ood_detector.npz`). Repositori ini tidak mendistribusikan ulang citra mentah dataset, dan penggunaan artefak turunan tetap mengikuti batasan riset dan pendidikan (*non-commercial*) dari penyedia dataset.

### Sumber, Asal Data, & Ketentuan Penggunaan (Kvasir / Kvasir-v2)
Seluruh citra endoskopi bersumber dari ekosistem dataset **Kvasir** ([Simula Datasets — Kvasir](https://datasets.simula.no/kvasir/) | [ACM DL DOI](https://doi.org/10.1145/3083187.3083212)).

* **Asal & Anotasi Medis:** Dikumpulkan di **Vestre Viken Health Trust (VV)**, Norwegia (4 rumah sakit, departemen gastroenterologi **Bærum Hospital**), serta dianotasi dan diverifikasi oleh dokter spesialis endoskopi dari VV dan **Cancer Registry of Norway (CRN)** (*Oslo University Hospital Trust*).
* **Catatan Artefak Resmi:** Pembuat dataset mencatat bahwa sebagian kelas memuat kotak hijau *picture-in-picture* dari sistem pelacak elektromagnetik **ScopeGuide (Olympus Europe)** yang perlu ditangani secara hati-hati dalam tugas deteksi temuan endoskopi.
* **Ketentuan Penggunaan (*Terms of Use*):** Penggunaan dataset Kvasir dibatasi **khusus untuk keperluan riset dan pendidikan**. Penggunaan di luar tujuan tersebut, termasuk **penggunaan komersial, dilarang tanpa izin tertulis sebelumnya** dari pemilik dataset, dan setiap dokumen/laporan yang menggunakan Kvasir wajib menyertakan referensi publikasi aslinya.
* **Kontak Dataset Resmi:** `michael/paalh (at) simula (dot) no`

### Sitasi Resmi (BibTeX)

```bibtex
@inproceedings{Pogorelov:2017:KMI:3083187.3083212,
  author    = {Pogorelov, Konstantin and Randel, Kristin Ranheim and Griwodz, Carsten and Eskeland, Sigrun Losada and de Lange, Thomas and Johansen, Dag and Spampinato, Concetto and Dang-Nguyen, Duc-Tien and Lux, Mathias and Schmidt, Peter Thelin and Riegler, Michael and Halvorsen, P{\aa}l},
  title     = {KVASIR: A Multi-Class Image Dataset for Computer Aided Gastrointestinal Disease Detection},
  booktitle = {Proceedings of the 8th ACM on Multimedia Systems Conference},
  series    = {MMSys '17},
  year      = {2017},
  isbn      = {978-1-4503-5002-0},
  location  = {Taipei, Taiwan},
  pages     = {164--169},
  numpages  = {6},
  doi       = {10.1145/3083187.3083212},
  publisher = {ACM},
  address   = {New York, NY, USA}
}
```
---

## Penulis

Dikembangkan dan didokumentasikan oleh **[Muhammad Ahza](https://github.com/Joko213)**.

---

## Model v2 (Coming Soon)

Versi lanjutan (**Model v2 — Jalur B**) saat ini **sedang dalam tahap pengembangan**. Pengembangan berikutnya difokuskan pada *split* bebas kebocoran berbasis UUID video (`StratifiedGroupKFold`), modul `preprocessing.py` tunggal dengan *auto-crop* tepi hitam, *two-stage fine-tuning* **EfficientNetB0**, penanganan struktural *Near-OOD* (opsi kelas ke-4 *non-target*), optimasi *runtime* ringan (**ONNX Runtime / TFLite**), serta *deployment* publik penuh.

> Tautan repositori dan dokumentasi **Model v2** akan ditambahkan di bagian ini setelah tahap pengembangan selesai.