---
title: Kvasir-v2 Endoscopy Classifier
emoji: 🩺
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
---

# Klasifikasi Endoskopi Saluran Pencernaan (Kvasir-v2)

Aplikasi web statis untuk menguji model CNN **EfficientNetB0** yang mengklasifikasikan citra endoskopi ke dalam 3 kelas:
- `esophagitis`
- `normal-cecum`
- `ulcerative-colitis`

## Fitur
- Klasifikasi 3 kelas dengan akurasi uji 97.54%.
- **Reject Option (OOD Detection)** berbasis confidence threshold dan Shannon entropy untuk menolak gambar di luar 3 kelas.
- **Grad-CAM** untuk menampilkan area fokus model dan membuktikan tidak terjadi *shortcut learning* pada kotak hijau ScopeGuide.
- Slider threshold dapat diatur langsung dari antarmuka.

## Arsitektur
- **Frontend**: Hugging Face Spaces (Static HTML/CSS/JS).
- **Backend**: FastAPI + TensorFlow di host terpisah (Render/Koyeb/Fly.io) dengan endpoint `POST /predict` dan `GET /health`.

> Catatan: pada hosting gratis, backend bisa mengalami *cold start* 30–60 detik setelah tidak aktif.