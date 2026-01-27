# Fall Detection System with YOLOv11-Pose

Sistem deteksi jatuh berbasis *Computer Vision* menggunakan model YOLOv11-Pose untuk estimasi pose manusia dan algoritma *heuristic* untuk mendeteksi kejadian jatuh secara *real-time*.

---

## Deskripsi Project

Sistem ini dirancang untuk memantau aktivitas manusia melalui kamera dan memberikan peringatan otomatis ketika terdeteksi kejadian jatuh. Aplikasi utama sistem ini adalah untuk pemantauan lansia, pengawasan pasien rumah sakit, atau pengawasan area publik.

**Fitur Utama:**
- Deteksi pose manusia menggunakan YOLOv11-Pose
- Notifikasi real-time via Telegram
- Evaluasi performa dengan metrics (Precision, Recall, F1-Score, mAP)

---

## Input - Proses - Output

### INPUT
| Jenis Input | Deskripsi |
|-------------|-----------|
| **Webcam** | Stream video real-time dari kamera |
| **Video File** | File video (.mp4) untuk analisis |
| **Image Dataset** | Folder gambar dengan label YOLO untuk evaluasi |

### PROSES

```
┌─────────────────────────────────────────────────────────────┐
│                        ALUR PROSES                          │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  1. INPUT VIDEO/WEBCAM                                      │
│         ↓                                                    │
│  2. POSE ESTIMATION (YOLOv11-Pose)                          │
│     - Deteksi 17 keypoints tubuh                            │
│         ↓                                                    │
│  3. FALL DETECTION (Heuristic Algorithm)                    │
│     - Hitung Aspect Ratio (tinggi/lebar bounding box)       │
│     - Hitung Hip Height Ratio                               │
│     - Hitung Body Tilt Angle                                │
│     - Hitung Velocity (antar frame)                         │
│         ↓                                                    │
│  4. SCORING & DECISION                                      │
│     - Gabungkan semua indikator dengan weighted scoring     │
│     - Jika score > threshold → FALL DETECTED                │
│         ↓                                                    │
│  5. OUTPUT (Alert & Visualization)                          │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

### OUTPUT
| Jenis Output | Deskripsi |
|--------------|-----------|
| **Visual Display** | Tampilan video dengan bounding box, skeleton, dan status deteksi |
| **Telegram Alert** | Notifikasi teks + foto ke bot Telegram saat jatuh terdeteksi |
| **Evaluation Metrics** | Precision, Recall, F1-Score, mAP untuk analisis performa |

---

## Cara Menjalankan

### 1. Deteksi Real-time (Webcam)
```bash
python main.py --source 0
```

### 2. Deteksi dari Video File
```bash
python demo.py --video .\test_video.mp4                               
```

### 3. Evaluasi Dataset Gambar
```bash
python evaluate_images.py --dataset "dataset/fall_dataset" --split val
```

---

## Teknologi

- **Python 3.10+**
- **YOLOv11-Pose** (Ultralytics)
- **OpenCV** - Pemrosesan video
- **PyTorch** - Backend deep learning
- **python-telegram-bot** - Notifikasi
