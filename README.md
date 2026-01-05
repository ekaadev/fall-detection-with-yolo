# Fall Detection System with YOLOv11-Pose

Sistem deteksi jatuh real-time menggunakan YOLOv11-Pose untuk monitoring lansia atau orang yang memerlukan pengawasan.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![YOLOv11](https://img.shields.io/badge/YOLOv11-Pose-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## 🎯 Fitur Utama

- **Real-time Pose Detection**: Menggunakan YOLOv11-pose untuk deteksi pose manusia
- **Advanced Fall Detection**: Algoritma multi-kriteria untuk mendeteksi jatuh dengan akurat
- **Activity Recognition**: Membedakan antara jatuh, duduk, berbaring, dan berdiri
- **Telegram Alerts**: Notifikasi real-time via Telegram saat mendeteksi jatuh
- **Privacy-Focused**: Hanya memproses keypoints, tanpa menyimpan video
- **GPU & CPU Support**: Berjalan optimal di NVIDIA CUDA atau CPU

## 📋 Requirements

- Python 3.8+
- NVIDIA GPU dengan CUDA (opsional, untuk performa optimal)
- Webcam atau sumber video lainnya

## 🚀 Instalasi

### 1. Clone Repository

```bash
git clone https://github.com/yourusername/fall-detection-with-yolo.git
cd fall-detection-with-yolo
```

### 2. Buat Virtual Environment

```bash
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# atau
.venv\Scripts\activate  # Windows
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download Model

Model YOLOv11-pose akan di-download otomatis saat pertama kali dijalankan.

## ⚙️ Konfigurasi

### Konfigurasi Dasar

Edit file `config/config.yaml` untuk menyesuaikan pengaturan:

```yaml
# Model Settings
model:
  variant: "yolo11n-pose"  # n, s, m, l, x
  confidence: 0.5
  device: "auto"  # cuda, cpu, atau auto

# Video Source
video:
  source: 0  # 0 untuk webcam, atau path ke file video

# Fall Detection
fall_detection:
  confirmation_frames: 8  # Frame konfirmasi sebelum alert
  alert_cooldown: 30  # Jeda antar alert (detik)
```

### Konfigurasi Telegram

1. Buat bot Telegram via [@BotFather](https://t.me/botfather)
2. Dapatkan Bot Token
3. Dapatkan Chat ID Anda (gunakan [@userinfobot](https://t.me/userinfobot))
4. Update `config/config.yaml`:

```yaml
telegram:
  enabled: true
  bot_token: "YOUR_BOT_TOKEN_HERE"
  chat_id: "YOUR_CHAT_ID_HERE"
  location: "Ruang Tamu"
```

## 🎮 Cara Penggunaan

### Menjalankan dengan Webcam

```bash
python main.py
```

### 🎥 Menjalankan dengan Video File

#### Demo Sederhana
```bash
# Jalankan demo dengan video file
python demo.py --video path/to/video.mp4

# Kontrol:
# - 'q' untuk quit
# - 'r' untuk reset detector
# - 'p' untuk pause/resume
# - 's' untuk save frame
```

#### Processing Video Lengkap (dengan Output)
```bash
# Process video dan simpan hasilnya
python process_video.py input.mp4 --output result.mp4

# Process dengan save events dan frames
python process_video.py input.mp4 --output result.mp4 --save-events --save-frames

# Process tanpa preview (lebih cepat)
python process_video.py input.mp4 --output result.mp4 --no-preview

# Hasil:
# - result.mp4: Video dengan visualisasi deteksi
# - input.json: Detail fall events dalam JSON
# - output/frames/: Frame-frame saat fall terdeteksi
```

#### Batch Processing (Multiple Videos)
```bash
# Process semua video di folder
python batch_process.py videos/

# Process multiple files
python batch_process.py video1.mp4 video2.mp4 video3.mp4

# Dengan opsi tambahan
python batch_process.py videos/ --output-dir results --save-events --no-preview
```

### Menjalankan dengan RTSP Stream

```bash
python main.py --source rtsp://username:password@ip:port/stream
```

### Opsi Command Line

```bash
python main.py --help

Options:
  --config, -c    Path ke file konfigurasi
  --source, -s    Sumber video (override config)
  --device, -d    Device (cpu, cuda, auto)
  --no-display    Tanpa tampilan video
  --test-telegram Test kirim pesan Telegram
  --log-level     Level logging (DEBUG, INFO, WARNING, ERROR)
```

### Keyboard Shortcuts

| Key | Fungsi |
|-----|--------|
| `q` | Keluar dari aplikasi |
| `r` | Reset state detector |
| `t` | Kirim test alert Telegram |

## 🧠 Cara Kerja Algoritma

Sistem menggunakan multiple criteria untuk mendeteksi jatuh:

1. **Body Aspect Ratio**: Rasio tinggi/lebar tubuh menurun drastis
2. **Hip Height**: Posisi pinggul turun signifikan dari posisi normal
3. **Body Orientation**: Sudut tubuh miring dari vertikal
4. **Velocity Detection**: Pergerakan turun yang cepat/tiba-tiba
5. **Ground Proximity**: Keypoints mendekati level lantai
6. **Head Below Hip**: Kepala berada di bawah pinggul

### Membedakan Aktivitas

| Aktivitas | Karakteristik |
|-----------|---------------|
| Berdiri | Aspect ratio tinggi, tubuh vertikal |
| Duduk | Hip turun, tubuh masih vertikal |
| Berbaring | Aspect ratio rendah, tubuh horizontal |
| Membungkuk | Tubuh miring, hip tetap tinggi |
| **Jatuh** | Kombinasi: aspect ratio turun + velocity tinggi + hip turun |

## 📁 Struktur Project

```
fall-detection-with-yolo/
├── config/
│   └── config.yaml          # Konfigurasi sistem
├── src/
│   ├── __init__.py
│   ├── config.py            # Manajemen konfigurasi
│   ├── pose_detector.py     # Deteksi pose dengan YOLOv11
│   ├── fall_detector.py     # Algoritma deteksi jatuh
│   ├── video_processor.py   # Capture dan visualisasi video
│   ├── telegram_alert.py    # Sistem alert Telegram
│   ├── logger.py            # Logging system
│   └── utils.py             # Utility functions
├── logs/                    # Log files
├── output/                  # Output folder (auto-created)
│   ├── processed/           # Processed videos
│   └── frames/              # Saved fall frames
├── main.py                  # Entry point - Real-time monitoring
├── demo.py                  # Demo script (webcam/video)
├── process_video.py         # Process single video file
├── batch_process.py         # Process multiple videos
├── benchmark.py             # System check & benchmark
├── requirements.txt         # Dependencies
└── README.md
```

## 🔧 Tuning Parameters

### Mengurangi False Positive

Jika sistem terlalu sering mendeteksi jatuh yang salah:

```yaml
fall_detection:
  confirmation_frames: 12      # Tingkatkan (default: 8)
  aspect_ratio_threshold: 0.8  # Turunkan (default: 1.0)
  hip_height_threshold: 0.4    # Turunkan (default: 0.5)
```

### Mengurangi False Negative

Jika sistem sering melewatkan jatuh yang sebenarnya:

```yaml
fall_detection:
  confirmation_frames: 5       # Turunkan (default: 8)
  aspect_ratio_threshold: 1.2  # Tingkatkan (default: 1.0)
  velocity_threshold: 10       # Turunkan (default: 15)
```

## 📊 Performance

| Model Variant | FPS (GPU) | FPS (CPU) | Accuracy |
|--------------|-----------|-----------|----------|
| yolo11n-pose | 60+ | 15-20 | Good |
| yolo11s-pose | 45+ | 10-15 | Better |
| yolo11m-pose | 30+ | 5-10 | Best |

## 🔒 Privacy

Sistem ini dirancang dengan fokus pada privasi:

- ✅ Tidak menyimpan rekaman video
- ✅ Hanya memproses koordinat keypoints
- ✅ Skeleton image untuk alert (bukan foto asli)
- ✅ Data diproses secara lokal

## 🐛 Troubleshooting

### CUDA Out of Memory

```yaml
model:
  variant: "yolo11n-pose"  # Gunakan model lebih kecil
performance:
  half_precision: true      # Gunakan FP16
```

### FPS Rendah

```yaml
performance:
  frame_skip: 2  # Skip setiap 2 frame
video:
  width: 480     # Kurangi resolusi
  height: 360
```

### Telegram Tidak Mengirim

1. Pastikan bot token valid
2. Pastikan chat ID benar
3. Jalankan test: `python main.py --test-telegram`

## 📄 License

MIT License - Silakan gunakan dan modifikasi sesuai kebutuhan.

## 🤝 Contributing

Kontribusi sangat diterima! Silakan buat Pull Request atau Issue.

## 📞 Support

Jika ada pertanyaan atau masalah, silakan buat Issue di repository ini.

