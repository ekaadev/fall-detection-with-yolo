# 🚀 Quick Reference - Fall Detection System

## Cara Cepat Menggunakan Video

### 1️⃣ Demo Cepat (Preview Only)
```bash
python demo.py --video your_video.mp4
```
- Window akan terbuka menampilkan video dengan deteksi
- Tekan `q` untuk keluar, `p` untuk pause

---

### 2️⃣ Process & Save Output
```bash
python process_video.py your_video.mp4 --output result.mp4
```
- Memproses video dan menyimpan hasilnya
- File `result.mp4` berisi video dengan visualisasi deteksi

---

### 3️⃣ Process dengan Report JSON
```bash
python process_video.py your_video.mp4 --output result.mp4 --save-events
```
**Output:**
- `result.mp4` - Video processed
- `your_video.json` - Laporan fall events

---

### 4️⃣ Save Screenshot Fall Frames
```bash
python process_video.py your_video.mp4 --save-frames
```
**Output:**
- Screenshot di folder `output/frames/`
- Format: `fall_frame_245_1.jpg`

---

### 5️⃣ Process Tanpa Preview (Cepat)
```bash
python process_video.py your_video.mp4 --output result.mp4 --no-preview
```
- Tidak menampilkan window (lebih cepat)
- Cocok untuk processing batch

---

### 6️⃣ Process Banyak Video Sekaligus
```bash
# Process semua video di folder
python batch_process.py videos/

# Atau specify files
python batch_process.py video1.mp4 video2.mp4 video3.mp4
```

---

## Kontrol Keyboard (saat preview)

| Key | Fungsi |
|-----|--------|
| `q` | Quit/keluar |
| `p` | Pause/resume video |
| `r` | Reset detector |
| `s` | Save current frame |

---

## Command Lengkap

### process_video.py
```bash
python process_video.py INPUT [OPTIONS]

OPTIONS:
  --output, -o PATH       Save output video
  --save-events           Save JSON report
  --save-frames           Save fall frames
  --no-preview            No window (faster)
  --config, -c PATH       Custom config file
```

### batch_process.py
```bash
python batch_process.py INPUTS [OPTIONS]

OPTIONS:
  --output-dir, -o DIR    Output directory
  --save-events           Save JSON reports
  --save-frames           Save fall frames
  --no-preview            No windows
```

---

## Contoh Penggunaan Real

### Scenario: Analisis Video CCTV
```bash
# Step 1: Copy video dari CCTV
cp /path/to/cctv_footage.mp4 .

# Step 2: Process dengan full report
python process_video.py cctv_footage.mp4 \
  --output analyzed.mp4 \
  --save-events \
  --save-frames

# Step 3: Check hasil
cat cctv_footage.json  # Lihat report
ls output/frames/      # Lihat screenshots
vlc analyzed.mp4       # Play video hasil
```

### Scenario: Quick Check
```bash
# Cek cepat apakah ada fall
python demo.py --video test_video.mp4

# Lihat langsung, tekan 'q' jika sudah cukup
```

### Scenario: Batch Analysis
```bash
# Siapkan folder
mkdir cctv_videos

# Copy semua video ke folder
cp /camera1/*.mp4 cctv_videos/
cp /camera2/*.mp4 cctv_videos/

# Process semua sekaligus
python batch_process.py cctv_videos/ \
  --output-dir results \
  --save-events \
  --no-preview

# Check results
ls results/
```

---

## Tips Cepat

### ⚡ Lebih Cepat
```bash
# Gunakan --no-preview
python process_video.py input.mp4 --output result.mp4 --no-preview

# Atau edit config.yaml:
model:
  variant: "yolo11n-pose"  # Model tercepat
```

### 🎯 Lebih Akurat
```bash
# Edit config.yaml:
model:
  variant: "yolo11s-pose"  # Model lebih besar

fall_detection:
  confirmation_frames: 12   # Lebih konservatif
```

### 💾 Hemat Space
```bash
# Jangan save output video, hanya JSON
python process_video.py input.mp4 --save-events --no-preview

# Hanya dapat input.json
```

---

## Troubleshooting Cepat

| Problem | Solution |
|---------|----------|
| Video tidak bisa dibuka | Convert: `ffmpeg -i input.avi -c:v libx264 input.mp4` |
| Processing lambat | Gunakan `--no-preview` atau model `yolo11n-pose` |
| Terlalu banyak false alarm | Tingkatkan `confirmation_frames` di config |
| Banyak yang missed | Kurangi `confidence` threshold di config |

---

## File Output

### Video Output (`result.mp4`)
- Video original dengan overlay deteksi
- Bounding box pada setiap orang
- Status aktivitas (standing, sitting, fallen)
- Alert visual saat fall detected

### JSON Report (`input.json`)
```json
{
  "fall_events": [
    {
      "frame": 245,
      "timestamp": 8.17,
      "person_id": 1,
      "confidence": 0.85
    }
  ]
}
```

### Fall Frames (`output/frames/`)
- Screenshot setiap kali fall terdeteksi
- Format: `fall_frame_{frame}_{person}.jpg`

---

## Lihat Dokumentasi Lengkap

- **Video Guide**: `VIDEO_GUIDE.md`
- **README**: `README.md`
- **Config**: `config/config.yaml`

---

## Need Help?

```bash
# Lihat help
python process_video.py --help
python batch_process.py --help
python demo.py --help

# Check system
python benchmark.py
```

