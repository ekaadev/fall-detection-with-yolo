# 🎥 Video Processing Guide

## Quick Start

### 1. Simple Demo dengan Video

```bash
python demo.py --video path/to/video.mp4
```

**Kontrol:**
- `q` - Quit
- `r` - Reset detector
- `p` - Pause/Resume
- `s` - Save current frame

---

### 2. Process Video dengan Output

```bash
python process_video.py input.mp4 --output result.mp4
```

**Output:**
- `result.mp4` - Video dengan visualisasi deteksi

---

### 3. Process dengan Save Events

```bash
python process_video.py input.mp4 --output result.mp4 --save-events
```

**Output:**
- `result.mp4` - Video processed
- `input.json` - Fall events dalam format JSON

Contoh JSON output:
```json
{
  "video_file": "input.mp4",
  "processed_date": "2026-01-05T20:30:00",
  "statistics": {
    "total_frames": 900,
    "processed_frames": 900,
    "processing_time": 45.2,
    "average_fps": 19.9
  },
  "fall_events": [
    {
      "frame": 245,
      "timestamp": 8.17,
      "person_id": 1,
      "confidence": 0.85,
      "position": {"x": 320, "y": 240}
    }
  ]
}
```

---

### 4. Save Fall Frames

```bash
python process_video.py input.mp4 --save-frames
```

**Output:**
- `output/frames/fall_frame_245_1.jpg` - Screenshot saat fall detected

---

### 5. Process Tanpa Preview (Lebih Cepat)

```bash
python process_video.py input.mp4 --output result.mp4 --no-preview
```

Berguna untuk:
- Processing di server tanpa GUI
- Batch processing yang lebih cepat
- Background processing

---

### 6. Batch Processing Multiple Videos

```bash
# Process satu folder
python batch_process.py videos/

# Process multiple files
python batch_process.py video1.mp4 video2.mp4 video3.mp4

# Dengan semua fitur
python batch_process.py videos/ \
  --output-dir results \
  --save-events \
  --save-frames \
  --no-preview
```

---

## Workflow Lengkap

### Scenario 1: Analisis Video Tunggal

```bash
# Step 1: Process video
python process_video.py footage.mp4 \
  --output analyzed.mp4 \
  --save-events \
  --save-frames

# Output:
# - analyzed.mp4: Video dengan deteksi
# - footage.json: Event details
# - output/frames/: Screenshots
```

### Scenario 2: Analisis Banyak Video

```bash
# Step 1: Siapkan folder videos
mkdir videos
# Copy semua video ke folder videos/

# Step 2: Process semua
python batch_process.py videos/ \
  --output-dir results \
  --save-events \
  --no-preview

# Step 3: Review hasil
ls results/
# processed_video1.mp4
# processed_video2.mp4
# video1.json
# video2.json
```

### Scenario 3: Quick Check

```bash
# Hanya cek apakah ada fall, tanpa save
python demo.py --video test.mp4

# Tekan 'q' untuk stop jika sudah lihat
```

---

## Tips & Tricks

### 1. Optimize Processing Speed

```bash
# Gunakan model lebih kecil
# Edit config/config.yaml:
model:
  variant: "yolo11n-pose"  # Tercepat

# Disable preview
python process_video.py input.mp4 --no-preview --output result.mp4
```

### 2. Adjust Sensitivity

Edit `config/config.yaml`:

**Lebih Sensitif (deteksi lebih banyak):**
```yaml
fall_detection:
  confirmation_frames: 5        # Default: 8
  aspect_ratio_threshold: 1.2   # Default: 1.0
```

**Lebih Konservatif (kurangi false positive):**
```yaml
fall_detection:
  confirmation_frames: 12       # Default: 8
  aspect_ratio_threshold: 0.8   # Default: 1.0
  hip_height_threshold: 0.4     # Default: 0.5
```

### 3. Extract Specific Fall Frames

```bash
# Process dengan save-frames
python process_video.py input.mp4 --save-frames

# Frames tersimpan di output/frames/
# Nama: fall_frame_{frame_number}_{person_id}.jpg
```

### 4. Get JSON Report Only

```bash
# Process tanpa save output video
python process_video.py input.mp4 --save-events --no-preview

# Hanya generate input.json tanpa result.mp4
```

---

## Troubleshooting

### Video tidak bisa dibuka
```bash
# Check codec dengan ffprobe
ffprobe input.mp4

# Convert jika perlu
ffmpeg -i input.mp4 -c:v libx264 -c:a aac output.mp4
```

### Processing lambat
```bash
# Gunakan model lebih kecil
# Edit config.yaml: variant: "yolo11n-pose"

# Atau kurangi resolusi video
ffmpeg -i input.mp4 -vf scale=640:480 input_small.mp4
```

### False positive terlalu banyak
```bash
# Tingkatkan confirmation_frames di config.yaml
confirmation_frames: 12  # Default: 8
```

### Missed detections
```bash
# Kurangi confidence threshold
# Edit config.yaml:
model:
  confidence: 0.3  # Default: 0.5
```

---

## Output Format

### JSON Event Format

```json
{
  "frame": 245,           // Frame number
  "timestamp": 8.17,      // Time in seconds
  "person_id": 1,         // Person identifier
  "confidence": 0.85,     // Detection confidence (0-1)
  "position": {
    "x": 320,             // X coordinate
    "y": 240              // Y coordinate
  }
}
```

### Saved Frame Naming

```
fall_frame_{frame_number}_{person_id}.jpg

Examples:
- fall_frame_245_1.jpg
- fall_frame_387_2.jpg
```

---

## Advanced Usage

### Custom Configuration

```bash
# Gunakan config custom
python process_video.py input.mp4 \
  --config custom_config.yaml \
  --output result.mp4
```

### Integrate dengan Script Lain

```python
from process_video import VideoFallProcessor

processor = VideoFallProcessor(
    input_path="video.mp4",
    output_path="result.mp4",
    save_events=True
)
processor.initialize()
processor.process()

# Access results
print(f"Falls detected: {len(processor.stats['fall_events'])}")
```

---

## FAQ

**Q: Apakah bisa real-time dari webcam?**
A: Ya, gunakan `python main.py` untuk monitoring real-time.

**Q: Berapa lama processing 1 menit video?**
A: Tergantung hardware:
- GPU (GTX 1650): ~3-5 detik per menit video
- CPU only: ~15-30 detik per menit video

**Q: Format video apa yang didukung?**
A: Semua format yang didukung OpenCV: MP4, AVI, MOV, MKV, dll.

**Q: Apakah bisa detect multiple persons?**
A: Ya, sistem bisa detect multiple persons sekaligus.

**Q: Apakah data tersimpan?**
A: Hanya keypoints yang diproses. Original video tidak disimpan kecuali Anda specify output.

