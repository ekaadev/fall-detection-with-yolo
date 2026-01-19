# Penjelasan Algoritma Fall Detection

Dokumen ini menjelaskan rumus dan logika teknis yang digunakan dalam sistem deteksi jatuh (Fall Detection System) berbasis YOLOv11-Pose di project ini.

## 1. Indikator Utama (Physic Indicators)

Sistem menghitung 6 parameter fisika dari koordinat kerangka tubuh (keypoints) yang dideteksi oleh AI:

### a. Aspect Ratio (Rasio Dimensi Tubuh)
Mengukur perbandingan tinggi dan lebar bounding box.

$$ \text{Aspect Ratio} = \frac{\text{Tinggi Badan}}{\text{Lebar Badan}} $$

*   **Logika**:
    *   **> 1.0 (Tinggi)**: Kemungkinan besar **Berdiri**.
    *   **< 1.0 (Lebar)**: Kemungkinan besar **Jatuh** atau **Tidur**.

### b. Hip Height Ratio (Rasio Tinggi Pinggul)
Mengukur penurunan posisi pinggul relatif terhadap posisi referensi saat berdiri.

$$ \text{Hip Ratio} = \frac{\text{Tinggi Pinggul Saat Ini (dari bawah frame)}}{\text{Tinggi Pinggul Referensi}} $$

*   **Logika**:
    *   **Mendekati 1.0**: Normal (Berdiri).
    *   **< 0.6**: Pinggul turun drastis (Indikasi jatuh atau duduk).

### c. Body Orientation (Sudut Kemiringan)
Menghitung sudut kemiringan garis tulang belakang (bahu ke pinggul) terhadap garis vertikal.

$$ \text{Sudut} = |\text{degrees}(\text{atan2}(dx, -dy))| $$

*   **Logika**:
    *   **0°**: Tegak lurus.
    *   **90°**: Horizontal (Tidur).
    *   **> 45°**: Miring signifikan (Bahaya).

### d. Vertical Velocity (Kecepatan Jatuh)
Mengukur seberapa cepat subjek bergerak ke arah bawah.

$$ V = \frac{PosisiY_{baru} - PosisiY_{lama}}{Waktu_{baru} - Waktu_{lama}} $$

*   **Logika**: Nilai positif besar menunjukkan gerakan cepat ke arah bawah (gravitasi).

### e. Head Below Hip
Pengecekan sederhana apakah posisi kepala lebih rendah dari pinggul.
*   **Logika**: `Y_Hidung > Y_Pinggul` (karena koordinat Y bertambah ke bawah). Jika ya, ini indikator kuat jatuh atau jungkir balik.

---

## 2. Algoritma Penilaian (Weighted Scoring)

Sistem tidak bergantung pada satu indikator saja, melainkan menggunakan sistem poin penalti. Jika total poin melebihi ambang batas, status berubah menjadi **FALLEN**.

| Kondisi | Poin Penalti |
| :--- | :--- |
| **Pinggul Turun Drastis** (Ratio < 0.6) | **+ 2.5** |
| **Badan Miring Ekstrem** (> 45°) | **+ 2.0** |
| **Tubuh Horizontal** (Ratio < 0.9) | **+ 2.0** |
| **Kepala di Bawah Pinggul** | **+ 2.0** |
| **Gerakan Cepat ke Bawah** | **+ 1.5** |

**Rumus Keputusan:**

$$ \text{Score} = \frac{\text{Total Poin}}{\text{Max Poin}} $$

> **Status FALLEN aktif jika Score ≥ 0.5 (50%)**

---

## 3. Klasifikasi Aktivitas (Status Display)

Sistem membedakan aktivitas sehari-hari untuk menghindari False Positive (salah deteksi):

1.  **STANDING (Berdiri)**
    *   Badan tegak (Sudut < 40°)
    *   Rasio dimensi normal (Tinggi > Lebar)

2.  **SITTING (Duduk)**
    *   Pinggul turun (Ratio < 0.8)
    *   **TAPI** badan tetap relatif tegak (Sudut < 40°)
    *   *Sistem tahu ini bukan jatuh karena badannya tidak miring.*

3.  **FALLEN (Jatuh)**
    *   Pinggul turun drastis
    *   **DAN** badan miring/horizontal
    *   **ATAU** kepala berada di bawah pinggul
