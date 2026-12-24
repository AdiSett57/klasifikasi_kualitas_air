# Simulasi LKS AI: Klasifikasi Mutu Air

Waktu total 7 jam. Dikerjakan tim berdua.

## Aturan

- Mulai dari file kosong. Tanpa internet, tanpa catatan, tanpa source code lama.
- Library: NumPy, Pandas, Matplotlib, Seaborn, Tkinter. Scikit-learn tidak boleh.
- Waktu yang tersisa dari satu tahap tidak pindah ke tahap berikutnya.

## Data

File `dataset_simulasi.csv`. Data ini buatan untuk latihan, bukan hasil pengukuran sungai asli.

| Kolom | Arti |
|---|---|
| id_sampel | nomor sampel |
| Lokasi | titik pengambilan: hulu, tengah, hilir |
| pH | tingkat keasaman |
| Suhu | suhu air (°C) |
| DO | oksigen terlarut (mg/L) |
| BOD | kebutuhan oksigen biologis (mg/L) |
| Kekeruhan | NTU |
| TDS | zat padat terlarut (mg/L) |
| Konduktivitas | daya hantar listrik (µS/cm) |
| **Mutu** | **target**: 0 = baik, 1 = tercemar ringan, 2 = tercemar berat |

## Ketentuan model

- Pembagian data latih : data uji = **75 : 25**, stratified, seed 42.
- Metrik utama: **F1 macro**.

## Tahap I: EDA (2 jam, 20 poin)

Kerjakan di `tahap1_eda.py`.

1. Tampilkan struktur data dan statistik deskriptif.
2. Tampilkan distribusi tiap fitur dan distribusi kelas.
3. Tampilkan korelasi dan cari outlier.
4. Daftar semua masalah yang kalian temukan pada data.
5. Tulis minimal 3 temuan penting. Tiap temuan memakai angka dan menyebut tindak lanjutnya.

## Tahap II: Preprocessing (2 jam, 30 poin)

Kerjakan di `tahap2_preprocessing.py`.

1. Bersihkan semua masalah dari Tahap I.
2. Tentukan kolom mana yang dipakai sebagai fitur.
3. Ubah data kategori menjadi angka.
4. Bagi data sesuai ketentuan model.
5. Simpan hasilnya ke `train_bersih.csv` dan `test_bersih.csv`.
6. Tulis alasan tiap keputusan dalam komentar.

## Tahap III: Machine Learning (2 jam, 40 poin)

Kerjakan di `tahap3_model.py`.

1. Buat Decision Tree sendiri untuk 3 kelas.
2. Coba beberapa parameter dan bandingkan dengan **data validasi** (diambil dari data latih).
3. Tampilkan parameter terbaik beserta skor latih dan validasinya.

## Tahap IV: Evaluasi dan GUI (1 jam, 10 poin)

Kerjakan di `tahap4_gui.py`.

GUI Tkinter yang bisa:

1. Memuat data.
2. Mengubah parameter lalu melatih ulang.
3. Menampilkan confusion matrix, precision, recall, dan F1 tiap kelas untuk data uji.
4. Memprediksi satu sampel baru.

Data uji dipakai **setelah** parameter dipilih. Jangan mengubah parameter karena melihat hasil data uji.

## Presentasi (hari berikutnya)

Siapkan penjelasan 10 menit: temuan data, keputusan preprocessing, cara kerja tree, dan hasil model. Juri boleh meminta kalian mengubah kode secara langsung.
