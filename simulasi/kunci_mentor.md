# Kunci Simulasi (khusus mentor)

**Berikan ke siswa hanya `soal_simulasi.md` dan `dataset_simulasi.csv`**, di folder kosong. Kunci ini, `buat_dataset.py`, file inti, dan `panduan_membaca_grafik.pdf` jangan ikut. Panduan itu memuat jawaban: bagikan setelah simulasi selesai.

## Masalah yang sengaja ditanam (1.230 baris)

| Masalah | Jumlah | Penanganan yang diharapkan |
|---|---|---|
| Baris duplikat persis | 30 | hapus |
| `Mutu` kosong | 8 | hapus baris, label tidak boleh diisi |
| `Suhu` berisi teks `error` | 10 | jadikan kosong, lalu isi median |
| `pH` mustahil (-1, 15.8, 21, 77, 99) | 5 | jadikan kosong, lalu isi median |
| `DO` = -999 (sensor rusak) | 6 | jadikan kosong, lalu isi median |
| Nilai kosong: `DO` / `BOD` / `Kekeruhan` | 30 / 36 / 24 | isi median **data latih** |
| `id_sampel` | - | buang, bukan fitur |
| `TDS` dan `Konduktivitas` kembar (r = 0,99) | - | boleh buang salah satu |
| `Lokasi` berupa teks | - | one-hot encoding |

Setelah dibersihkan: 1.192 baris. Kelas 0 = 721 (60,5%), kelas 1 = 398 (33,4%), kelas 2 = 73 (6,1%).

Nilai tinggi pada `BOD` dan `Kekeruhan` kena batas IQR (34 dan 28 baris), tetapi itu nilai wajar. Menghapusnya adalah kesalahan.

```python
df = df.drop_duplicates().dropna(subset=['Mutu'])
df = df.drop(columns='id_sampel')
df['Suhu'] = pd.to_numeric(df['Suhu'], errors='coerce')
df.loc[~df['pH'].between(0, 14), 'pH'] = np.nan
df.loc[df['DO'] < 0, 'DO'] = np.nan
```

## Temuan EDA yang bagus

- Kelas sangat tidak seimbang (kelas 2 hanya 6,1%), jadi akurasi saja menyesatkan.
- `BOD` (r = 0,53) dan `DO` (r = -0,43) paling berkorelasi dengan `Mutu`. Rata-rata DO per kelas: 6,93 / 5,65 / 4,70.
- Hilir paling tercemar: 13% kelas 2, hulu hanya 2%.
- **Temuan tingkat lanjut:** korelasi `pH` hampir nol (0,01), tetapi sampel dengan pH di luar 6,5-8,5 tercemar 64%, di dalamnya 32%. Hubungannya tidak linear, jadi pH jangan dibuang.

## Skor acuan

Diukur dengan `Model` dari file inti setelah pembersihan di atas, 75:25, seed 42.

| Ukuran | Nilai |
|---|---|
| Parameter terbaik (dari validasi) | gini, max depth 7, min leaf 1 |
| F1 macro validasi | 0,753 |
| Akurasi data uji | 92,3% (selalu menebak kelas 0: 60,4%) |
| F1 macro data uji | 0,766 |
| Recall kelas 0 / 1 / 2 | 1,000 / 0,880 / 0,389 |
| Max depth 3 (pembanding) | F1 macro 0,600 |

Cara membaca skor siswa:

- Angka tidak akan sama persis kalau cara split mereka berbeda. F1 macro 0,70-0,80 wajar.
- Di bawah 0,65: biasanya max depth terlalu kecil atau tree salah.
- Di atas 0,90: periksa kebocoran data (label ikut jadi fitur, atau data uji ikut dilatih).
- Kelas 2 di data uji hanya sekitar 18 sampel, jadi satu sampel menggeser recall sekitar 6 poin. Jangan menilai dari selisih kecil.
- Oversampling sudah dicoba dan di sini **menurunkan** F1 macro validasi (0,753 → 0,726). Beri nilai kalau siswa mencobanya lalu memutuskan lewat validasi, bukan karena sekadar memakainya.

## Rubrik latihan (bukan rubrik resmi juri)

| Tahap | Butir | Poin |
|---|---|---|
| EDA (20) | statistik deskriptif / distribusi / korelasi dan outlier / daftar masalah data / 3 temuan berangka | 4 / 4 / 4 / 4 / 4 |
| Preprocessing (30) | duplikat / target kosong / teks jadi angka / nilai mustahil / median dari data latih | 3 / 3 / 3 / 5 / 6 |
| | buang ID dengan alasan / encoding Lokasi / stratified split 75:25 | 3 / 3 / 4 |
| ML (40) | impurity / best split / tree rekursif dan stopping / predict / 3 kelas / tuning pakai validasi | 8 / 10 / 10 / 4 / 4 / 4 |
| Evaluasi + GUI (10) | confusion matrix 3x3 / metrik per kelas dan macro / GUI ubah parameter / prediksi satu sampel | 3 / 3 / 3 / 1 |
