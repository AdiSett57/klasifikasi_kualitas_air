# Pertemuan 6 - Pandas untuk EDA dan Data Preprocessing
# Fokus LKS AI Jatim: EDA (20%) dan data preprocessing (30%).
# Tujuan: menyiapkan dataset untuk Decision Tree from Scratch tanpa Scikit-learn.
# Library: Pandas dan NumPy saja. Materi ini berjalan offline.
#
# Simpan dataset_water_quality.csv di folder latihan yang sama dengan file ini.
# Buka terminal pada folder tersebut, kemudian jalankan:
# python pertemuan_6_pandas_eda_preprocessing.py
#
# Alur:
# 1. Pemeriksaan struktur dan kualitas data.
# 2. Validasi tipe data, label dan duplikasi.
# 3. Stratified train-test split.
# 4. EDA statistik pada training; imputation, evaluasi outlier, feature selection.
# 5. Transformasi training dan testing menggunakan parameter yang sama.
# 6. Verifikasi data akhir; ekspor opsional untuk latihan berikutnya.
#
# Pemeriksaan kualitas awal dilakukan pada seluruh data, tetapi statistik yang
# dipakai untuk keputusan model dan preprocessing dipelajari dari training.
# Testing tidak digunakan untuk memilih parameter model atau preprocessing.

import numpy as np
import pandas as pd

CSV_PATH = 'dataset_water_quality.csv'
TARGET = 'Target'
FITUR = ['pH', 'Suhu', 'DO', 'Kekeruhan']
TEST_RATIO = 0.20       # contoh 80:20; saat lomba ikuti rasio dari juri
SEED = 42              # pengacakan yang dapat diulang

SIMULASI_DATA_KOTOR = False  # True: buat masalah data buatan pada salinan CSV
TAMPILKAN_JAWABAN = False   # True: jalankan kunci jawaban latihan
EKSPOR_HASIL = False        # True: simpan training/testing ke CSV baru
TERAPKAN_CLIPPING = False   # True hanya sebagai eksperimen IQR, bukan default
SKALA = 'none'              # 'none', 'minmax', atau 'standard'
# Decision Tree pada fitur numerik umumnya tidak membutuhkan scaling;
# Min-Max/standardisasi tetap dipelajari karena tercantum dalam kisi-kisi.

# -----------------------------------------------------------------------------------------------------
# 1. Data Preparation: baca dan periksa kualitas dataset

try:
    df_asli = pd.read_csv(CSV_PATH)
except FileNotFoundError:
    raise SystemExit('CSV tidak ditemukan. Jalankan Python dari folder yang berisi dataset_water_quality.csv.')

kolom_wajib = FITUR + [TARGET]
kolom_kurang = [c for c in kolom_wajib if c not in df_asli.columns]
if kolom_kurang:
    raise ValueError(f'Kolom tidak ditemukan: {kolom_kurang}')

# Gunakan kolom yang diketahui dari soal. Index/ID tambahan tidak otomatis
# menjadi fitur prediksi.
df = df_asli[kolom_wajib].copy()

print('1. PEMERIKSAAN DATA AWAL')
print('Shape dataset asli:', df.shape)
print(df.head())
print('\nTipe data:')
print(df.dtypes)
print('\nMissing values:')
print(df.isna().sum())
print('Duplikasi baris lengkap:', df.duplicated().sum())
print('Label asli:')
print(df[TARGET].value_counts(dropna=False).sort_index())
# CSV asli: 750 baris, 4 fitur, 1 target; 581 kelas 0, 169 kelas 1.
# Arti 0/1 perlu dikonfirmasi dari deskripsi soal. Jangan menebak label.
print('________________________________________________\n')

# -----------------------------------------------------------------------------------------------------
# 2. Simulasi data kotor (opsional) dan pembersihan dasar
# Dataset latihan asli bersih. Agar siswa bisa belajar menangani masalah nyata,
# kita sengaja membuat missing value, teks tidak valid, inf, label tidak valid
# dan duplikasi pada salinan. Bukan mengubah file sumber.

if SIMULASI_DATA_KOTOR:
    df.loc[0, 'pH'] = np.nan
    df['Suhu'] = df['Suhu'].astype(object)
    df.loc[1, 'Suhu'] = 'error'
    df.loc[2, 'DO'] = np.inf
    df.loc[3, TARGET] = np.nan
    df.loc[4, TARGET] = 9
    df = pd.concat([df, df.iloc[[5]]], ignore_index=True)
    print('Mode simulasi aktif. Data kotor buatan ditambahkan pada salinan.')

# to_numeric(errors='coerce') mengubah teks nonnumerik menjadi NaN.
# Nilai infinity tidak dapat dipakai untuk perhitungan model: ubah ke NaN.
# Tipe data target juga dikonversi, tetapi target kosong tidak boleh diimputasi.
for c in kolom_wajib:
    df[c] = pd.to_numeric(df[c], errors='coerce')

df = df.replace([np.inf, -np.inf], np.nan)

print('2. PEMBERSIHAN DASAR')
print('Missing value setelah konversi tipe:')
print(df.isna().sum())

# Target harus termasuk kelas yang sah dari soal. Untuk studi kasus ini 0 atau 1.
label_valid = df[TARGET].isin([0, 1])
print('Jumlah baris label kosong/tidak valid:', (~label_valid).sum())
df = df.loc[label_valid].copy()   # tidak mengarang/mengimputasi label
df[TARGET] = df[TARGET].astype(int)

# Hapus baris identik jika dapat dipastikan merupakan duplikasi yang tidak perlu.
# Untuk data pengukuran berulang yang sah atau memiliki ID/timestamp, telaah
# terlebih dahulu sebelum menghapus. Pada latihan ini tidak ada ID pengukuran.
jumlah_duplikat = df.duplicated().sum()
df = df.drop_duplicates().reset_index(drop=True)
print('Duplikasi baris lengkap yang dihapus:', jumlah_duplikat)
print('Shape setelah pembersihan dasar:', df.shape)

# Jika hanya fiturnya identik, tetapi target berbeda, jangan langsung menghapus.
# Ini perlu diteliti karena dapat berupa pengukuran berulang atau konflik label.
duplikat_fitur = df.duplicated(subset=FITUR, keep=False).sum()
print('Baris dengan kombinasi fitur identik:', duplikat_fitur)
# Jika data memiliki pengukuran berulang dari objek yang sama, split sebaiknya
# mempertimbangkan grup objek tersebut supaya observasi terkait tidak bocor.

if set(df[TARGET].unique()) != {0, 1}:
    raise ValueError('Kedua kelas 0 dan 1 harus tersedia untuk latihan klasifikasi.')

print('________________________________________________\n')

# -----------------------------------------------------------------------------------------------------
# 3. Stratified Train-Test Split
# Mengapa stratified? Proporsi target pada dataset tidak seimbang.
# Random split biasa dapat menghasilkan distribusi kelas yang jauh berbeda.
# Stratified split mengacak setiap kelas terpisah, lalu menggabungkannya.
#
# Rumus jumlah testing untuk kelas k:
#     n_test_k = round(n_k * test_ratio)
# Pembulatan per kelas dapat membuat rasio total sedikit berbeda.
# Minimal satu sampel training dan satu testing untuk setiap kelas pada contoh ini.

def stratified_split(data, target, test_ratio=0.2, seed=42):
    if not 0 < test_ratio < 1:
        raise ValueError('test_ratio harus di antara 0 dan 1.')

    rng = np.random.default_rng(seed)
    posisi_train = []
    posisi_test = []
    label = data[target].to_numpy()

    for kelas in np.unique(label):
        posisi = np.flatnonzero(label == kelas)
        if len(posisi) < 2:
            raise ValueError(f'Kelas {kelas} terlalu sedikit untuk split ini.')

        posisi = rng.permutation(posisi)
        n_test = int(round(len(posisi) * test_ratio))
        n_test = max(1, min(n_test, len(posisi) - 1))

        posisi_test.extend(posisi[:n_test])
        posisi_train.extend(posisi[n_test:])

    # Acak lagi agar baris tidak berkelompok menurut urutan kelas.
    posisi_train = rng.permutation(posisi_train)
    posisi_test = rng.permutation(posisi_test)

    # iloc menerima posisi integer, sehingga X dan y tetap berada pada baris sama.
    return data.iloc[posisi_train].copy(), data.iloc[posisi_test].copy()


train, test = stratified_split(df, TARGET, TEST_RATIO, SEED)

def distribusi_target(data):
    jumlah = data[TARGET].value_counts().sort_index()
    persen = jumlah / len(data) * 100
    return pd.DataFrame({'Jumlah': jumlah, 'Persentase (%)': persen.round(2)})

print('3. STRATIFIED TRAIN-TEST SPLIT')
print('Training:', train.shape)
print('Testing:', test.shape)
print('\nDistribusi training:')
print(distribusi_target(train))
print('\nDistribusi testing:')
print(distribusi_target(test))
print('Index training dan testing tumpang tindih:',
      len(train.index.intersection(test.index)))
# Pada data asli, hasil per kelas: train 465/135, test 116/34 (total 600/150).
# Index asli dipertahankan agar mudah memeriksa tidak ada pemakaian baris ganda.
# Untuk optimasi parameter di pertemuan 10, pisahkan lagi validation dari
# training (atau gunakan cross-validation), bukan dari testing akhir.
print('________________________________________________\n')

# -----------------------------------------------------------------------------------------------------
# 4. Exploratory Data Analysis (EDA) pada training
# Fokus EDA: struktur, statistik, distribusi, hubungan antarfitur dan target.
# Grafik distribusi, boxplot, scatter dan heatmap masuk pertemuan 7.
# Kita memeriksa training untuk mendapatkan insight tanpa memilih keputusan
# preprocessing berdasarkan testing.

print('4. EXPLORATORY DATA ANALYSIS')
print('Statistik deskriptif training:')
print(train[FITUR].describe().round(3))

# Range = max - min. Skewness mengukur asimetri distribusi.
# Skewness mendekati nol berarti asimetri kecil, bukan bukti data normal.
statistik = train[FITUR].agg(['mean', 'median', 'min', 'max', 'std', 'skew'])
statistik.loc['range'] = train[FITUR].max() - train[FITUR].min()
print('\nRingkasan statistik:')
print(statistik.round(3))

print('\nRata-rata fitur per kelas target:')
print(train.groupby(TARGET)[FITUR].mean().round(3))

# Pearson: hubungan linear antar variabel; -1 sampai +1.
# Untuk target biner 0/1, korelasi Pearson memberi petunjuk asosiasi linear
# (point-biserial). Korelasi kecil tidak berarti fitur pasti tidak berguna.
# Decision Tree dapat menangkap pola nonlinear dan interaksi antarfitur.
print('\nMatriks korelasi fitur:')
print(train[FITUR].corr().round(3))

korelasi_target = train[FITUR + [TARGET]].corr()[TARGET].drop(TARGET)
print('\nKorelasi fitur terhadap target:')
print(korelasi_target.round(3))
print('Urutan magnitudo korelasi (bukan dasar tunggal feature selection):')
print(korelasi_target.abs().sort_values(ascending=False).round(3))

print('\nDistribusi kelas seluruh data setelah pembersihan dasar:')
print(distribusi_target(df))
# Insight yang harus dijelaskan siswa:
# - Jumlah data tiap kelas tidak seimbang: accuracy saja tidak cukup.
# - Fitur memiliki satuan/rentang berbeda, tetapi Decision Tree tidak
#   bergantung pada perhitungan jarak sehingga scaling umumnya tidak perlu.
# - Korelasi tidak membuktikan sebab-akibat. Nilai statistik belum cukup
#   untuk menyimpulkan sungai layak secara nyata.
print('________________________________________________\n')

# -----------------------------------------------------------------------------------------------------
# 5. Missing Values: belajar fit di training, transform kedua subset
# Pilihan untuk fitur numerik:
# - mean   : rata-rata, sensitif terhadap nilai ekstrem.
# - median : nilai tengah, biasanya lebih tahan terhadap nilai ekstrem.
# - drop   : membuang baris/kolom dengan alasan yang dapat dipertanggungjawabkan.
# Di latihan ini kita pilih median dengan alasan sederhana dan robust.
#
# Parameter median berasal dari training saja:
#    median_train = median(X_train)
#    X_train = isi missing menggunakan median_train
#    X_test  = isi missing menggunakan median_train yang sama
# Jangan fillna dengan median dari seluruh data atau menghitung median baru dari test.

X_train = train[FITUR].copy()
X_test = test[FITUR].copy()
y_train = train[TARGET].copy()
y_test = test[TARGET].copy()

print('5. MISSING VALUE')
print('Missing training sebelum imputasi:\n', X_train.isna().sum())
print('Missing testing sebelum imputasi:\n', X_test.isna().sum())

# Jika semua nilai fitur training kosong, median tidak dapat dipelajari.
# Hapus fitur tersebut dari kedua subset atau pilih metode yang disetujui juri.
fitur_kosong = X_train.columns[X_train.isna().all()].tolist()
if fitur_kosong:
    X_train = X_train.drop(columns=fitur_kosong)
    X_test = X_test.drop(columns=fitur_kosong)

if X_train.shape[1] == 0:
    raise ValueError('Tidak ada fitur yang dapat digunakan.')

median_train = X_train.median()
X_train = X_train.fillna(median_train)
X_test = X_test.fillna(median_train)

print('Median training:\n', median_train.round(3))
print('Missing training sesudah imputasi:', X_train.isna().sum().sum())
print('Missing testing sesudah imputasi:', X_test.isna().sum().sum())
# Pada CSV asli tidak ada missing value. Aktifkan SIMULASI_DATA_KOTOR untuk
# melihat dampak imputasi. Label tidak pernah diisi dengan median.
print('________________________________________________\n')

# -----------------------------------------------------------------------------------------------------
# 6. Outlier dengan IQR
# Rumus:
# Q1 = percentile 25, Q3 = percentile 75, IQR = Q3 - Q1.
# Lower bound = Q1 - 1.5*IQR
# Upper bound = Q3 + 1.5*IQR
#
# Di luar batas = kandidat outlier, bukan otomatis kesalahan.
# Fitur konstan (IQR=0) perlu ditelaah dan dapat dipertimbangkan untuk dibuang
# jika memang seluruh nilainya sama. IQR=0 tidak selalu berarti kolom konstan.

def batas_iqr(data):
    q1 = data.quantile(0.25)
    q3 = data.quantile(0.75)
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


bawah, atas = batas_iqr(X_train)
mask_outlier_train = X_train.lt(bawah) | X_train.gt(atas)
mask_outlier_test = X_test.lt(bawah) | X_test.gt(atas)

print('6. DETEKSI OUTLIER')
ringkasan_iqr = pd.DataFrame({
    'Batas bawah': bawah,
    'Batas atas': atas,
    'Outlier training': mask_outlier_train.sum(),
    'Outlier testing': mask_outlier_test.sum()
})
print(ringkasan_iqr.round(3))
print('Baris training terindikasi:', mask_outlier_train.any(axis=1).sum())
print('Baris testing terindikasi:', mask_outlier_test.any(axis=1).sum())

# Contoh terpisah dengan nilai ekstrem buatan supaya rumus terlihat jelas.
contoh_do = pd.Series([5, 5.5, 6, 6.5, 7, 25], name='DO')
batas_min, batas_max = batas_iqr(contoh_do)
print('Contoh DO ekstrem buatan:', contoh_do[(contoh_do < batas_min) |
                                               (contoh_do > batas_max)].tolist())

# Pilihan lain selain menghapus: clipping/winsorizing pada nilai ekstrem.
# Ini eksperimen, bukan aturan wajib. Karena nilai nyata bisa penting untuk
# klasifikasi kualitas air, default-nya mempertahankan seluruh nilai.
# Jangan membuang baris testing yang sulit untuk mempercantik skor.
if TERAPKAN_CLIPPING:
    X_train = X_train.clip(lower=bawah, upper=atas, axis=1)
    X_test = X_test.clip(lower=bawah, upper=atas, axis=1)
    print('Clipping diterapkan dengan batas training.')
else:
    print('Nilai asli dipertahankan; clipping tidak diterapkan.')

print('________________________________________________\n')

# -----------------------------------------------------------------------------------------------------
# 7. Encoding kategorikal (contoh hipotetis)
# Dataset kualitas air berisi feature numerik. Tidak perlu encoding pada
# dataset asli. Jika soal lain memiliki kategori nominal, gunakan one-hot.
# Contoh: asal lokasi = Hulu, Tengah, Hilir (sekadar contoh, bukan kolom CSV).
#
# Fit kategori berdasarkan training. Kolom testing harus sama dengan training.
# Kategori baru yang belum dikenal menjadi seluruh indikator 0 pada contoh ini;
# pada aplikasi nyata, tetapkan penanganan kategori unknown secara eksplisit.
# Jangan memberi kode 1,2,3 pada kategori nominal tanpa alasan, karena pohon
# dapat menggunakan urutan angka tersebut seolah-olah bermakna.

kategori_train = pd.DataFrame({'Lokasi': ['Hulu', 'Tengah', 'Hilir', 'Hulu']})
kategori_test = pd.DataFrame({'Lokasi': ['Hilir', 'Baru']})

encoded_train = pd.get_dummies(kategori_train, columns=['Lokasi'], dtype=int)
encoded_test = pd.get_dummies(kategori_test, columns=['Lokasi'], dtype=int)
encoded_test = encoded_test.reindex(columns=encoded_train.columns, fill_value=0)

print('7. CONTOH ONE-HOT ENCODING (DATA BUATAN)')
print('Training:')
print(encoded_train)
print('Testing dengan kolom yang sama:')
print(encoded_test)
print('Encoding tidak diterapkan pada data kualitas air asli karena tidak diperlukan.')
print('________________________________________________\n')

# -----------------------------------------------------------------------------------------------------
# 8. Feature Engineering dan Feature Selection
# Feature engineering membuat representasi fitur baru.
# Feature selection memilih fitur yang akan digunakan model.
# Contoh fitur baru pH_dev = abs(pH - 7) untuk eksperimen matematika.
# Jangan menyimpulkan fitur ini pasti meningkatkan akurasi atau menjadi standar
# kelayakan ikan. Bandingkan hasil model dengan validation jika ingin memakainya.

if 'pH' in X_train.columns:
    contoh_engineering = X_train['pH'].sub(7).abs()
    print('8. FEATURE ENGINEERING / SELECTION')
    print('Contoh kandidat fitur abs(pH-7), lima nilai:')
    print(contoh_engineering.head())
    print('Kandidat tidak ditambahkan ke fitur model secara default.')

# Fitur konstan di training tidak bisa menghasilkan pemisahan dua cabang.
# Hapus berdasarkan training saja, lalu terapkan pilihan kolom yang sama ke test.
fitur_konstan = X_train.columns[X_train.nunique() <= 1].tolist()
fitur_terpilih = [c for c in X_train.columns if c not in fitur_konstan]

if not fitur_terpilih:
    raise ValueError('Semua fitur konstan; tidak ada fitur valid untuk model.')

X_train = X_train[fitur_terpilih].copy()
X_test = X_test[fitur_terpilih].copy()
print('Fitur kosong training:', fitur_kosong)
print('Fitur konstan training:', fitur_konstan)
print('Fitur terpilih:', fitur_terpilih)

# Jangan membuang fitur hanya karena korelasinya kecil: Decision Tree dapat
# menemukan hubungan nonlinear. Gunakan validasi untuk membandingkan pilihan.
print('________________________________________________\n')

# -----------------------------------------------------------------------------------------------------
# 9. Normalisasi / Standardisasi (opsional)
# Min-Max: (x - min_train) / (max_train - min_train)
# Z-Score: (x - mean_train) / std_train
# Parameter didapat hanya dari training, kemudian transform kedua subset.
# Dengan Min-Max, data test bisa di luar 0..1 apabila melampaui rentang training.
# Umumnya Tree tidak perlu scaling; mode none adalah default untuk latihan.

def scaling(train_x, test_x, metode='none'):
    if metode == 'none':
        return train_x.copy(), test_x.copy()

    if metode == 'minmax':
        pusat = train_x.min()
        pembagi = train_x.max() - pusat
    elif metode == 'standard':
        pusat = train_x.mean()
        pembagi = train_x.std(ddof=0)
    else:
        raise ValueError('Metode scaling tidak dikenal.')

    pembagi = pembagi.replace(0, 1)  # pembagi aman untuk fitur konstan
    return (train_x - pusat) / pembagi, (test_x - pusat) / pembagi


X_train, X_test = scaling(X_train, X_test, SKALA)
print('9. SCALING')
print('Metode:', SKALA)
print('Lima baris training:')
print(X_train.head().round(4))
print('________________________________________________\n')

# -----------------------------------------------------------------------------------------------------
# 10. Imbalanced dataset: contoh oversampling (tidak diterapkan secara default)
# Kelas 0 jauh lebih banyak daripada 1. Jangan menyeimbangkan seluruh dataset
# sebelum split. Jika diperlukan, lakukan hanya pada training dalam setiap
# percobaan validasi; testing tetap mencerminkan distribusi aslinya.
#
# Random oversampling = menduplikasi sampel kelas minoritas secara acak.
# Dapat meningkatkan perhatian terhadap kelas minoritas, tetapi tidak selalu
# meningkatkan F1-score dan dapat meningkatkan overfitting.
# Untuk Decision Tree, class weighting juga dapat dipertimbangkan kemudian.

def contoh_oversampling(train_x, train_y, seed=42):
    rng = np.random.default_rng(seed)
    label = train_y.to_numpy()
    kelas, jumlah = np.unique(label, return_counts=True)
    n_maks = jumlah.max()
    posisi = []

    for k, n in zip(kelas, jumlah):
        kandidat = np.flatnonzero(label == k)
        posisi.extend(kandidat)
        posisi.extend(rng.choice(kandidat, size=n_maks - n, replace=True))

    posisi = rng.permutation(posisi)
    return (train_x.iloc[posisi].reset_index(drop=True),
            train_y.iloc[posisi].reset_index(drop=True))


X_demo_balance, y_demo_balance = contoh_oversampling(X_train, y_train, SEED)
print('10. IMBALANCE (CONTOH, BUKAN DEFAULT MODEL)')
print('Sebelum:', y_train.value_counts().sort_index().to_dict())
print('Contoh setelah oversampling:', y_demo_balance.value_counts().sort_index().to_dict())
print('Testing tetap:', y_test.value_counts().sort_index().to_dict())
print('Data training utama tidak diganti oleh data oversampling.')
print('________________________________________________\n')

# -----------------------------------------------------------------------------------------------------
# 11. Validasi Data Akhir
# Periksa beberapa hal sebelum memanggil model:
# - Feature/label berpasangan, jumlah baris sama.
# - Kolom training/test identik dan urutannya sama.
# - Tidak ada missing/infinity; target hanya 0 atau 1.
# - Index training/test tidak bertumpang tindih.
# - Dataset asli tidak ditimpa.

assert X_train.index.equals(y_train.index)
assert X_test.index.equals(y_test.index)
assert X_train.columns.equals(X_test.columns)
assert TARGET not in X_train.columns
assert len(X_train.index.intersection(X_test.index)) == 0
assert len(X_train) + len(X_test) == len(df)
assert X_train.notna().all().all()
assert X_test.notna().all().all()

X_train_np = X_train.to_numpy(dtype=float, copy=True)
X_test_np = X_test.to_numpy(dtype=float, copy=True)
y_train_np = y_train.to_numpy(dtype=int, copy=True)
y_test_np = y_test.to_numpy(dtype=int, copy=True)

assert np.isfinite(X_train_np).all() and np.isfinite(X_test_np).all()
assert np.isin(y_train_np, [0, 1]).all() and np.isin(y_test_np, [0, 1]).all()

print('11. DATA SIAP UNTUK MACHINE LEARNING')
print('X_train:', X_train_np.shape)
print('y_train:', y_train_np.shape)
print('X_test:', X_test_np.shape)
print('y_test:', y_test_np.shape)
print('Jumlah fitur:', len(fitur_terpilih))
print('Validasi data: OK')
print('Model Decision Tree belum dilatih pada pertemuan ini.')

# Ekspor file latihan baru jika diperlukan. Jangan menimpa CSV asal.
# File ini untuk belajar sebelum perlombaan, bukan dibawa saat lomba.
if EKSPOR_HASIL:
    X_train.assign(Target=y_train).to_csv('water_train_preprocessed.csv', index=False)
    X_test.assign(Target=y_test).to_csv('water_test_preprocessed.csv', index=False)
    print('Training dan testing disimpan ke CSV baru.')
else:
    print('Ekspor dilewati (EKSPOR_HASIL = False).')

print('________________________________________________\n')

# -----------------------------------------------------------------------------------------------------
# LATIHAN MANDIRI - PERTEMUAN 6
# Saran waktu: 60 menit tanpa internet. Gunakan data asli untuk latihan 1-9;
# aktifkan SIMULASI_DATA_KOTOR untuk latihan 10.
#
# 1. Tampilkan shape data asli, tipe kolom, missing dan jumlah duplikasi.
# 2. Hitung distribusi target dan akurasi baseline jika selalu memilih kelas
#    mayoritas. Jelaskan mengapa accuracy saja kurang memadai.
# 3. Tampilkan statistik training: mean, median, min, max, std, dan range.
#    Tentukan fitur yang rentang numeriknya terbesar (bukan pengaruh terbesar).
# 4. Tampilkan korelasi setiap fitur dengan target dan matriks korelasi fitur.
#    Jelaskan mengapa korelasi tidak boleh menjadi satu-satunya dasar seleksi.
# 5. Buat stratified split 70:30 dengan seed 10, cek ukuran dan proporsi kelas.
#    Pastikan index training dan test tidak bertumpang tindih.
# 6. Gunakan split nomor 5; buat contoh missing value pada satu baris training
#    dan test, isi dengan median TRAINING saja, pastikan tidak ada missing.
# 7. Hitung Q1, Q3, IQR, batas dan jumlah kandidat outlier DO dari training
#    nomor 5. Gunakan batas yang sama untuk testing; jangan menghapus baris.
# 8. Buat contoh fitur kategorikal pada training/test dan lakukan one-hot
#    encoding sehingga kolom kedua subset sama. Sertakan kategori baru di test.
# 9. Terapkan Min-Max dan standardisasi pada hasil nomor 6 secara terpisah.
#    Jelaskan mengapa Decision Tree umumnya tidak perlu scaling.
# 10. Aktifkan mode simulasi data kotor, jalankan materi, lalu periksa apakah
#     missing value, label tidak valid, infinity, dan duplikasi sudah ditangani.
#     Jelaskan alasan target invalid dibuang dan nilai fitur kosong diimputasi.
#
# BONUS: coba oversampling training dan jelaskan potensi overfitting.
# Jangan memilih metode preprocessing berdasarkan performa testing akhir.
# Ubah TAMPILKAN_JAWABAN=True untuk menjalankan kunci jawaban.

if TAMPILKAN_JAWABAN:
    print('\n========== JAWABAN LATIHAN PERTEMUAN 6 ==========')

    # 1. Audit data dari CSV asli.
    print('1. Shape:', df_asli.shape)
    print(df_asli.dtypes)
    print('Missing:', df_asli.isna().sum().to_dict())
    print('Duplikasi:', df_asli.duplicated().sum())
    print('\n')

    # 2. Baseline mayoritas dari data yang sudah dibersihkan.
    print('2. Distribusi:\n', distribusi_target(df))
    kelas_mayoritas = df[TARGET].value_counts().idxmax()
    baseline = (df[TARGET] == kelas_mayoritas).mean() * 100
    print(f'Baseline selalu memprediksi kelas {kelas_mayoritas}: {baseline:.2f}%')
    print('Kelas minoritas dapat gagal terdeteksi meskipun accuracy cukup tinggi.')
    print('\n')

    # 3. Statistik dan range training; satuan setiap fitur berbeda.
    jawaban_stat = train[FITUR].agg(['mean', 'median', 'min', 'max', 'std'])
    jawaban_stat.loc['range'] = train[FITUR].max() - train[FITUR].min()
    print('3. Statistik training:\n', jawaban_stat.round(3))
    print('Range numerik terbesar:', jawaban_stat.loc['range'].idxmax())
    print('\n')

    # 4. Korelasi sebagai insight, bukan aturan seleksi.
    korelasi = train[FITUR + [TARGET]].corr()
    print('4. Korelasi fitur-target:\n', korelasi[TARGET].drop(TARGET).round(3))
    print('Korelasi antarfitur:\n', korelasi.loc[FITUR, FITUR].round(3))
    print('Korelasi kecil tidak meniadakan hubungan nonlinear atau interaksi fitur.')
    print('\n')

    # 5. Stratified split 70:30.
    tr, te = stratified_split(df, TARGET, test_ratio=0.3, seed=10)
    print('5. Shape training/test:', tr.shape, te.shape)
    print('Training:\n', distribusi_target(tr))
    print('Testing:\n', distribusi_target(te))
    print('Index tumpang tindih:', len(tr.index.intersection(te.index)))
    print('\n')

    # 6. Buat missing value secara sengaja pada salinan, bukan data asli.
    tr_x = tr[FITUR].copy()
    te_x = te[FITUR].copy()
    tr_x.loc[tr_x.index[0], 'pH'] = np.nan
    te_x.loc[te_x.index[0], 'DO'] = np.nan
    median = tr_x.median()
    tr_x = tr_x.fillna(median)
    te_x = te_x.fillna(median)
    print('6. Median training:\n', median.round(3))
    print('Missing training/test:', tr_x.isna().sum().sum(), te_x.isna().sum().sum())
    print('\n')

    # 7. IQR DO berdasarkan training nomor 6 yang sudah diimputasi.
    do = tr_x['DO']
    q1 = do.quantile(0.25)
    q3 = do.quantile(0.75)
    iqr = q3 - q1
    lo = q1 - 1.5 * iqr
    hi = q3 + 1.5 * iqr
    print('7. Q1, Q3, IQR:', q1, q3, iqr)
    print('Batas:', lo, hi)
    print('Kandidat outlier training:', ((do < lo) | (do > hi)).sum())
    print('Kandidat outlier test:', ((te_x['DO'] < lo) | (te_x['DO'] > hi)).sum())
    print('\n')

    # 8. One-hot encoding dengan kategori baru yang tidak dikenal training.
    data_tr = pd.DataFrame({'Jenis': ['A', 'B', 'A', 'C']})
    data_te = pd.DataFrame({'Jenis': ['B', 'D']})
    onehot_tr = pd.get_dummies(data_tr, dtype=int)
    onehot_te = pd.get_dummies(data_te, dtype=int)
    onehot_te = onehot_te.reindex(columns=onehot_tr.columns, fill_value=0)
    print('8. One-hot training:\n', onehot_tr)
    print('One-hot testing:\n', onehot_te)
    print('Kolom sama?', onehot_tr.columns.equals(onehot_te.columns))
    print('\n')

    # 9. Dua alternatif scaling, bukan dilakukan berturut-turut pada data sama.
    tr_min, te_min = scaling(tr_x, te_x, 'minmax')
    tr_std, te_std = scaling(tr_x, te_x, 'standard')
    print('9. Min-Max training min:', tr_min.min().round(4).to_dict())
    print('Min-Max training max:', tr_min.max().round(4).to_dict())
    print('Z-Score training mean:', tr_std.mean().round(4).to_dict())
    print('Z-Score training std:', tr_std.std(ddof=0).round(4).to_dict())
    print('Testing Min-Max contoh:\n', te_min.head(2).round(4))
    print('Testing Z-Score contoh:\n', te_std.head(2).round(4))
    print('Tree menggunakan kondisi pemisahan, bukan jarak antarfitur.')
    print('\n')

    # 10. Mode simulasi menunjukkan masalah buatan pada data.
    print('10. Mode simulasi data kotor:', SIMULASI_DATA_KOTOR)
    print('Label invalid:', (~df[TARGET].isin([0, 1])).sum())
    print('Duplikasi sebelum split setelah cleaning:', df.duplicated().sum())
    print('Missing akhir training/test:', X_train.isna().sum().sum(), X_test.isna().sum().sum())
    print('Semua nilai fitur akhir finite?',
          np.isfinite(X_train_np).all() and np.isfinite(X_test_np).all())
    print('Target tidak diimputasi karena merupakan jawaban yang harus diketahui.')
    print('Jika mode simulasi belum aktif, ubah flag dan ulangi pengujian.')
    print('\n')

    print('BONUS. Distribusi training setelah oversampling demo:')
    print(y_demo_balance.value_counts().sort_index())
    print('Duplikasi sampel minoritas dapat meningkatkan risiko overfitting;')
    print('bandingkan dengan data validasi dan jangan ubah testing akhir.')

# Pertemuan berikutnya: Matplotlib dan Seaborn untuk visualisasi EDA.
