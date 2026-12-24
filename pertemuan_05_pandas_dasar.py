# Pertemuan 5 - Pandas Dasar
# Tujuan: mengenal Series dan DataFrame, membaca CSV, memilih dan memfilter
# data, melakukan agregasi serta mempersiapkan feature dan target.
# Materi ini menjadi fondasi EDA dan data preprocessing pada LKS Jatim.
# Library yang digunakan hanya Pandas. Operasi to_numpy() menghasilkan array NumPy.
# Prasyarat: Pandas dan NumPy sudah terpasang, file CSV tersedia secara lokal.
#
# Cara install Pandas (jalankan di terminal, bukan di dalam file Python):
#   python -m pip install pandas
# Pandas otomatis ikut memasang NumPy. Cek apakah berhasil terpasang:
#   python -c "import pandas; print(pandas.__version__)"
# Gunakan Python yang sama dengan interpreter di VS Code (pojok kanan bawah). Jika memakai
# virtual environment, aktifkan dulu: .venv\Scripts\activate (Windows), lalu jalankan perintah pip.
# Jika muncul "ModuleNotFoundError: No module named 'pandas'", berarti Pandas belum terpasang
# pada Python yang sedang dipakai.
#
# Cara menjalankan:
# 1. Simpan file Python dan dataset_water_quality.csv di folder yang sama.
# 2. Buka folder tersebut di VS Code, lalu buka terminal pada folder tersebut.
# 3. Jalankan: python pertemuan_5_pandas_dasar.py
# 4. Semua contoh berjalan offline, tanpa Scikit-learn atau akses internet.

import pandas as pd

CSV_PATH = 'dataset_water_quality.csv'
TAMPILKAN_JAWABAN = False   # ubah True untuk menjalankan kunci jawaban
EKSPOR_HASIL = False        # ubah True jika ingin mencoba menyimpan CSV baru

# 1. Series dan DataFrame
# Series adalah struktur data 1 dimensi: satu kolom beserta index-nya.
# DataFrame adalah tabel 2 dimensi: baris dan kolom, seperti tabel MySQL.
# Pandas menyediakan label baris (index) dan label kolom.
# Setiap kolom DataFrame dapat mempunyai tipe data yang berbeda.

ph = pd.Series([7.0, 9.3, 8.43], name='pH')
print('1. Series:')
print(ph)
print('Tipe objek:', type(ph))

data_kecil = pd.DataFrame({
    'pH': [7.0, 9.3, 8.43],
    'Suhu': [23.4, 33.3, 29.5],
    'Target': [0, 0, 0]
})
print('Contoh DataFrame dari dictionary:')
print(data_kecil)
print('________________________________________________')
print('\n')

# 2. Membaca Dataset CSV
# read_csv() membaca file CSV menjadi DataFrame.
# sep=',' berarti pemisah antar kolom adalah koma (default).
# header=0 berarti baris pertama berisi nama kolom (default).
# File dataset asli tidak diubah oleh proses pembacaan ini.

try:
    df = pd.read_csv(CSV_PATH)
except FileNotFoundError:
    raise SystemExit(
        'File CSV tidak ditemukan. Letakkan dataset_water_quality.csv di '
        'folder latihan, lalu jalankan Python dari terminal folder tersebut.'
    )

# Dataset yang digunakan:
# pH, Suhu, DO (Dissolved Oxygen), Kekeruhan = feature.
# Target = label kelas 0/1. Arti kedua label perlu dikonfirmasi dari soal.
kolom_fitur = ['pH', 'Suhu', 'DO', 'Kekeruhan']

print('2. Membaca dataset CSV')
print('Lima data pertama:')
print(df.head())  # default 5 baris
print('Tiga data terakhir:')
print(df.tail(3))
print('________________________________________________')
print('\n')

# 3. Mengenali Struktur Dataset
# shape = (jumlah baris, jumlah kolom)
# size  = total elemen (jumlah baris * jumlah kolom)
# columns = daftar nama kolom
# index   = label setiap baris
# dtypes  = tipe data masing-masing kolom
# info()  = ringkasan tipe data dan jumlah nilai non-null

print('3. Struktur dataset')
print('Shape:', df.shape)  # (750, 5) pada CSV latihan asli
print('Jumlah baris:', len(df))  # 750
print('Jumlah kolom:', len(df.columns))  # 5
print('Jumlah elemen:', df.size)  # 3750
print('Nama kolom:', df.columns.tolist())
print('Lima label index pertama:', df.index[:5].tolist())
print('Tipe data setiap kolom:')
print(df.dtypes)
print('Informasi dataset:')
df.info()  # jangan print(df.info()), karena info() sudah menampilkan output

# Pemeriksaan awal kualitas data, belum melakukan pembersihan.
print('Missing values per kolom:')
print(df.isna().sum())  # jumlah True (nilai kosong/NaN) pada setiap kolom
print('Total baris duplikat:', df.duplicated().sum())
# Data asli memiliki 0 missing values dan 0 duplikasi baris terdeteksi.
# Penanganan missing value, duplikat dan outlier dibahas pada pertemuan 6.
print('________________________________________________')
print('\n')

# 4. Memilih Kolom dan Baris
# df['pH'] menghasilkan Series (1 dimensi).
# df[['pH']] menghasilkan DataFrame (2 dimensi).
# df[['pH', 'DO']] menghasilkan DataFrame berisi dua kolom.
# Analogi SQL:
# SELECT pH, DO FROM dataset;

print('4. Memilih kolom dan baris')
ph = df['pH']
print('Series pH:')
print(ph.head())
print('Tipe dan shape Series:', type(ph), ph.shape)

ph_df = df[['pH']]
print('DataFrame satu kolom:')
print(ph_df.head())
print('Tipe dan shape DataFrame:', type(ph_df), ph_df.shape)

print('Kolom pH dan DO:')
print(df[['pH', 'DO']].head())

# iloc = memilih data berdasarkan POSISI integer (mulai dari 0).
# loc  = memilih data berdasarkan LABEL index dan LABEL kolom.
print('iloc[0, 2] (DO baris pertama):', df.iloc[0, 2])
print("loc[0, 'DO']:", df.loc[0, 'DO'])
print('iloc[:3, :2] (3 baris awal, 2 kolom awal):')
print(df.iloc[:3, :2])
print("loc[0:2, ['pH', 'DO']] (label 0, 1, 2):")
print(df.loc[0:2, ['pH', 'DO']])

# Perhatian: iloc[0:2] mengambil posisi 0 dan 1 (akhir tidak disertakan).
# loc[0:2] mengambil label 0 sampai 2 (akhir disertakan jika label ada).
# Pada dataset asli, index 0, 1, 2 sama dengan posisi baris.
# Setelah filter/sort, label index tidak selalu sama dengan posisi baris.
print('________________________________________________')
print('\n')

# 5. Filtering dengan Boolean Mask
# Analogi SQL:
# SELECT * FROM dataset WHERE DO > 6;
# Kondisi di bawah hanyalah contoh latihan, bukan standar kelayakan air.

mask = df['DO'] > 6
hasil = df[mask]
print('5. Filtering')
print('Lima hasil DO > 6:')
print(hasil.head())
print('Jumlah data DO > 6:', len(hasil))

# Menggabungkan kondisi: & untuk AND, | untuk OR, ~ untuk NOT.
# Setiap kondisi harus dibungkus tanda kurung.
# Jangan menggunakan and/or Python pada Series boolean.

kondisi = (df['pH'] > 8) & (df['DO'] > 6)
print('pH > 8 DAN DO > 6:')
print(df.loc[kondisi, ['pH', 'DO', 'Target']].head())
print('Jumlah:', kondisi.sum())

kondisi_or = (df['Suhu'] > 30) | (df['Kekeruhan'] > 60)
print('Jumlah data Suhu > 30 ATAU Kekeruhan > 60:', kondisi_or.sum())

# between() secara default menyertakan kedua batas.
print('pH antara 7 dan 8 (inklusif):')
print(df[df['pH'].between(7, 8)].head())

# isin() memeriksa apakah nilai terdapat pada daftar yang diberikan.
print('Jumlah label yang termasuk 0 atau 1:', df['Target'].isin([0, 1]).sum())
print('Jumlah label di luar daftar tersebut:', (~df['Target'].isin([0, 1])).sum())
print('________________________________________________')
print('\n')

# 6. Sorting dan Reset Index
# sort_values() mengurutkan data berdasarkan satu atau beberapa kolom.
# ascending=True = kecil ke besar; False = besar ke kecil.
# DataFrame asli tidak berubah jika hasilnya disimpan pada variabel lain.

urut_suhu = df.sort_values('Suhu', ascending=False)
print('6. Sorting')
print('Lima suhu tertinggi:')
print(urut_suhu.head())

# Contoh sorting multi kolom:
# Urutkan Target naik dan DO turun di dalam tiap kelompok Target.
urut = df.sort_values(['Target', 'DO'], ascending=[True, False])
print('Target naik, DO turun:')
print(urut.head())

# Index asli dipertahankan setelah sorting. reset_index(drop=True)
# menghasilkan label index baru 0 sampai n-1 tanpa menambahkan kolom index lama.
urut_baru = urut_suhu.reset_index(drop=True)
print('Setelah reset index:')
print(urut_baru.head())

# Cara membedakan label dan posisi:
print('Baris di posisi pertama setelah sorting:')
print(urut_suhu.iloc[0])
print('Label index baris pertama setelah sorting:', urut_suhu.index[0])
print('________________________________________________')
print('\n')

# 7. Statistik Dasar
# Pada pertemuan 4 kita menghitung dengan NumPy.
# Pandas mempunyai method statistik langsung pada Series dan DataFrame.
# mean()   = rata-rata
# median() = nilai tengah
# min() dan max() = nilai terkecil dan terbesar
# std()    = standard deviation (Pandas default ddof=1, NumPy default ddof=0)
# count()  = jumlah nilai tidak kosong, bukan selalu jumlah seluruh baris.
# Statistik ini dilakukan untuk eksplorasi, bukan parameter preprocessing model.

print('7. Statistik dasar')
print('Rata-rata pH:', df['pH'].mean())
print('Median pH:', df['pH'].median())
print('Minimum DO:', df['DO'].min())
print('Maksimum DO:', df['DO'].max())
print('Jumlah nilai DO non-null:', df['DO'].count())
print('Standar deviasi DO (ddof=1):', df['DO'].std())
print('Standar deviasi DO (ddof=0):', df['DO'].std(ddof=0))

# Hitung statistik masing-masing feature tanpa menyertakan label target.
print('Rata-rata semua fitur:')
print(df[kolom_fitur].mean())

# describe() menampilkan count, mean, std, min, 25%, 50%, 75%, max.
# 25% = Q1, 50% = median (Q2), 75% = Q3.
print('Statistik deskriptif seluruh fitur:')
print(df[kolom_fitur].describe().round(3))
print('________________________________________________')
print('\n')

# 8. Value Counts dan GroupBy
# value_counts() menghitung frekuensi setiap nilai unik suatu Series.
# normalize=True menghasilkan proporsi, kali 100 menghasilkan persen.
# dropna=False menyertakan nilai kosong jika ada.

print('8. Distribusi kelas')
jumlah_kelas = df['Target'].value_counts(dropna=False).sort_index()
persen_kelas = df['Target'].value_counts(normalize=True, dropna=False).sort_index() * 100
print('Jumlah per kelas:')
print(jumlah_kelas)  # 0: 581, 1: 169 pada dataset asli
print('Persentase per kelas:')
print(persen_kelas.round(2))  # 0: 77.47%, 1: 22.53%

# groupby() mengelompokkan baris, kemudian fungsi agregasi digunakan per kelompok.
# Analogi SQL:
# SELECT Target, AVG(DO) FROM dataset GROUP BY Target;

rata_do = df.groupby('Target')['DO'].mean()
print('Rata-rata DO per target:')
print(rata_do)

print('Jumlah baris per target (groupby + size):')
print(df.groupby('Target', dropna=False).size())

print('Mean semua fitur per kelas:')
print(df.groupby('Target')[kolom_fitur].mean().round(3))

# agg() dapat menghitung beberapa statistik sekaligus.
print('Statistik DO per kelas:')
print(df.groupby('Target')['DO'].agg(['count', 'mean', 'min', 'max']).round(3))
# Perbedaan antara kelompok tidak membuktikan sebab-akibat atau pengaruh fitur.
print('________________________________________________')
print('\n')

# 9. Menambah, Mengubah dan Menghapus Kolom
# Gunakan copy() agar latihan tidak mengubah DataFrame asli.
# Contoh membuat kolom satuan Fahrenheit dari suhu Celsius;
# ini contoh transformasi kolom dengan perhitungan vektor.
# Rumus: F = C * 9/5 + 32.
# Kolom ini tidak otomatis dipakai sebagai fitur baru model karena informasinya
# sama dengan suhu Celsius dan dapat menggandakan bobot fitur pada KNN.

df_latihan = df.copy()
df_latihan['Suhu_F'] = df_latihan['Suhu'] * 9 / 5 + 32
print('9. Manipulasi kolom')
print('Kolom tambahan Suhu_F:')
print(df_latihan[['Suhu', 'Suhu_F']].head())

# Mengubah nilai hanya pada salinan latihan, bukan data asli.
# loc memungkinkan update berdasarkan label index dan nama kolom.
df_latihan.loc[0, 'Suhu'] = 24.0
# Hitung kembali kolom hasil turunan agar data tetap konsisten.
df_latihan.loc[0, 'Suhu_F'] = df_latihan.loc[0, 'Suhu'] * 9 / 5 + 32
print('Suhu index 0 pada salinan:', df_latihan.loc[0, 'Suhu'])
print('Suhu index 0 pada data asli:', df.loc[0, 'Suhu'])  # tetap 23.4

# rename() mengubah nama kolom; drop(columns=...) membuang kolom.
df_latihan = df_latihan.rename(columns={'DO': 'Oksigen'})
print('Setelah rename:', df_latihan.columns.tolist())
df_latihan = df_latihan.drop(columns=['Suhu_F'])
print('Setelah drop:', df_latihan.columns.tolist())

# astype() mengganti tipe data. Pastikan kolom target tidak berisi nilai kosong
# atau label yang tidak valid sebelum mengubahnya menjadi integer.
print('Contoh tipe label:', df['Target'].astype(int).dtype)
print('Kolom asli tidak berubah:', df.columns.tolist())
print('________________________________________________')
print('\n')

# 10. Pemisahan Feature dan Target serta Konversi ke NumPy
# Feature/ X = data yang dipakai model untuk mengambil keputusan.
# Target / y = label yang ingin diprediksi.
# Gunakan nama kolom agar urutan target tidak bergantung pada posisi kolom.

X = df.drop(columns=['Target'])   # seluruh fitur tanpa target
y = df['Target']                 # label sebagai Series

print('10. Feature dan Target')
print('Feature DataFrame:')
print(X.head())
print('Target Series:')
print(y.head())
print('Shape X:', X.shape)  # (750, 4)
print('Shape y:', y.shape)  # (750,)

# NumPy diperlukan untuk perhitungan vektor dan algoritma from scratch.
# CSV asli sudah memiliki kolom fitur numerik dan label integer.
# Pada dataset baru, cek dan bersihkan data dahulu sebelum konversi dtype.
X_numpy = X.to_numpy(dtype=float, copy=True)
y_numpy = y.to_numpy(dtype=int, copy=True)

print('Tiga baris feature NumPy:')
print(X_numpy[:3])
print('Tiga label NumPy:', y_numpy[:3])
print('Tipe data X:', type(X_numpy), '| shape:', X_numpy.shape)
print('Tipe data y:', type(y_numpy), '| shape:', y_numpy.shape)

# Feature dan label harus mempunyai jumlah baris yang sama dan urutan cocok.
# Selanjutnya: preprocessing, split training/testing, training model dan evaluasi.
print('________________________________________________')
print('\n')

# 11. Menyimpan Hasil ke CSV
# to_csv() menyimpan DataFrame ke file CSV.
# index=False mencegah index Pandas ikut menjadi kolom tambahan.
# Jangan menimpa dataset asli. Ekspor hanya jika EKSPOR_HASIL = True.
# Nama file hasil tetap; menjalankan ekspor ulang akan menimpa file hasil itu.

hasil_filter = df[df['Target'] == 1]

if EKSPOR_HASIL:
    hasil_filter.to_csv('hasil_target_1.csv', index=False)
    print('11. Hasil filter disimpan ke hasil_target_1.csv')
else:
    print('11. Ekspor CSV dilewati (EKSPOR_HASIL = False).')

# -----------------------------------------------------------------------------------------------------
# LATIHAN MANDIRI PERTEMUAN 5
# Target waktu: 35 menit. Gunakan dataset CSV penuh dan kerjakan tanpa internet.
# Eksekusi jawaban hanya setelah mencoba menyelesaikan soal secara mandiri.
#
# 1. Tampilkan 10 data pertama, jumlah baris/kolom, dan seluruh tipe data.
# 2. Tampilkan 10 data pertama hanya kolom pH, DO dan Target menggunakan loc/iloc.
# 3. Hitung jumlah missing values setiap kolom dan duplikasi seluruh baris.
# 4. Filter data dengan Target 1, Suhu >= 28 dan DO > 6; tampilkan jumlahnya.
# 5. Urutkan data berdasarkan Kekeruhan dari terbesar ke terkecil, ambil 5 baris.
#    Reset index hasil tanpa menambah kolom index lama.
# 6. Hitung mean, median, minimum, maksimum dan range pada setiap fitur.
# 7. Hitung jumlah dan persentase setiap target. Jelaskan apakah kelas seimbang.
# 8. Kelompokkan berdasarkan Target; tampilkan mean, min dan max DO per kelas.
# 9. Buat salinan dataset; tambahkan Suhu_K = Suhu + 273.15.
#    Kemudian hapus kolom Suhu_K pada salinan dan pastikan data asli tidak berubah.
# 10. Buat X dan y, konversi menjadi NumPy array dan periksa shape keduanya.
#
# BONUS (opsional): simpan 10 data Target 1 pertama ke file CSV baru
# menggunakan index=False, tanpa mengubah atau menimpa dataset asli.
# Ubah TAMPILKAN_JAWABAN = True di awal file untuk melihat hasil.

if TAMPILKAN_JAWABAN:
    print('\n========== JAWABAN LATIHAN PERTEMUAN 5 ==========')

    # 1. Pemeriksaan struktur data.
    print('1. 10 data pertama:')
    print(df.head(10))
    print('   Shape:', df.shape)
    print(df.dtypes)
    print('\n')

    # 2. Pilih kolom berdasarkan nama dan 10 baris awal berdasarkan posisi.
    print('2. 10 baris pertama, pH, DO, Target:')
    print(df[['pH', 'DO', 'Target']].iloc[:10])
    print('   Alternatif loc (index CSV asli berurutan dari 0):')
    print(df.loc[0:9, ['pH', 'DO', 'Target']])
    print('\n')

    # 3. Pemeriksaan kualitas data.
    print('3. Missing values:')
    print(df.isna().sum())
    print('   Jumlah duplikasi:', df.duplicated().sum())
    print('\n')

    # 4. Boolean mask dengan tiga kondisi.
    kondisi = (df['Target'] == 1) & (df['Suhu'] >= 28) & (df['DO'] > 6)
    terfilter = df[kondisi]
    print('4. Target 1, Suhu >= 28, DO > 6:')
    print(terfilter.head())
    print('   Jumlah baris:', len(terfilter))
    print('\n')

    # 5. Sorting, head dan reset index dapat dirangkai.
    lima_teratas = (df.sort_values('Kekeruhan', ascending=False)
                    .head(5).reset_index(drop=True))
    print('5. Lima kekeruhan tertinggi:')
    print(lima_teratas)
    print('\n')

    # 6. agg() untuk menghitung beberapa statistik setiap kolom.
    fitur = df[kolom_fitur]
    statistik = fitur.agg(['mean', 'median', 'min', 'max'])
    statistik.loc['range'] = fitur.max() - fitur.min()
    print('6. Statistik setiap fitur:')
    print(statistik.round(3))
    print('\n')

    # 7. Jumlah dan persentase per kelas.
    jumlah = df['Target'].value_counts(dropna=False).sort_index()
    persen = jumlah / len(df) * 100
    distribusi = pd.DataFrame({'Jumlah': jumlah, 'Persentase (%)': persen.round(2)})
    print('7. Distribusi kelas:')
    print(distribusi)
    print('   Dataset asli tidak seimbang: kelas 0 sekitar 77.47%, kelas 1 22.53%.')
    # Accuracy saja dapat menyesatkan, evaluasi dengan confusion matrix/F1 kemudian.
    print('\n')

    # 8. GroupBy dan fungsi agregasi.
    print('8. Statistik DO per Target:')
    print(df.groupby('Target')['DO'].agg(['mean', 'min', 'max']).round(3))
    print('\n')

    # 9. Manipulasi kolom pada salinan, tanpa mengubah df.
    salinan = df.copy()
    salinan['Suhu_K'] = salinan['Suhu'] + 273.15
    print('9. Suhu dalam Kelvin pada salinan:')
    print(salinan[['Suhu', 'Suhu_K']].head())
    salinan = salinan.drop(columns=['Suhu_K'])
    print('   Kolom pada salinan:', salinan.columns.tolist())
    print('   Data asli memiliki Suhu_K?', 'Suhu_K' in df.columns)  # False
    print('\n')

    # 10. Feature dan target sebagai NumPy array.
    X_latih = df[kolom_fitur].to_numpy(dtype=float, copy=True)
    y_latih = df['Target'].to_numpy(dtype=int, copy=True)
    print('10. Shape X:', X_latih.shape)
    print('    Shape y:', y_latih.shape)
    print('    Jumlah baris X dan y sama?', len(X_latih) == len(y_latih))
    print('\n')

    # BONUS: ekspor hanya jika flag EKSPOR_HASIL juga diaktifkan.
    if EKSPOR_HASIL:
        df[df['Target'] == 1].head(10).to_csv('latihan_target_1.csv', index=False)
        print('Bonus: hasil disimpan ke latihan_target_1.csv')

# Setelah pertemuan 5, siswa diharapkan dapat membaca CSV, memilih baris/kolom,
# melakukan filter, sorting, agregasi, dan memisahkan X serta y tanpa internet.
# Pertemuan berikutnya: Pandas untuk EDA dan Data Preprocessing.
