# Pertemuan 3 - NumPy Dasar
#
# Apa itu NumPy?
# NumPy (Numerical Python) adalah library Python untuk komputasi numerik, dengan struktur data
# utama berupa array (ndarray) yang berisi angka dalam satu atau banyak dimensi.
#
# Kegunaan NumPy:
# - Operasi matematika pada seluruh data sekaligus, lebih singkat dan jauh lebih cepat daripada for.
# - Dasar library data science lain (Pandas, Scikit-learn) dan perhitungan KNN / Decision Tree.
# - Menyediakan fungsi statistik (mean, min, max), pengurutan dan filtering data.
#
# Pada pertemuan ini, kita mempelajari array, dimensi, shape, indexing, slicing,
# axis dan operasi vektor sebagai dasar EDA, preprocessing, KNN dan Decision Tree.
# Library yang digunakan hanya NumPy, sesuai daftar library pada kisi-kisi LKS Jatim.
# Prasyarat: NumPy sudah terpasang. Jalankan file ini menggunakan Python di VS Code.
#
# Cara install NumPy (jalankan di terminal, bukan di dalam file Python):
#   python -m pip install numpy
# Cek apakah berhasil terpasang:
#   python -c "import numpy; print(numpy.__version__)"
# Jika muncul error "ModuleNotFoundError: No module named 'numpy'", berarti NumPy belum terpasang
# pada Python yang sedang dipakai. Pastikan interpreter di VS Code (pojok kanan bawah) sama dengan
# Python yang dipakai saat menjalankan perintah pip di atas.

# %%
import numpy as np  # import library NumPy dengan alias np

# Dataset latihan: lima sampel yang sama seperti pertemuan 1 dan 2.
# Urutan kolom: [pH, Suhu, DO, Kekeruhan, Target]
data = [
    [7.00, 23.4, 6.15, 16.6, 0],
    [9.30, 33.3, 5.83, 73.7, 0],
    [8.43, 29.5, 2.21, 56.8, 0],
    [8.96, 28.4, 6.27, 40.1, 1],
    [8.33, 31.5, 8.12, 40.4, 1]
]

print('Dataset (list Python):', data)
print('________________________________________________')
print('\n')

# 1. Array NumPy
# ndarray adalah struktur data utama NumPy. Array numerik cocok untuk operasi
# matematika pada seluruh elemen sekaligus tanpa menulis for secara manual.

dataset = np.array(data, dtype=float)  # mengubah nested list menjadi array 2 dimensi
print('Dataset (NumPy array):')
print(dataset)
print('Tipe objek:', type(dataset))  # <class 'numpy.ndarray'>

angka_list = [1, 2, 3]
angka_array = np.array(angka_list)

print('List * 2:', angka_list * 2)    # [1, 2, 3, 1, 2, 3] -> pengulangan list
print('Array * 2:', angka_array * 2)  # [2, 4, 6] -> perkalian setiap elemen
print('________________________________________________')
print('\n')

# 2. Dimensi, Shape, Size dan Dtype
# ndim  : jumlah dimensi array (bukan jumlah baris)
# shape : ukuran pada setiap dimensi
# size  : jumlah seluruh elemen
# dtype : tipe data elemen array

vektor = np.array([7.0, 23.4, 6.15, 16.6])  # satu dimensi (4 elemen)

print('Vektor:', vektor)
print('Dimensi vektor:', vektor.ndim)  # 1
print('Shape vektor:', vektor.shape)   # (4,) -> satu dimensi

print('Dimensi dataset:', dataset.ndim)  # 2
print('Shape dataset:', dataset.shape)   # (5, 5) -> 5 baris, 5 kolom
print('Size dataset:', dataset.size)     # 25 elemen
print('Dtype dataset:', dataset.dtype)   # float64 (karena dtype=float)

jumlah_baris, jumlah_kolom = dataset.shape  # tuple unpacking
print('Jumlah baris:', jumlah_baris)
print('Jumlah kolom:', jumlah_kolom)
print('________________________________________________')
print('\n')

# 3. Indexing dan Slicing
# Format akses array 2 dimensi: array[baris, kolom].
# Index dimulai dari 0. Tanda : berarti mengambil seluruh elemen pada dimensi tersebut.
# Sebuah slice [awal:akhir] menyertakan index awal, tetapi tidak menyertakan index akhir.

print('Baris pertama:', dataset[0])           # seluruh kolom baris index 0
print('Nilai DO baris 0:', dataset[0, 2])      # 6.15
print('Seluruh nilai suhu:', dataset[:, 1])    # seluruh baris, kolom index 1
print('Tiga baris pertama:\n', dataset[:3])    # baris index 0, 1, 2
print('Kolom pH dan DO:\n', dataset[:, [0, 2]])  # pilih kolom tertentu

# Pemisahan feature (X) dan label (y).
# Target tidak boleh masuk ke dalam feature karena target adalah jawaban model.
X = dataset[:, :-1]                # semua baris, seluruh kolom kecuali kolom terakhir
y = dataset[:, -1].astype(int)     # kolom terakhir, ubah label 0.0/1.0 menjadi 0/1

print('Feature (X):\n', X)  # shape (5, 4)
print('Target (y):', y)     # [0 0 0 1 1], shape (5,)
print('Shape X:', X.shape)
print('Shape y:', y.shape)

# Slicing biasa dapat menghasilkan view yang berbagi memori dengan array asli.
# Gunakan copy() apabila hasil slice akan diubah tanpa mengubah dataset awal.
X_sal = X.copy()
X_sal[0, 0] = 99
print('pH salinan:', X_sal[0, 0])  # 99.0
print('pH asli:', X[0, 0])        # tetap 7.0
print('________________________________________________')
print('\n')

# 4. Membuat Array dan Mengubah Shape
# arange(start, stop, step) membuat deret (stop tidak disertakan).
# reshape() mengubah dimensi array tanpa mengubah jumlah elemennya.

deret = np.arange(1, 7)  # [1 2 3 4 5 6]
matriks = deret.reshape(2, 3)  # 6 elemen menjadi 2 baris dan 3 kolom
print('Deret:', deret)
print('Hasil reshape (2, 3):\n', matriks)

# zeros() berguna untuk menyiapkan wadah perhitungan, misalnya confusion matrix.
print('Matriks nol 2 x 2:\n', np.zeros((2, 2), dtype=int))
print('Array satu:', np.ones(4, dtype=int))  # [1 1 1 1]

# Satu sampel dapat dijadikan array 2 dimensi untuk input model.
sampel = X[0]  # shape (4,)
sampel_model = sampel.reshape(1, -1)  # 1 baris; -1 = NumPy menentukan jumlah kolom
print('Shape sampel asli:', sampel.shape)
print('Shape sampel model:', sampel_model.shape)  # (1, 4)
print('________________________________________________')
print('\n')

# 5. Axis
# axis=0: operasi sepanjang arah baris, sehingga hasilnya per kolom.
# axis=1: operasi sepanjang arah kolom, sehingga hasilnya per baris.
# axis=None (default): operasi pada seluruh elemen array dan menghasilkan satu nilai.
# Contoh sederhana digunakan agar siswa tidak terkecoh oleh istilah baris dan kolom.

contoh = np.array([
    [1, 2, 3],
    [4, 5, 6]
])

print('Matriks contoh:\n', contoh)
print('sum tanpa axis:', np.sum(contoh))          # 21
print('sum axis=0 (per kolom):', np.sum(contoh, axis=0))  # [5 7 9]
print('sum axis=1 (per baris):', np.sum(contoh, axis=1))  # [6 15]

# Contoh EDA: rata-rata tiap fitur. Target tidak diikutkan.
print('Rata-rata setiap fitur:', np.round(np.mean(X, axis=0), 3))
# Urutan hasil: [pH, Suhu, DO, Kekeruhan].
# Jangan menafsirkan rata-rata satu baris lintas fitur yang berbeda satuan sebagai
# indikator kualitas air. Axis=1 di atas digunakan hanya untuk memahami dimensi.
print('________________________________________________')
print('\n')

# 6. Boolean Indexing (Filtering)
# Perbandingan pada NumPy menghasilkan array boolean (True/False).
# Mask boolean dapat dipakai untuk mengambil baris yang memenuhi kondisi.

mask = X[:, 2] <= 6  # DO <= 6; contoh threshold untuk latihan, bukan standar kualitas air
print('Mask DO <= 6:', mask)  # [False  True  True False False]

print('Baris dengan DO <= 6:\n', dataset[mask])
print('Baris dengan Target 1:\n', dataset[y == 1])
print('Jumlah data Target 1:', np.sum(y == 1))  # True dihitung sebagai 1

# Memisahkan data menjadi dua cabang Decision Tree.
kiri = X[mask]
kanan = X[~mask]  # ~ membalik mask (NOT)
y_kiri = y[mask]   # label harus mengikuti mask yang sama
y_kanan = y[~mask]

print('Jumlah data kiri:', len(kiri))
print('Jumlah data kanan:', len(kanan))
print('Target kiri:', y_kiri)
print('Target kanan:', y_kanan)

# Gunakan & (AND), | (OR), dan ~ (NOT) untuk kondisi array.
# Bungkus setiap perbandingan dengan tanda kurung. Jangan gunakan and/or pada array.
mask_gabungan = (X[:, 0] > 8) & (X[:, 2] > 6)
print('Data pH > 8 dan DO > 6:\n', dataset[mask_gabungan])
print('________________________________________________')
print('\n')

# 7. Operasi Vektor dan Broadcasting
# Operasi aritmetika dilakukan per elemen.
# Broadcasting memungkinkan satu angka atau array dengan shape yang kompatibel
# diterapkan pada banyak elemen/baris tanpa menulis perulangan manual.

a = np.array([1, 2, 3])
b = np.array([4, 5, 6])

print('a + b:', a + b)   # [5 7 9]
print('a - b:', a - b)   # [-3 -3 -3]
print('a * b:', a * b)   # [4 10 18] (perkalian per elemen, bukan perkalian matriks)
print('a ** 2:', a ** 2)  # [1 4 9]

# Menggunakan fitur suhu, ubah Celsius menjadi Fahrenheit (contoh broadcasting).
suhu = X[:, 1]
fahrenheit = suhu * 9 / 5 + 32  # operasi terhadap seluruh nilai suhu
print('Suhu Fahrenheit:', np.round(fahrenheit, 2))

# Kurangi seluruh baris dengan nilai rata-rata per kolom (shape (4,)).
rata_fitur = np.mean(X, axis=0)
selisih = X - rata_fitur  # broadcasting (5, 4) dikurangi (4,)
print('Selisih setiap fitur dari rata-ratanya:\n', np.round(selisih, 3))
# Hasil ini disebut centering, belum standardisasi.
# Untuk model yang memerlukan preprocessing, parameter seperti rata-rata harus
# dihitung dari data training saja, bukan dari gabungan data training dan testing.
print('________________________________________________')
print('\n')

# 8. Unique dan Sorting
# unique() mencari nilai unik; return_counts=True juga menghitung frekuensinya.
# sort() mengurutkan nilai, sedangkan argsort() mengembalikan index terurut.

kelas, frekuensi = np.unique(y, return_counts=True)
print('Kelas:', kelas)          # [0 1]
print('Frekuensi:', frekuensi)  # [3 2]

do = X[:, 2]
print('DO terurut:', np.sort(do))
index_do = np.argsort(do)  # index baris yang membuat DO terurut dari kecil ke besar
print('Index terurut:', index_do)
print('Dataset terurut berdasarkan DO:\n', dataset[index_do])
# Pengurutan index menjaga kesesuaian seluruh fitur dan label.
print('________________________________________________')
print('\n')

# -----------------------------------------------------------------------------------------------------
# LATIHAN MANDIRI PERTEMUAN 3
# Target waktu: 25 menit. Kerjakan tanpa internet dan tanpa melihat bagian jawaban.
# Gunakan NumPy, bukan perulangan manual, apabila operasinya tersedia di NumPy.
#
# 1. Tampilkan shape dataset, X dan y. Kemudian tampilkan seluruh nilai kekeruhan.
# 2. Ambil baris index 1 sampai 3, hanya kolom pH dan DO.
# 3. Hitung rata-rata, minimum dan maksimum setiap fitur menggunakan axis=0.
# 4. Tampilkan data dengan suhu di atas 28 dan target 1.
# 5. Hitung jumlah dan persentase setiap kelas target menggunakan np.unique().
# 6. Bagi feature dan label ke cabang kiri dan kanan berdasarkan DO <= 6.
# 7. Urutkan dataset berdasarkan suhu dari terbesar ke terkecil; ambil 3 baris pertama.
# 8. Ubah array [1, 2, 3, 4, 5, 6] menjadi matriks 3 x 2, lalu hitung jumlah per baris.
#
# Ubah TAMPILKAN_JAWABAN menjadi True setelah latihan selesai untuk memeriksa output.
# Untuk latihan tanpa melihat solusi, berhenti membaca file sampai bagian ini.

TAMPILKAN_JAWABAN = False

if TAMPILKAN_JAWABAN:
    print('========== JAWABAN LATIHAN PERTEMUAN 3 ==========')

    # 1. Shape dan kekeruhan.
    print('1. Shape dataset:', dataset.shape)  # (5, 5)
    print('   Shape X:', X.shape)              # (5, 4)
    print('   Shape y:', y.shape)              # (5,)
    print('   Kekeruhan:', X[:, 3])
    print('\n')

    # 2. Slice baris 1, 2, 3; pilih kolom index 0 dan 2.
    print('2. pH dan DO baris index 1-3:\n', X[1:4, [0, 2]])
    print('\n')

    # 3. Statistik deskriptif sederhana per fitur (tidak termasuk target).
    print('3. Rata-rata:', np.round(np.mean(X, axis=0), 3))
    print('   Minimum:', np.min(X, axis=0))
    print('   Maksimum:', np.max(X, axis=0))
    print('\n')

    # 4. Gabungkan dua mask. Satu baris harus memenuhi kedua syarat.
    kondisi = (X[:, 1] > 28) & (y == 1)
    print('4. Suhu > 28 dan target 1:\n', dataset[kondisi])
    print('\n')

    # 5. np.unique() mengembalikan kelas dan jumlah kemunculan tiap kelas.
    kelas, jumlah = np.unique(y, return_counts=True)
    persen = jumlah / len(y) * 100
    for label, total, persentase in zip(kelas, jumlah, persen):
        print(f'5. Target {label}: {total} data ({persentase:.1f}%)')
    # Target 0 = 60%, target 1 = 40% pada lima sampel latihan, bukan seluruh CSV.
    print('\n')

    # 6. Mask yang sama harus digunakan untuk X dan y.
    mask_do = X[:, 2] <= 6
    print('6. Feature kiri:\n', X[mask_do])
    print('   Label kiri:', y[mask_do])
    print('   Feature kanan:\n', X[~mask_do])
    print('   Label kanan:', y[~mask_do])
    print('\n')

    # 7. argsort() memberikan index ascending; [::-1] membalik menjadi descending.
    index_suhu = np.argsort(X[:, 1])[::-1]
    print('7. Tiga suhu tertinggi:\n', dataset[index_suhu[:3]])
    # Suhu yang diharapkan: 33.3, 31.5, 29.5.
    print('\n')

    # 8. reshape(3, 2) tetap memiliki 6 elemen; axis=1 menjumlahkan tiap baris.
    hasil = np.arange(1, 7).reshape(3, 2)
    print('8. Matriks 3 x 2:\n', hasil)
    print('   Jumlah per baris:', np.sum(hasil, axis=1))  # [3 7 11]

# Setelah materi ini, siswa akan lebih mudah mempelajari statistik, normalisasi,
# standardisasi dan Euclidean Distance menggunakan NumPy pada pertemuan 4.


# %%
