# Pertemuan 4 - NumPy untuk Statistik dan Operasi Machine Learning
# Tujuan: memahami rumus matematika yang digunakan pada EDA, preprocessing,
# KNN dan Decision Tree, lalu mengimplementasikannya menggunakan NumPy.
# Hanya menggunakan NumPy (termasuk fungsi numerik dan np.random).
# Prasyarat: NumPy sudah terpasang. File ini dapat dijalankan secara offline.

import numpy as np

# Lima sampel kualitas air yang sama dengan pertemuan sebelumnya.
# Urutan kolom: [pH, Suhu, DO, Kekeruhan, Target]
# Target 0 dan 1 adalah dua kelas pada dataset, bukan fitur.
data = [
    [7.00, 23.4, 6.15, 16.6, 0],
    [9.30, 33.3, 5.83, 73.7, 0],
    [8.43, 29.5, 2.21, 56.8, 0],
    [8.96, 28.4, 6.27, 40.1, 1],
    [8.33, 31.5, 8.12, 40.4, 1]
]

dataset = np.array(data, dtype=float)
X = dataset[:, :-1]                 # feature: shape (5, 4)
y = dataset[:, -1].astype(int)      # label: shape (5,)
kolom = ['pH', 'Suhu', 'DO', 'Kekeruhan']

np.set_printoptions(precision=4, suppress=True)  # hanya mengatur tampilan angka

print('Dataset:')
print(dataset)
print('Feature:', kolom)
print('________________________________________________')
print('\n')

# 1. Statistik Deskriptif: Mean, Median, Min dan Max
# Mean (rata-rata) = jumlah seluruh nilai / jumlah data.
# Median = nilai tengah setelah data diurutkan. Jika jumlah data genap,
#          median adalah rata-rata dari dua nilai tengah.
# Min = nilai terkecil; Max = nilai terbesar.
# Range (jangkauan) = Max - Min.

ph = X[:, 0]

print('1. Mean, Median, Min dan Max')
print('Data pH:', ph)

# Perhitungan mean secara manual dan menggunakan NumPy.
mean_manual = np.sum(ph) / len(ph)
print('Mean pH manual:', mean_manual)
print('Mean pH NumPy:', np.mean(ph))  # 8.404

print('Median pH:', np.median(ph))    # 8.43
print('Min pH:', np.min(ph))         # 7.0
print('Max pH:', np.max(ph))         # 9.3
print('Range pH:', np.max(ph) - np.min(ph))  # 2.3

# axis=0 menghitung statistik masing-masing fitur, bukan seluruh matriks.
print('Rata-rata tiap fitur:', np.mean(X, axis=0))
print('Median tiap fitur:', np.median(X, axis=0))
print('Minimum tiap fitur:', np.min(X, axis=0))
print('Maksimum tiap fitur:', np.max(X, axis=0))
print('________________________________________________')
print('\n')

# 2. Variance dan Standard Deviation
# Variance (varians) mengukur seberapa menyebar data terhadap rata-ratanya.
#
# Rumus varians populasi:
#     var = sum((xi - mean) ** 2) / n
#
# Rumus standard deviation (simpangan baku):
#     std = sqrt(var)
#
# xi = nilai ke-i, mean = rata-rata, n = jumlah data.
# Std kecil: nilai cenderung berdekatan; std besar: nilai lebih menyebar.
# Varians memiliki satuan kuadrat, sedangkan std bersatuan sama dengan data.

mean_ph = np.mean(ph)
selisih = ph - mean_ph              # selisih setiap nilai terhadap mean
kuadrat_selisih = selisih ** 2       # kuadrat agar selisih tidak saling meniadakan
variance_manual = np.mean(kuadrat_selisih)
std_manual = np.sqrt(variance_manual)

print('2. Variance dan Standard Deviation')
print('Selisih pH dari mean:', selisih)
print('Kuadrat selisih:', kuadrat_selisih)
print('Variance manual:', variance_manual)
print('Variance NumPy:', np.var(ph))  # ddof=0 secara default (dibagi n)
print('Std manual:', std_manual)
print('Std NumPy:', np.std(ph))
print('Std tiap fitur:', np.std(X, axis=0))

# Untuk estimasi varians dari sampel, pembagi yang umum digunakan adalah n-1.
# np.var(..., ddof=1) dan np.std(..., ddof=1) memerlukan minimal 2 data.
print('Variance dengan pembagi n-1:', np.var(ph, ddof=1))
# Pada standardisasi di bawah, kita menggunakan std dengan ddof=0 secara konsisten.
print('________________________________________________')
print('\n')

# 3. Percentile dan Quartile
# Percentile menggambarkan posisi relatif suatu nilai dalam data terurut.
# Q1 = percentile 25, Q2 = percentile 50 (median), Q3 = percentile 75.
# NumPy secara default menggunakan interpolasi linear jika posisi percentile
# berada di antara dua nilai. Metode percentile lain dapat menghasilkan nilai berbeda.

do = X[:, 2]
q1, q2, q3 = np.percentile(do, [25, 50, 75])

print('3. Percentile dan Quartile')
print('DO terurut:', np.sort(do))
print('Q1 (25%):', q1)  # 5.83
print('Q2 (50%):', q2)  # 6.15
print('Q3 (75%):', q3)  # 6.27
print('Percentile 90:', np.percentile(do, 90))
print('________________________________________________')
print('\n')

# 4. Interquartile Range (IQR) dan Deteksi Outlier
# IQR = Q3 - Q1
# Batas bawah = Q1 - (1.5 * IQR)
# Batas atas  = Q3 + (1.5 * IQR)
# Nilai di luar batas tersebut ditandai sebagai kandidat outlier.
# Outlier belum tentu salah: periksa konteks dan alasan sebelum menghapus data.

def batas_iqr(nilai):
    q1, q3 = np.percentile(nilai, [25, 75], axis=0)
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr

# Contoh latihan tambahan, bukan baris baru pada dataset asli.
do_latihan = np.array([5.0, 5.5, 6.0, 6.5, 7.0, 25.0])
bawah, atas = batas_iqr(do_latihan)
mask_outlier = (do_latihan < bawah) | (do_latihan > atas)

print('4. IQR dan Deteksi Outlier')
print('DO latihan:', do_latihan)
print('Batas bawah:', bawah)
print('Batas atas:', atas)
print('Kandidat outlier:', do_latihan[mask_outlier])  # [25.]
print('Contoh jika diputuskan menghapus outlier:', do_latihan[~mask_outlier])

# Menghitung batas IQR untuk masing-masing fitur sekaligus.
batas_bawah, batas_atas = batas_iqr(X)
mask_fitur = (X < batas_bawah) | (X > batas_atas)
mask_baris = np.any(mask_fitur, axis=1)  # True jika setidaknya satu fitur terindikasi

print('Batas bawah per fitur:', batas_bawah)
print('Batas atas per fitur:', batas_atas)
print('Jumlah baris terindikasi outlier:', np.sum(mask_baris))
print('Baris terindikasi:\n', dataset[mask_baris])

# Untuk EDA, kita memeriksa data tanpa mengubahnya.
# Jika metode IQR menjadi bagian preprocessing model, hitung batas dari data
# training saja. Jangan membuang data testing untuk menaikkan skor model.
print('________________________________________________')
print('\n')

# 5. Correlation (Korelasi Pearson)
# Korelasi Pearson mengukur kekuatan dan arah hubungan LINEAR antarvariabel.
# Rumus:
#   r = sum((xi - mean_x) * (yi - mean_y))
#       / sqrt(sum((xi - mean_x)**2) * sum((yi - mean_y)**2))
#
# r mendekati +1: hubungan linear positif.
# r mendekati -1: hubungan linear negatif.
# r mendekati 0: hubungan linear lemah, bukan berarti tidak ada hubungan.
# Korelasi tidak membuktikan sebab-akibat.

suhu = X[:, 1]
do = X[:, 2]
selisih_suhu = suhu - np.mean(suhu)
selisih_do = do - np.mean(do)
pembilang = np.sum(selisih_suhu * selisih_do)
penyebut = np.sqrt(np.sum(selisih_suhu ** 2) * np.sum(selisih_do ** 2))

# Jika salah satu variabel konstan, penyebut = 0 dan korelasi tidak terdefinisi.
r_manual = pembilang / penyebut if penyebut != 0 else np.nan

print('5. Correlation')
print('Korelasi Suhu vs DO manual:', r_manual)
print('Korelasi Suhu vs DO NumPy:', np.corrcoef(suhu, do)[0, 1])

# rowvar=False: setiap kolom adalah variabel, setiap baris adalah observasi.
print('Correlation matrix antarfitur:')
print(kolom)
print(np.corrcoef(X, rowvar=False))

# Karena target merupakan label biner 0/1, korelasi Pearson terhadap target
# dapat dipakai sebagai petunjuk awal asosiasi linear (point-biserial).
# Gunakan hanya training jika hasil korelasi dipakai untuk feature selection.
# Lima sampel terlalu sedikit untuk menyimpulkan parameter paling berpengaruh.
print('Korelasi masing-masing fitur terhadap target:')
print(np.corrcoef(dataset, rowvar=False)[:-1, -1])
print('________________________________________________')
print('\n')

# 6. Random Permutation dan Train-Test Split
# Training data dipakai untuk mempelajari parameter preprocessing dan model.
# Testing data hanya digunakan untuk evaluasi akhir, bukan pemilihan parameter.
#
# Contoh pembagian 80:20 untuk belajar. Saat lomba, gunakan rasio dari juri.
# Pada 5 sampel, hasilnya hanya 4 training dan 1 testing; ini bukan dasar
# evaluasi model yang representatif. Untuk dataset penuh yang tidak seimbang,
# pelajari pembagian stratified agar proporsi kelas dapat dipertahankan.

rasio_train = 0.8
seed = 42  # seed tetap membuat pengacakan dapat diulang
rng = np.random.default_rng(seed)
index_acak = rng.permutation(len(X))  # mengacak index tanpa mengulang index
n_train = int(len(X) * rasio_train)

index_train = index_acak[:n_train]
index_test = index_acak[n_train:]

X_train, X_test = X[index_train], X[index_test]
y_train, y_test = y[index_train], y[index_test]

print('6. Random Permutation dan Train-Test Split')
print('Index acak:', index_acak)
print('Index training:', index_train)
print('Index testing:', index_test)
print('Shape X_train:', X_train.shape)
print('Shape X_test:', X_test.shape)
print('Target training:', y_train)
print('Target testing:', y_test)
# Pengacakan X dan y wajib memakai index yang sama agar label tidak tertukar.
# Mulai dari bagian berikut, parameter scaling dihitung hanya dari X_train.
print('________________________________________________')
print('\n')

# 7. Min-Max Normalization
# Mengubah skala fitur, biasanya ke rentang [0, 1] pada data training.
# Rumus:
#   x_norm = (x - min_train) / (max_train - min_train)
#
# Contoh: min=10, max=50, x=30 -> (30-10)/(50-10) = 0.5.
# Mengapa penting untuk KNN? Kekeruhan dan pH memiliki rentang berbeda,
# sehingga fitur dengan rentang besar bisa mendominasi jarak Euclidean.

def minmax_fit(X_train):
    minimum = np.min(X_train, axis=0)
    maksimum = np.max(X_train, axis=0)
    rentang = maksimum - minimum
    # Fitur konstan memiliki rentang nol. Gunakan pembagi 1 agar tidak error.
    # Hasil fitur konstan pada training menjadi 0.
    rentang = np.where(rentang == 0, 1.0, rentang)
    return minimum, rentang

def minmax_transform(X_data, minimum, rentang):
    return (X_data - minimum) / rentang

min_train, range_train = minmax_fit(X_train)
X_train_norm = minmax_transform(X_train, min_train, range_train)
X_test_norm = minmax_transform(X_test, min_train, range_train)

print('7. Min-Max Normalization')
print('Minimum training:', min_train)
print('Rentang training (pembagi):', range_train)
print('Training setelah normalisasi:\n', X_train_norm)
print('Testing setelah normalisasi:\n', X_test_norm)

# Data testing dapat menghasilkan nilai di bawah 0 atau di atas 1 apabila
# berada di luar rentang training. Hal tersebut normal; jangan menghitung
# ulang min-max dari testing. Target tidak ikut dinormalisasi.
print('________________________________________________')
print('\n')

# 8. Z-Score Standardization
# Standardisasi membuat fitur nonkonstan pada training memiliki mean sekitar 0
# dan standard deviation sekitar 1 (menggunakan ddof=0).
#
# Rumus:
#   z = (x - mean_train) / std_train
#
# Contoh: x=30, mean=20, std=5 -> z=2 (dua std di atas rata-rata).
# Berbeda dengan Min-Max, hasil Z-Score tidak terbatas pada rentang 0 sampai 1.

def standard_fit(X_train):
    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0)
    std = np.where(std == 0, 1.0, std)  # cegah pembagian nol pada fitur konstan
    return mean, std

def standard_transform(X_data, mean, std):
    return (X_data - mean) / std

mean_train, std_train = standard_fit(X_train)
X_train_std = standard_transform(X_train, mean_train, std_train)
X_test_std = standard_transform(X_test, mean_train, std_train)

print('8. Z-Score Standardization')
print('Mean training:', mean_train)
print('Std training (pembagi):', std_train)
print('Training setelah standardisasi:\n', X_train_std)
print('Testing setelah standardisasi:\n', X_test_std)
print('Mean hasil training:', np.mean(X_train_std, axis=0))
print('Std hasil training:', np.std(X_train_std, axis=0))

# Untuk KNN, pilih Min-Max ATAU standardisasi berdasarkan kebutuhan/validasi.
# Decision Tree pada fitur numerik umumnya tidak membutuhkan scaling.
# Jangan melakukan fit preprocessing secara terpisah terhadap data testing.
print('________________________________________________')
print('\n')

# 9. Euclidean Distance (Dasar KNN)
# Rumus jarak dua vektor:
#   d(a, b) = sqrt(sum((ai - bi)**2))
# Contoh: a=[1, 2], b=[4, 6]
#   d = sqrt((1-4)**2 + (2-6)**2) = sqrt(9+16) = 5.

def euclidean(a, b):
    return np.sqrt(np.sum((a - b) ** 2))

a = np.array([1.0, 2.0])
b = np.array([4.0, 6.0])

print('9. Euclidean Distance')
print('Euclidean antara', a, 'dan', b, ':', euclidean(a, b))  # 5.0

# Menghitung jarak dari satu sampel testing menuju semua sampel training.
# Gunakan data yang sudah berada pada skala yang sama (Min-Max).
sampel_baru = X_test_norm[0]  # vektor shape (4,)

# Broadcasting: (n_train, 4) dikurangi (4,).
# axis=1: jumlahkan kuadrat selisih per baris, bukan per fitur.
jarak = np.sqrt(np.sum((X_train_norm - sampel_baru) ** 2, axis=1))
print('Jarak ke setiap sampel training:', jarak)

# argsort() memberi index berdasarkan jarak dari terdekat ke terjauh.
index_terdekat = np.argsort(jarak)
K = 3  # contoh jumlah tetangga, bukan hasil pencarian K optimal
print('Index 3 tetangga terdekat:', index_terdekat[:K])
print('Jarak 3 tetangga:', jarak[index_terdekat[:K]])
print('Label 3 tetangga:', y_train[index_terdekat[:K]])

# Label target hanya digunakan untuk voting, tidak ikut dihitung sebagai jarak.
# Implementasi KNN lengkap dan pemilihan nilai K dipelajari kemudian.
print('________________________________________________')
print('\n')

# 10. Gini Impurity (Dasar Decision Tree)
# Gini mengukur ketidakmurnian kelas pada sebuah node.
# Rumus:
#   Gini = 1 - sum(p_k ** 2)
# p_k = proporsi data dalam kelas k (jumlah_k / jumlah_seluruh_data).
#
# Contoh: 3 target 0 dan 2 target 1.
#   Gini = 1 - (3/5)**2 - (2/5)**2 = 0.48
# Gini=0 berarti node hanya berisi satu kelas (murni).
# Gini maksimum untuk dua kelas yang seimbang adalah 0.5.

def gini(label):
    if len(label) == 0:
        return 0.0  # konvensi komputasi; cabang kosong tidak layak dipilih
    _, jumlah = np.unique(label, return_counts=True)
    proporsi = jumlah / len(label)
    return 1 - np.sum(proporsi ** 2)

print('10. Gini Impurity')
print('Target contoh:', y)
print('Gini seluruh sampel contoh:', gini(y))  # 0.48

# Menghitung kualitas satu kandidat split berdasarkan DO <= 6.
# Contoh hitung pada lima sampel, bukan model yang sudah dievaluasi.
# Threshold ini hanya ilustrasi matematika, bukan standar kualitas air.
mask = X[:, 2] <= 6
y_kiri = y[mask]
y_kanan = y[~mask]

# Gini setelah split = (n_kiri/n)*Gini(kiri) + (n_kanan/n)*Gini(kanan)
# Gini gain = Gini(parent) - Gini setelah split.
def gini_gain(label_parent, mask):
    kiri = label_parent[mask]
    kanan = label_parent[~mask]

    # Split tidak valid jika salah satu cabang kosong.
    if len(kiri) == 0 or len(kanan) == 0:
        return 0.0

    n = len(label_parent)
    gini_tertimbang = (len(kiri) / n * gini(kiri)
                       + len(kanan) / n * gini(kanan))
    return gini(label_parent) - gini_tertimbang

gini_kiri = gini(y_kiri)
gini_kanan = gini(y_kanan)
gini_split = (len(y_kiri) / len(y) * gini_kiri
              + len(y_kanan) / len(y) * gini_kanan)

print('Target cabang kiri:', y_kiri)    # [0 0]
print('Target cabang kanan:', y_kanan)  # [0 1 1]
print('Gini kiri:', gini_kiri)           # 0.0
print('Gini kanan:', gini_kanan)         # 0.4444...
print('Gini tertimbang:', gini_split)   # 0.2666...
print('Gini gain:', gini_gain(y, mask))  # 0.2133...

# Decision Tree membandingkan kandidat split yang valid pada data training,
# lalu memilih kondisi dengan penurunan Gini terbesar.
# Lima sampel kecil ini digunakan hanya untuk memahami perhitungan.
# Pengembangan tree secara rekursif dipelajari pada pertemuan Decision Tree.
print('________________________________________________')
print('\n')

# -----------------------------------------------------------------------------------------------------
# LATIHAN MANDIRI PERTEMUAN 4
# Saran waktu: 45 menit. Kerjakan tanpa internet dan tanpa melihat kunci jawaban.
#
# 1. Hitung mean, median, min, max, dan range suhu.
# 2. Hitung varians dan std DO secara manual, lalu cocokkan dengan NumPy.
# 3. Cari Q1, Q3, IQR dan kandidat outlier pada data kekeruhan.
# 4. Hitung korelasi Pearson antara pH dan DO, lalu interpretasikan secara singkat.
# 5. Buat pembagian training-testing 60:40 menggunakan seed 10. Pastikan
#    index training dan testing tidak tumpang tindih dan label tetap sesuai.
# 6. Lakukan Min-Max normalization pada hasil pembagian nomor 5. Gunakan
#    parameter dari training untuk mentransformasi testing.
# 7. Lakukan Z-Score standardization pada hasil pembagian nomor 5.
#    Buktikan tiap fitur nonkonstan pada training memiliki mean ~0 dan std ~1.
# 8. Hitung jarak Euclidean antara dua sampel pertama pada X_train_norm.
#    Lalu cari dua tetangga terdekat dari X_test_norm[0] pada X_train_norm.
#    (Gunakan hasil pembagian 80:20 dari bagian materi.)
# 9. Hitung Gini untuk label [0, 0, 0, 0], [0, 1, 0, 1] dan y.
# 10. Bandingkan Gini gain pada split DO <= 6, DO <= 6.21 dan pH <= 8.
#     Abaikan split yang menghasilkan cabang kosong. Pilih yang terbaik di
#     antara ketiga kandidat saja (bukan pencarian seluruh split).
#
# Ubah TAMPILKAN_JAWABAN menjadi True setelah mengerjakan latihan.

TAMPILKAN_JAWABAN = False

if TAMPILKAN_JAWABAN:
    print('========== JAWABAN LATIHAN PERTEMUAN 4 ==========')

    # 1. Statistik suhu (kolom index 1).
    suhu = X[:, 1]
    print('1. Mean suhu:', np.mean(suhu))  # 29.22
    print('   Median:', np.median(suhu))
    print('   Min:', np.min(suhu))
    print('   Max:', np.max(suhu))
    print('   Range:', np.max(suhu) - np.min(suhu))
    print('\n')

    # 2. Variance manual = rata-rata kuadrat selisih terhadap mean.
    do = X[:, 2]
    var_do = np.sum((do - np.mean(do)) ** 2) / len(do)
    std_do = np.sqrt(var_do)
    print('2. Variance manual vs NumPy:', var_do, np.var(do))
    print('   Std manual vs NumPy:', std_do, np.std(do))
    print('\n')

    # 3. Menggunakan IQR untuk mendeteksi kandidat outlier kekeruhan.
    kekeruhan = X[:, 3]
    q1, q3 = np.percentile(kekeruhan, [25, 75])
    bawah, atas = batas_iqr(kekeruhan)
    print('3. Q1:', q1, '| Q3:', q3, '| IQR:', q3 - q1)
    kondisi = (kekeruhan < bawah) | (kekeruhan > atas)
    print('   Batas bawah/atas:', bawah, atas)
    print('   Kandidat outlier:', kekeruhan[kondisi])
    print('\n')

    # 4. Matriks korelasi dua variabel berukuran 2 x 2.
    r = np.corrcoef(X[:, 0], X[:, 2])[0, 1]
    print('4. Korelasi pH dan DO:', r)
    print('   Pada lima sampel ini, r sekitar -0.062: hubungan linear sangat lemah.')
    # Tanda negatif menunjukkan arah negatif, tetapi besarnya mendekati nol.
    # Jangan menyimpulkan hubungan pada populasi dari lima sampel saja.
    # Jangan menyatakan pH menyebabkan perubahan DO berdasarkan korelasi saja.
    print('\n')

    # 5. Gunakan generator baru dengan seed 10 agar hasil dapat diulang.
    index = np.random.default_rng(10).permutation(len(X))
    batas = int(len(X) * 0.6)
    idx_train, idx_test = index[:batas], index[batas:]
    X_train_latih, X_test_latih = X[idx_train], X[idx_test]
    y_train_latih, y_test_latih = y[idx_train], y[idx_test]
    print('5. Index training:', idx_train)
    print('   Index testing:', idx_test)
    print('   Shape training/testing:', X_train_latih.shape, X_test_latih.shape)
    print('   Label training/testing:', y_train_latih, y_test_latih)
    print('   Index tumpang tindih:', np.intersect1d(idx_train, idx_test))  # []
    print('\n')

    # 6. Fit sekali dari training, transform kedua subset.
    minimum, rentang = minmax_fit(X_train_latih)
    train_norm = minmax_transform(X_train_latih, minimum, rentang)
    test_norm = minmax_transform(X_test_latih, minimum, rentang)
    print('6. Training Min-Max:\n', train_norm)
    print('   Testing Min-Max:\n', test_norm)
    print('\n')

    # 7. Standardisasi berdasarkan mean dan std training.
    mean, std = standard_fit(X_train_latih)
    train_std = standard_transform(X_train_latih, mean, std)
    test_std = standard_transform(X_test_latih, mean, std)
    print('7. Training Z-Score:\n', train_std)
    print('   Testing Z-Score:\n', test_std)
    print('   Mean training:', np.mean(train_std, axis=0))
    print('   Std training:', np.std(train_std, axis=0))
    print('\n')

    # 8. Gunakan dua vektor yang sudah berada pada skala yang sama.
    print('8. Jarak dua sampel training:', euclidean(X_train_norm[0], X_train_norm[1]))
    jarak_test = np.sqrt(np.sum((X_train_norm - X_test_norm[0]) ** 2, axis=1))
    idx = np.argsort(jarak_test)[:2]
    print('   Index dua tetangga:', idx)
    print('   Jarak:', jarak_test[idx])
    print('   Label:', y_train[idx])
    print('\n')

    # 9. Bandingkan node murni, node seimbang dan node pada lima sampel.
    print('9. Gini node murni:', gini(np.array([0, 0, 0, 0])))  # 0.0
    print('   Gini node seimbang:', gini(np.array([0, 1, 0, 1])))  # 0.5
    print('   Gini dataset contoh:', gini(y))  # 0.48
    print('\n')

    # 10. Bandingkan tiga kandidat split.
    # 6.21 adalah titik tengah antara 6.15 dan 6.27 pada lima sampel ini.
    kandidat = [
        ('DO <= 6', X[:, 2] <= 6),
        ('DO <= 6.21', X[:, 2] <= 6.21),
        ('pH <= 8', X[:, 0] <= 8)
    ]
    skor = []
    for nama, mask in kandidat:
        if np.any(mask) and np.any(~mask):
            gain = gini_gain(y, mask)
            skor.append((nama, gain))
            print('10.', nama, '| Gini gain:', gain)

    if skor:  # pilih gain terbesar dari kandidat valid saja
        terbaik = max(skor, key=lambda item: item[1])
        print('    Split terbaik dari 3 kandidat:', terbaik)
    # DO <= 6.21 menghasilkan dua cabang murni pada contoh (gain 0.48).
    # Hasil ini tidak menjamin threshold tersebut optimal pada 750 data asli.

# Tantangan lanjutan (opsional):
# Setelah menguasai lima sampel, ulangi statistik pada seluruh dataset CSV.
# Gunakan np.genfromtxt('dataset_water_quality.csv', delimiter=',',
#                       skip_header=1) untuk membaca CSV numerik saat latihan.
# Cek jumlah baris, kolom, missing value, label dan duplikasi sebelum preprocessing.
# Import CSV dan EDA lebih lengkap akan dipelajari menggunakan Pandas pada
# pertemuan 5 dan 6.
