# Pertemuan 2 — Sorting, Lambda, Function dan Recursion
# Pada pertemuan ini, kita mempelajari fundamental Python yang berhubungan langsung dengan implementasi KNN dan Decision Tree.

# Dataset: list berisi list (2 dimensi). Satu baris = satu sampel air.
# Urutan kolom: [index 0, index 1, index 2 (DO), index 3, index 4 (label kelas 0/1)]
data = [
    [7.00, 23.4, 6.15, 16.6, 0],  # baris 0: 4 fitur + label 0
    [9.30, 33.3, 5.83, 73.7, 0],  # baris 1
    [8.43, 29.5, 2.21, 56.8, 0],  # baris 2
    [8.96, 28.4, 6.27, 40.1, 1],  # baris 3: label 1
    [8.33, 31.5, 8.12, 40.4, 1]   # baris 4 (tanpa koma karena elemen terakhir)
]
print('dataset:', data)  # tampilkan seluruh dataset; koma membuat teks dan data dipisah spasi
print('________________________________________________')
print('\n')

# 1. Sorting
# Sorting digunakan untuk mengurutkan data, khususnya dalam mencari tetangga terdekat pada KNN dan menentukan kandidat threshold pada Decision Tree.
angka = [8, 3, 5, 1, 9]  # list angka yang belum berurutan
print('sorted(angka):', sorted(angka))  # sorted() mengembalikan list BARU urut naik: [1, 3, 5, 8, 9]
print('sorted(angka, reverse=True):', sorted(angka, reverse=True))  # reverse=True -> urut turun: [9, 8, 5, 3, 1]
print('\n')
print('________________________________________________')
# Perbedaan sort() dan sorted()
# sort()	Mengubah list asli
# sorted()	Menghasilkan list baru
# -----------------------------------------------------------------------------------------------------

# 2. Lambda
# Lambda adalah cara membuat fungsi sederhana tanpa memberikan nama fungsi.

# Function biasa
def get_do(row):  # mendefinisikan fungsi bernama get_do yang menerima satu baris data
    return row[2]  # mengembalikan nilai kolom index 2 (DO) sebagai "kunci" pengurutan
hasil = sorted(data, key=get_do)  # key=... : urutkan baris berdasarkan nilai yang dikembalikan get_do (DO kecil -> besar)
print('Hasil sorting menggunakan function biasa:')  # judul output
print(hasil)  # tampilkan dataset yang sudah terurut berdasarkan DO
print('\n')

# Menggunakan Lambda:
hasil = sorted(data, key=lambda row: row[2])  # lambda = fungsi mini tanpa nama; hasilnya sama persis dengan get_do di atas
print('\nHasil sorting menggunakan Lambda:')  # '\n' di awal = baris kosong sebelum judul
print(hasil)  # hasil harus sama dengan sorting function biasa
print('\n')
print('________________________________________________')
# -----------------------------------------------------------------------------------------------------

# 3. Zip
# zip() digunakan untuk memasangkan beberapa list berdasarkan posisi index.
print('Contoh penggunaan zip()')  # judul bagian zip
X = [7.0, 23.4, 6.15]  # list pertama (misal fitur dari sampel pertama)
Y = [9.3, 33.3, 5.83]  # list kedua (misal fitur dari sampel kedua)
for a, b in zip(X, Y):  # zip memasangkan X[0] dengan Y[0], X[1] dengan Y[1], dst; a dari X, b dari Y
    print(a, b)  # cetak pasangan nilai pada tiap iterasi
# output:
# 7.0 9.3
# 23.4 33.3
# 6.15 5.83
print('\n')

# contoh dalam menghitung Euclidean Distance.
def euclidean(x, y):  # fungsi jarak antara dua titik x dan y (list dengan panjang sama)
    # (a - b) ** 2    : selisih tiap fitur lalu dikuadratkan
    # sum(... for ...) : jumlahkan semua kuadrat selisih
    # ** 0.5           : akar kuadrat (pangkat 0.5)
    return sum((a - b) ** 2 for a, b in zip(x, y)) ** 0.5
print('rumus Euclidean Distance:', 'sum((a - b) ** 2 for a, b in zip(x, y)) ** 0.5')  # menampilkan rumus sebagai teks
print('Euclidean Distance antara X dan Y:', euclidean(X, Y))  # panggil fungsi dan cetak jarak X ke Y
print('________________________________________________')
print('\n')
# ------------------------------------------------------------------------------------------------------

# 4. Function
# Sekarang kita membuat fungsi untuk membagi dataset berdasarkan suatu kondisi.
def split_data(data, kolom, threshold):  # data = dataset, kolom = index fitur yang dicek, threshold = batas pemisah
    kiri = []  # wadah untuk baris yang nilainya <= threshold
    kanan = []  # wadah untuk baris yang nilainya > threshold

    for row in data:  # periksa baris satu per satu
        if row[kolom] <= threshold:  # jika nilai fitur pada kolom tersebut kurang dari/sama dengan threshold
            kiri.append(row)  # masukkan baris ke kelompok kiri
        else:  # jika tidak (nilainya lebih besar)
            kanan.append(row)  # masukkan baris ke kelompok kanan

    return kiri, kanan  # kembalikan dua list sekaligus (sebagai tuple)

kiri, kanan = split_data(data, 2, 6)  # bagi data berdasarkan kolom index 2 (DO) dengan threshold 6; hasil di-unpack ke kiri & kanan
# Fungsi ini merupakan salah satu fondasi pembentukan Decision Tree.

# 5. Recursion
# Recursion adalah sebuah fungsi yang memanggil dirinya sendiri.
# Konsep ini sangat penting dalam Decision Tree karena setiap cabang pohon dapat memiliki percabangan lagi.
# Contoh sederhana:
def hitung_mundur(n):
    if n <= 0:
        return

    print(n)
    hitung_mundur(n - 1)

print('hitung_mundur(3) memanggil hitung_mundur(2), lalu hitung_mundur(1), lalu hitung_mundur(0) yang berhenti karena base case terpenuhi.')
print(hitung_mundur(3))
print('________________________________________________')
# Dalam recursion, wajib memahami dua bagian:
# - Base case: kondisi penghentian.
# - Recursive case: pemanggilan fungsi kembali.
# Pada Decision Tree, recursion berhenti misalnya ketika seluruh data dalam sebuah node memiliki target yang sama atau kedalaman maksimum sudah tercapai.


# -------------------------------------

# Latihan pertemuan 2
# 1. Urutkan dataset berdasarkan suhu secara descending menggunakan Lambda.
# 2. Ambil tiga data dengan nilai DO tertinggi.
# 3. Buat fungsi untuk menghitung Euclidean Distance antara dua baris berdasarkan empat fitur.
# 4. Buat fungsi untuk membagi dataset berdasarkan pH dengan threshold 8.
# 5. Buat fungsi recursive untuk menghitung jumlah angka dari 1 sampai n.
# 6. Gunakan zip() untuk memasangkan label aktual dengan label prediksi.

# Jawaban latihan pertemuan 2
# 1. Urutkan dataset berdasarkan suhu secara descending menggunakan Lambda.
# Suhu ada di kolom index 1. reverse=True membuat urutan dari terbesar ke terkecil (descending).
data_suhu_desc = sorted(data, key=lambda row: row[1], reverse=True)  # lambda mengambil suhu tiap baris sebagai kunci urutan
print('1. Dataset terurut berdasarkan suhu (descending):')  # judul output
for row in data_suhu_desc:  # tampilkan satu baris per baris agar mudah dibaca
    print(row)  # suhu harus berurutan: 33.3, 31.5, 29.5, 28.4, 23.4
print('\n')

# 2. Ambil tiga data dengan nilai DO tertinggi.
# DO ada di kolom index 2. Urutkan descending berdasarkan DO, lalu potong 3 data pertama dengan slicing.
tiga_do_tertinggi = sorted(data, key=lambda row: row[2], reverse=True)[:3]  # [:3] = ambil index 0, 1, 2
print('2. Tiga data dengan DO tertinggi:')  # judul output
for row in tiga_do_tertinggi:  # tampilkan hasilnya
    print(row)  # DO yang muncul: 8.12, 6.27, 6.15
print('\n')

# 3. Buat fungsi untuk menghitung Euclidean Distance antara dua baris berdasarkan empat fitur.
# Satu baris punya 5 elemen (4 fitur + 1 target). Target BUKAN fitur, jadi tidak boleh ikut dihitung.
def euclidean_baris(baris_a, baris_b):  # menerima dua baris data utuh (termasuk target)
    return euclidean(baris_a[:4], baris_b[:4])  # [:4] membuang target, lalu pakai fungsi euclidean yang sudah ada
print('3. Jarak baris 0 ke baris 1:', euclidean_baris(data[0], data[1]))  # jarak dua sampel pertama
print('3. Jarak baris 0 ke baris 0:', euclidean_baris(data[0], data[0]))  # jarak ke diri sendiri selalu 0.0
print('\n')

# 4. Buat fungsi untuk membagi dataset berdasarkan pH dengan threshold 8.
# pH ada di kolom index 0. Cukup memakai split_data yang sudah dibuat, dengan kolom=0 dan threshold=8.
def split_ph(dataset):  # dataset = list baris data
    return split_data(dataset, 0, 8)  # kolom 0 = pH, threshold 8; mengembalikan (kiri, kanan)
ph_kiri, ph_kanan = split_ph(data)  # kiri: pH <= 8, kanan: pH > 8
print('4. Kiri (pH <= 8):', ph_kiri)  # hanya baris pertama (pH 7.00)
print('4. Kanan (pH > 8):', ph_kanan)  # empat baris lainnya
print('\n')

# 5. Buat fungsi recursive untuk menghitung jumlah angka dari 1 sampai n.
# Base case: n <= 0 -> jumlahnya 0 (berhenti memanggil diri sendiri).
# Recursive case: jumlah(n) = n + jumlah(n - 1).
# Contoh jumlah_angka(3) = 3 + jumlah_angka(2) = 3 + (2 + jumlah_angka(1)) = 3 + (2 + (1 + jumlah_angka(0))) = 3 + 2 + 1 + 0 = 6
def jumlah_angka(n):  # n = angka terakhir yang dijumlahkan
    if n <= 0:  # base case: kondisi penghentian
        return 0  # tidak ada angka lagi untuk dijumlahkan
    return n + jumlah_angka(n - 1)  # recursive case: n ditambah jumlah angka dari 1 sampai n-1
print('5. Jumlah angka 1 sampai 5:', jumlah_angka(5))  # 5+4+3+2+1 = 15
print('5. Jumlah angka 1 sampai 10:', jumlah_angka(10))  # 55
print('\n')

# 6. Gunakan zip() untuk memasangkan label aktual dengan label prediksi.
label_aktual = [row[-1] for row in data]  # label asli dari dataset: [0, 0, 0, 1, 1]
label_prediksi = [0, 0, 1, 1, 1]  # contoh hasil prediksi model (dibuat manual untuk latihan)
benar = 0  # penghitung prediksi yang tepat
print('6. Pasangan (aktual, prediksi):')  # judul output
for aktual, prediksi in zip(label_aktual, label_prediksi):  # zip memasangkan elemen yang index-nya sama
    print(aktual, prediksi)  # cetak pasangan
    if aktual == prediksi:  # prediksi tepat jika sama dengan label asli
        benar += 1  # tambah hitungan benar
print('6. Akurasi:', benar / len(label_aktual) * 100, '%')  # 4 benar dari 5 = 80.0 %