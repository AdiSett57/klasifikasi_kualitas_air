# Python dasar for Machine Learning

# Struktur dan manipulasi data
# ---------------------------------------------------------------
# A. Nested List
# Nested list = list yang isinya list lagi. Satu baris = satu sampel air.
data = [
    [7.00, 23.4, 6.15, 16.6, 0],  # baris 0: [pH, Suhu, DO, Kekeruhan, Target]
    [9.30, 33.3, 5.83, 73.7, 0],  # baris 1
    [8.43, 29.5, 2.21, 56.8, 0],  # baris 2
    [8.96, 28.4, 6.27, 40.1, 1],  # baris 3: target 1
    [8.33, 31.5, 8.12, 40.4, 1]   # baris 4 (elemen terakhir, tanpa koma)
]

# Visualisasi struktur dataset
# Index pH      Suhu	DO      Kekeruhan	Target
# 0	    7	    23.4	6.15	16.6	    0
# 1	    9.3	    33.3	5.83	73.7	    0
# 2	    8.43	29.5	2.21	56.8	    0
# 3	    8.96	28.4	6.27	40.1	    1
# 4	    8.33	31.5	8.12	40.4	    1
# Feature (X) Label (y)
# ---------------------------------------------------------------

# B. Indexing dan Slicing
print('Baris pertama:', data[0])  # data[0] = baris dengan index 0 (index dimulai dari 0)
print('Column DO baris pertama:', data[0][2])  # data[baris][kolom]: baris 0, kolom 2 (DO) -> 6.15
print('Fitur baris pertama:', data[0][:-1])  # [:-1] = ambil semua elemen kecuali yang terakhir (fitur / X)
print('Target baris pertama:', data[0][-1])  # [-1] = elemen paling terakhir (target / y)
print('Tiga baris pertama:', data[:3])  # [:3] = ambil index 0 sampai 2 (index 3 tidak ikut)
print('________________________________________________')
print('\n')
# ---------------------------------------------------------------

# C. List Comprehension
# Memisahkan feature dan label.
# Cara Biasa :
X = []  # list kosong untuk menampung fitur tiap baris
y = []  # list kosong untuk menampung label tiap baris
for row in data:  # ulangi untuk setiap baris di dataset
    X.append(row[:-1])  # tambahkan fitur baris ini (semua kecuali terakhir) ke X
    y.append(row[-1])  # tambahkan label baris ini (elemen terakhir) ke y

print('Cara Biasa :')  # judul output
print('Feature (X):', X)  # tampilkan semua fitur
print('Label (y):', y)  # tampilkan semua label

# Cara Efisien :
X = [row[:-1] for row in data]  # list comprehension: hasil sama dengan loop di atas, hanya 1 baris
y = [row[-1] for row in data]  # ambil elemen terakhir dari setiap baris
print('\n')
print('________________________________________________')
print('Cara Efisien :')  # judul output
print('Feature (X):', X)  # hasil harus sama dengan cara biasa
print('Label (y):', y)  # hasil harus sama dengan cara biasa
print('\n')
# Keduanya menghasilkan output yang sama

# D. Fungsi statistik dasar
def rata_rata(nilai):  # fungsi hitung rata-rata dari sebuah list angka
    return sum(nilai) / len(nilai)  # jumlah seluruh nilai dibagi banyaknya nilai

ph = [row[0] for row in data]  # ambil kolom 0 (pH) dari setiap baris

print('________________________________________________')
print("Data pH:", ph)  # tampilkan semua nilai pH
print("Minimum:", min(ph))  # min() = nilai terkecil
print("Maksimum:", max(ph))  # max() = nilai terbesar
print("Rata-rata:", rata_rata(ph))  # panggil fungsi rata_rata buatan sendiri
print('________________________________________________')
print('\n')

# E. Dictionary
# Menghitung jumlah data pada setiap kelas target.
jumlah = {}  # dictionary kosong: key = kelas target, value = jumlah data

for row in data:  # periksa setiap baris
    target = row[-1]  # ambil target (kelas) baris ini
    jumlah[target] = jumlah.get(target, 0) + 1  # get(target, 0): ambil hitungan saat ini (0 jika belum ada), lalu tambah 1

print('Jumlah data pada setiap kelas target:', jumlah)  # contoh hasil: {0: 3, 1: 2}
print('________________________________________________')
print('\n')


# Latihan fundamental
# 1.Tampilkan seluruh nilai pH.
# 2.Hitung rata-rata suhu air.
# 3.Cari nilai DO tertinggi dan terendah.
# 4.Tampilkan seluruh baris dengan target 1.
# 5.Hitung persentase masing-masing kelas target.
# 6.Urutkan dataset berdasarkan nilai kekeruhan dari terkecil ke terbesar.
# 7.Buat fungsi untuk menghitung rata-rata berdasarkan index kolom.

# Jawaban latihan fundamental
# 1. Tampilkan seluruh nilai pH.
print('Nilai PH:', [row[0] for row in data])  # comprehension langsung di dalam print: ambil kolom pH

# 2. Hitung rata-rata suhu air.
suhu = [row[1] for row in data]  # ambil kolom 1 (Suhu)
print('Rata-rata suhu air:', rata_rata(suhu))  # pakai fungsi rata_rata yang sudah dibuat

# 3. Cari nilai DO tertinggi dan terendah.
do = [row[2] for row in data]  # ambil kolom 2 (DO)
print('DO tertinggi:', max(do))  # nilai DO terbesar
print('DO terendah:', min(do))  # nilai DO terkecil

# 4. Tampilkan seluruh baris dengan target 1.
print('Baris dengan target 1:', [row for row in data if row[-1] == 1])  # comprehension + filter: hanya baris yang targetnya 1

# 5. Hitung persentase masing-masing kelas target.
total = len(data)  # jumlah seluruh baris data
for kelas, count in jumlah.items():  # items() memberi pasangan (kelas, jumlah) dari dictionary
    print(f'Persentase kelas {kelas}: {count/total*100:.2f}%')  # f-string; :.2f = 2 angka di belakang koma

# 6. Urutkan dataset berdasarkan nilai kekeruhan dari terkecil ke terbesar.
data_terurut = sorted(data, key=lambda x: x[3])  # key=lambda: urutkan berdasarkan kolom 3 (Kekeruhan)
print('Dataset terurut berdasarkan kekeruhan:')  # judul output
for row in data_terurut:  # tampilkan hasil satu baris per baris
    print(row)  # cetak baris

# 7. Buat fungsi untuk menghitung rata-rata berdasarkan index kolom.
def rata_rata_kolom(index):  # index = nomor kolom yang ingin dihitung
    nilai = [row[index] for row in data]  # ambil seluruh nilai pada kolom tersebut
    return rata_rata(nilai)  # hitung dan kembalikan rata-ratanya

print('Rata-rata kolom 0 (pH):', rata_rata_kolom(0))  # kolom 0 = pH
print('Rata-rata kolom 1 (Suhu):', rata_rata_kolom(1))  # kolom 1 = Suhu
print('Rata-rata kolom 2 (DO):', rata_rata_kolom(2))  # kolom 2 = DO
print('Rata-rata kolom 3 (Kekeruhan):', rata_rata_kolom(3))  # kolom 3 = Kekeruhan
