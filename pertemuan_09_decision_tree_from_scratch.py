# Pertemuan 9 - Implementasi Decision Tree from Scratch
# LKS AI Jatim 2026: Machine Learning (40% bobot penilaian).
#
# Pada pertemuan 8 kita menghitung Gini, Entropy dan Best Split.
# Sekarang seluruh konsep tersebut digabung menjadi model Decision Tree
# klasifikasi numerik biner (label 0/1) yang dapat dilatih dan memprediksi.
#
# Tujuan: siswa mampu menulis algoritma dari file kosong, tanpa internet,
# tanpa Scikit-learn, dan menjelaskan struktur pohon kepada juri.
#
# Letakkan dataset_water_quality.csv di folder yang sama dengan file ini.
# Jalankan dari terminal folder tersebut:
# python pertemuan_9_decision_tree_from_scratch.py
#
# Library: hanya NumPy dan Pandas. Semua fungsi model ditulis sendiri.
# Jika CSV belum tersedia, set DATASET_PENUH = False.

import numpy as np
import pandas as pd

CSV_PATH = 'dataset_water_quality.csv'
FITUR = ['pH', 'Suhu', 'DO', 'Kekeruhan']
TARGET = 'Target'
SEED = 42  #angka awal untuk pengacakan ikuti ketentuan juri saat lomba jika tidak disebutkan gunakan angka genap berapa saja,
TEST_RATIO = 0.20           # contoh; ikuti ketentuan juri saat lomba
DATASET_PENUH = True #jika false maka hanya memkai dataset sampel buatan
TAMPILKAN_JAWABAN = False

KRITERIA = 'gini'            # 'gini' atau 'entropy'
MAX_DEPTH = 4                # contoh batas kedalaman, bukan hasil optimasi
EPS = 1e-12                  # toleransi floating-point
# Min samples split/leaf, tuning dan pruning akan diperdalam di pertemuan 10.

# -----------------------------------------------------------------------------------------------------
# 1. Mengingat struktur Decision Tree dan alur kerja model
#
#                  Root
#               (fitur <= t)
#                /       \
#              Ya        Tidak
#            /             \
#         Node/Leaf       Node/Leaf
#
# fit(X, y)       : mempelajari kondisi percabangan dari data training.
# _best_split()   : memilih fitur dan threshold dengan gain terbesar.
# _grow_tree()    : membangun node dan cabang secara rekursif.
# predict(X)      : mengikuti kondisi setiap node sampai leaf.
#
# Base case pada recursion: node berhenti dan menjadi leaf.
# Recursive case: data dibagi lalu fungsi dipanggil kembali pada kedua subset.
#
# Root memiliki depth=0; anak root depth=1; dan seterusnya.
# Tree biner: cabang kiri menerima x <= threshold, cabang kanan x > threshold.
# Leaf mengembalikan kelas mayoritas dari data training di node tersebut.

data = np.array([
    [7.00, 23.4, 6.15, 16.6, 0],
    [9.30, 33.3, 5.83, 73.7, 0],
    [8.43, 29.5, 2.21, 56.8, 0],
    [8.96, 28.4, 6.27, 40.1, 1],
    [8.33, 31.5, 8.12, 40.4, 1]
], dtype=float)

X = data[:, :-1]
y = data[:, -1].astype(int)

print('1. Lima sampel latihan:')
print(pd.DataFrame(data, columns=FITUR + [TARGET]))
print('X:', X.shape, '| y:', y)
print('________________________________________________\n')

# -----------------------------------------------------------------------------------------------------
# 2. Fungsi matematika dasar (review pertemuan 8)
# p_k adalah proporsi kelas k pada node.
# p_k = jumlah data kelas k / jumlah seluruh data pada node.
# Gini = 1 - sum(p_k ** 2)
# Entropy = -sum(p_k * log2(p_k))
# Untuk y=[0,0,0,1,1]: Gini=0.48; Entropy sekitar 0.970951.

def proporsi_kelas(label):
    if len(label) == 0:
        return np.array([], dtype=float)

    _, jumlah = np.unique(label, return_counts=True)
    return jumlah / len(label)


def gini(label):
    p = proporsi_kelas(label)
    return float(1 - np.sum(p ** 2)) if len(p) else 0.0


def entropy(label):
    p = proporsi_kelas(label)
    # Tidak ada log2(0) karena np.unique hanya menghitung kelas yang muncul.
    return float(-np.sum(p * np.log2(p))) if len(p) else 0.0


def distribusi(label):
    kelas, jumlah = np.unique(label, return_counts=True)
    return {int(k): int(n) for k, n in zip(kelas, jumlah)}


def kelas_mayoritas(label):
    if len(label) == 0:
        raise ValueError('Node kosong tidak memiliki kelas mayoritas.')

    kelas, jumlah = np.unique(label, return_counts=True)
    # np.unique mengurutkan kelas. Jika seri, argmax memilih yang pertama.
    # Dengan label 0/1, kelas 0 dipilih saat frekuensi tepat sama.
    return int(kelas[np.argmax(jumlah)])


def kandidat_threshold(kolom):
    nilai = np.unique(kolom)  # nilai berbeda, sudah terurut
    # Titik tengah antar dua nilai berbeda yang berdekatan.
    return nilai[:-1] + (nilai[1:] - nilai[:-1]) / 2


print('2. Gini:', gini(y), '| Entropy:', entropy(y))
print('Distribusi:', distribusi(y))
print('Kelas mayoritas:', kelas_mayoritas(y))
print('Kandidat threshold DO:', kandidat_threshold(X[:, 2]))
print('________________________________________________\n')

# -----------------------------------------------------------------------------------------------------
# 3. Konsep OOP untuk model Machine Learning
# Class adalah cetakan objek. Objek model menyimpan konfigurasi dan hasil fit.
# __init__() dijalankan ketika objek dibuat.
# self berisi atribut/method dari objek tersebut.
#
# Contoh:
# model = DecisionTree(criterion='gini', max_depth=4)
# model.fit(X_train, y_train)
# hasil = model.predict(X_baru)
#
# self.tree menyimpan root (dictionary). Node internal berisi kondisi dan
# dictionary anak kiri/kanan. Leaf hanya menyimpan informasi prediksi.
#
# Perhatikan nama method dengan awalan underscore: method internal model.
# Pada pertemuan ini kita membuat tree sederhana dengan batas max_depth
# untuk mencegah pohon latihan terlalu besar, tanpa tuning otomatis.

class DecisionTree:
    def __init__(self, criterion='gini', max_depth=None):
        if criterion not in ('gini', 'entropy'):
            raise ValueError("criterion harus 'gini' atau 'entropy'.")

        if max_depth is not None and (
            not isinstance(max_depth, (int, np.integer)) or
            isinstance(max_depth, (bool, np.bool_)) or max_depth < 0
        ):
            raise ValueError('max_depth harus integer nonnegatif atau None.')

        self.criterion = criterion
        self.max_depth = max_depth  # None = tanpa batas kedalaman eksplisit
        self.tree = None           # belum ada model sebelum fit()
        self.n_features = None

    # 3A. Memilih rumus impurity sesuai konfigurasi.
    def _impurity(self, label):
        if self.criterion == 'gini':
            return gini(label)
        return entropy(label)

    # 3B. Mencari best split.
    # Weighted impurity = (n_left*I_left + n_right*I_right) / n_parent
    # Gain = I_parent - weighted impurity.
    # Coba semua fitur dan seluruh midpoint yang menghasilkan dua cabang.
    def _best_split(self, X_node, y_node):
        parent_impurity = self._impurity(y_node)
        n = len(y_node)

        best = None

        for j in range(X_node.shape[1]):
            # j adalah index fitur (bukan index label).
            for threshold in kandidat_threshold(X_node[:, j]):
                mask = X_node[:, j] <= threshold
                y_left = y_node[mask]
                y_right = y_node[~mask]
                n_left, n_right = len(y_left), len(y_right)

                if n_left == 0 or n_right == 0:
                    continue  # split tidak valid

                weighted = (n_left * self._impurity(y_left) +
                            n_right * self._impurity(y_right)) / n
                gain = parent_impurity - weighted

                # Jika nilainya seri dalam toleransi EPS, pertahankan
                # kandidat pertama berdasarkan urutan fitur dan threshold.
                if best is None or gain > best['gain'] + EPS:
                    best = {
                        'feature': j,
                        'threshold': float(threshold),
                        'gain': float(gain)
                    }

        return best

    # 3C. Membangun node secara REKURSIF.
    # Setiap pemanggilan hanya melihat data milik node tersebut.
    # Kita selalu mencatat prediksi mayoritas; jika berhenti, node menjadi leaf.
    #
    # Base case:
    #   a. Node murni (hanya satu kelas).
    #   b. Kedalaman sudah mencapai max_depth (jika ditentukan).
    #   c. Tidak ada split valid, atau gain tidak positif melebihi toleransi.
    #
    # Recursive case:
    #   node kiri  = _grow_tree(X_left, y_left, depth+1)
    #   node kanan = _grow_tree(X_right, y_right, depth+1)
    #
    # Karena cabang kosong dilarang, setiap anak memuat lebih sedikit sampel
    # daripada parent. Ini membantu menjamin recursion tidak berputar terus.
    def _grow_tree(self, X_node, y_node, depth):
        impurity = self._impurity(y_node)

        node = {
            'is_leaf': True,
            'prediction': kelas_mayoritas(y_node),
            'samples': len(y_node),
            'counts': distribusi(y_node),
            'impurity': impurity,
            'depth': depth
        }

        # Base case 1: node murni.
        if impurity <= EPS:
            node['reason'] = 'pure'
            return node

        # Base case 2: sudah mencapai batas kedalaman.
        if self.max_depth is not None and depth >= self.max_depth:
            node['reason'] = 'max_depth'
            return node

        # Base case 3: tidak mempunyai split yang memperbaiki impurity.
        best = self._best_split(X_node, y_node)

        if best is None or best['gain'] <= EPS:
            node['reason'] = 'no_positive_gain'
            return node

        # Recursive case: node murni belum tercapai dan split valid ditemukan.
        j = best['feature']
        t = best['threshold']
        mask = X_node[:, j] <= t

        node['is_leaf'] = False
        node['feature'] = j
        node['threshold'] = t
        node['gain'] = best['gain']
        node['left'] = self._grow_tree(X_node[mask], y_node[mask], depth + 1)
        node['right'] = self._grow_tree(X_node[~mask], y_node[~mask], depth + 1)

        return node

    # 3D. Training model: fit().
    # Validasi:
    # - X adalah array 2D, y array 1D, jumlah baris sama.
    # - minimal satu sampel dan satu fitur.
    # - fitur numerik, finite, tanpa NaN/infinity.
    # - label integer biner 0/1 (bukan target yang sudah dinormalisasi).
    def fit(self, X_train, y_train):
        X_train = np.asarray(X_train, dtype=float)
        y_train = np.asarray(y_train)

        if X_train.ndim != 2 or y_train.ndim != 1:
            raise ValueError('X harus 2D dan y harus 1D.')

        if len(X_train) != len(y_train) or len(y_train) == 0 or X_train.shape[1] == 0:
            raise ValueError('Jumlah sampel harus sama dan fitur/label tidak boleh kosong.')

        if not np.isfinite(X_train).all():
            raise ValueError('X mengandung missing value/infinity. Lakukan preprocessing.')

        if not np.isin(y_train, [0, 1]).all():
            raise ValueError('Label untuk latihan klasifikasi ini hanya 0 atau 1.')

        y_train = y_train.astype(int)
        self.tree = self._grow_tree(X_train, y_train, depth=0)
        self.n_features = X_train.shape[1]

        # Mengembalikan self agar dapat menulis model = DecisionTree().fit(X, y).
        return self

    # 3E. Prediksi satu sampel: recursion mengikuti satu cabang saja.
    # Jika leaf, kembalikan kelas. Jika internal, bandingkan fitur dengan t.
    def _predict_one(self, sampel, node):
        if node['is_leaf']:
            return node['prediction']

        if sampel[node['feature']] <= node['threshold']:
            return self._predict_one(sampel, node['left'])

        return self._predict_one(sampel, node['right'])

    # 3F. Prediksi banyak sampel: predict().
    # Setiap baris menghasilkan satu label, dalam urutan yang sama.
    def predict(self, X_data):
        self._check_fitted()
        X_data = np.asarray(X_data, dtype=float)

        if X_data.ndim != 2 or X_data.shape[1] != self.n_features:
            raise ValueError('X_data harus 2D dengan jumlah fitur sama seperti training.')

        if not np.isfinite(X_data).all():
            raise ValueError('Data prediksi mengandung NaN/infinity.')

        return np.array([
            self._predict_one(sampel, self.tree)
            for sampel in X_data
        ], dtype=int)

    def _check_fitted(self):
        if self.tree is None:
            raise RuntimeError('Jalankan fit() sebelum menggunakan model.')

    # 3G. Menelusuri jalur prediksi (untuk presentasi juri).
    # Jalur berupa list kondisi yang dilewati; tidak mengubah model.
    def trace(self, sampel, feature_names=None):
        self._check_fitted()
        sampel = np.asarray(sampel, dtype=float)

        if sampel.shape != (self.n_features,) or not np.isfinite(sampel).all():
            raise ValueError('Satu sampel harus berupa vektor finite sesuai jumlah fitur.')

        if feature_names is None:
            feature_names = [f'X[{j}]' for j in range(self.n_features)]
        if len(feature_names) != self.n_features:
            raise ValueError('Jumlah nama fitur tidak sesuai.')

        node = self.tree
        jalur = []

        while not node['is_leaf']:
            j = node['feature']
            t = node['threshold']

            if sampel[j] <= t:
                jalur.append(f'{feature_names[j]}={sampel[j]:g} <= {t:.6g} -> kiri')
                node = node['left']
            else:
                jalur.append(f'{feature_names[j]}={sampel[j]:g} > {t:.6g} -> kanan')
                node = node['right']

        jalur.append(f'Leaf: kelas {node["prediction"]}, distribusi {node["counts"]}')
        return jalur

    # 3H. Menampilkan struktur pohon dalam bentuk teks.
    # Indentasi makin dalam mengikuti depth. max_levels membatasi tampilan
    # saja, bukan memangkas pohon yang telah dilatih.
    def print_tree(self, feature_names=None, max_levels=None):
        self._check_fitted()
        if feature_names is None:
            feature_names = [f'X[{j}]' for j in range(self.n_features)]
        if len(feature_names) != self.n_features:
            raise ValueError('Jumlah nama fitur tidak sesuai.')

        def tampil(node, prefix='', cabang='ROOT'):
            deskripsi = (f'n={node["samples"]}, kelas={node["counts"]}, '
                         f'impurity={node["impurity"]:.4f}')

            if node['is_leaf']:
                print(f'{prefix}{cabang}: Leaf -> {node["prediction"]} '
                      f'({deskripsi}; {node["reason"]})')
                return

            if max_levels is not None and node['depth'] >= max_levels:
                print(f'{prefix}{cabang}: ... (cabang lanjutan disembunyikan; {deskripsi})')
                return

            nama = feature_names[node['feature']]
            print(f'{prefix}{cabang}: {nama} <= {node["threshold"]:.6g}? '
                  f'({deskripsi}; gain={node["gain"]:.4f})')

            tampil(node['left'], prefix + '    ', 'Ya')
            tampil(node['right'], prefix + '    ', 'Tidak')

        tampil(self.tree)

    # 3I. Menghitung statistik pohon secara rekursif.
    # Depth maksimum aktual = kedalaman leaf terdalam.
    # Jumlah node = semua internal + leaf; binary tree penuh mempunyai
    # jumlah node = 2*jumlah leaf-1 karena setiap internal mempunyai dua anak.
    def tree_stats(self):
        self._check_fitted()

        def hitung(node):
            if node['is_leaf']:
                return {'nodes': 1, 'leaves': 1, 'depth': node['depth']}

            kiri = hitung(node['left'])
            kanan = hitung(node['right'])

            return {
                'nodes': 1 + kiri['nodes'] + kanan['nodes'],
                'leaves': kiri['leaves'] + kanan['leaves'],
                'depth': max(kiri['depth'], kanan['depth'])
            }

        return hitung(self.tree)


# CATATAN:
# Algoritma _best_split sederhana menghitung impurity ulang untuk tiap
# threshold. Cocok untuk memahami logika dan dataset 750 baris.
# Untuk dataset jauh lebih besar, pencarian dapat dipercepat menggunakan
# sorting dan cumulative class counts. Jangan melakukan optimasi tersebut
# sebelum implementasi dasar benar.
# Tree berhenti jika gain <= EPS. Ini kebijakan sederhana untuk latihan,
# bukan berarti semua pola dapat dipelajari. Contoh XOR dapat memerlukan
# split awal dengan gain nol. Keterbatasan dan regularisasi dibahas nanti.

# -----------------------------------------------------------------------------------------------------
# 4. Demonstrasi pertama: lima sampel kualitas air.
# Pada pertemuan 8, root terbaik DO <= 6.21 memisahkan kelima sampel sempurna.
# Model tidak diberi threshold tersebut. fit() mencarinya dari X dan y.

model_kecil = DecisionTree(criterion=KRITERIA, max_depth=MAX_DEPTH)
model_kecil.fit(X, y)

print('4. Decision Tree lima sampel:')
model_kecil.print_tree(FITUR)
print('Statistik pohon:', model_kecil.tree_stats())
print('Label aktual:', y)
print('Prediksi training:', model_kecil.predict(X))
# Hasil cocok pada sampel training bukan jaminan akurasi pada data baru.
print('________________________________________________\n')

# -----------------------------------------------------------------------------------------------------
# 5. Demonstrasi recursion lebih dari satu level.
# Lima sampel sebelumnya langsung murni dalam satu split, sehingga gunakan
# data buatan yang memerlukan dua level. Data ini BUKAN pengukuran air.
#
# X_demo = [[1],[2],[3],[4],[5],[6]]
# y_demo = [0,0,1,1,0,0]
#
# Salah satu split terbaik adalah X <= 2.5:
# Kiri  [0,0]     -> leaf 0
# Kanan [1,1,0,0] -> masih campur, lakukan split lagi X <= 4.5.

X_demo = np.array([[1], [2], [3], [4], [5], [6]], dtype=float)
y_demo = np.array([0, 0, 1, 1, 0, 0])
model_demo = DecisionTree(criterion='gini', max_depth=3).fit(X_demo, y_demo)

print('5. Tree pada contoh recursion:')
model_demo.print_tree(['Nilai'])
print('Statistik:', model_demo.tree_stats())
print('Prediksi:', model_demo.predict(X_demo))

print('Jalur nilai 3.5:')
for langkah in model_demo.trace([3.5], ['Nilai']):
    print(langkah)
print('________________________________________________\n')

# -----------------------------------------------------------------------------------------------------
# 6. Prediksi data baru.
# predict() menerima matriks 2D (n_sampel, n_fitur).
# Untuk satu sampel gunakan reshape(1, -1) atau [[...]].
# Urutan fitur harus sama: pH, Suhu, DO, Kekeruhan.
# Contoh berikut adalah input buatan untuk latihan penelusuran.

sampel_baru = np.array([7.8, 27.0, 7.0, 35.0])
sampel_lain = np.array([7.8, 27.0, 3.5, 35.0])

print('6. Prediksi satu sampel:', model_kecil.predict(sampel_baru.reshape(1, -1)))
print('Prediksi dua sampel:',
      model_kecil.predict(np.vstack([sampel_baru, sampel_lain])))

print('Jalur prediksi sampel pertama:')
for langkah in model_kecil.trace(sampel_baru, FITUR):
    print(langkah)
# Jangan menyamakan prediksi kelas dengan penilaian ilmiah kelayakan air.
print('________________________________________________\n')

# -----------------------------------------------------------------------------------------------------
# 7. Train-test split pada dataset kualitas air lengkap.
# Mengikuti pertemuan 6-8:
# 750 data -> 600 training (80%), 150 testing (20%), seed=42.
# Testing tidak digunakan untuk memilih split, parameter atau model.
# Evaluasi menggunakan validation untuk tuning pada pertemuan 10;
# testing untuk evaluasi akhir pada pertemuan 11.

def stratified_split(dataframe, test_ratio=0.2, seed=42):
    if not 0 < test_ratio < 1:
        raise ValueError('Rasio testing harus antara 0 dan 1.')

    rng = np.random.default_rng(seed)
    posisi_train, posisi_test = [], []
    label = dataframe[TARGET].to_numpy()

    for k in np.unique(label):
        posisi = rng.permutation(np.flatnonzero(label == k))
        if len(posisi) < 2:
            raise ValueError('Setiap kelas memerlukan minimal dua sampel.')

        n_test = max(1, min(int(round(len(posisi)*test_ratio)), len(posisi)-1))
        posisi_test.extend(posisi[:n_test])
        posisi_train.extend(posisi[n_test:])

    return (dataframe.iloc[rng.permutation(posisi_train)].copy(),
            dataframe.iloc[rng.permutation(posisi_test)].copy())


if DATASET_PENUH:
    try:
        df = pd.read_csv(CSV_PATH)
    except FileNotFoundError:
        raise SystemExit('CSV tidak ditemukan. Letakkan CSV di folder kerja atau gunakan DATASET_PENUH=False.')

    df = df[FITUR + [TARGET]].copy()

    # Data asli telah diperiksa pada pertemuan sebelumnya.
    # Untuk dataset lomba yang kotor, lakukan preprocessing pertemuan 6.
    if not np.isfinite(df.to_numpy(dtype=float)).all():
        raise ValueError('Bersihkan missing value/infinity sebelum training.')
    if set(df[TARGET].unique()) != {0, 1}:
        raise ValueError('Dataset harus mempunyai kelas 0 dan 1.')

    df = df.drop_duplicates().reset_index(drop=True)
    df[TARGET] = df[TARGET].astype(int)
    train, test = stratified_split(df, TEST_RATIO, SEED)

    assert len(train.index.intersection(test.index)) == 0
    X_train = train[FITUR].to_numpy(dtype=float)
    y_train = train[TARGET].to_numpy(dtype=int)
    X_test = test[FITUR].to_numpy(dtype=float)
    y_test = test[TARGET].to_numpy(dtype=int)

    print('7. Pembagian data:')
    print('Training:', X_train.shape, '| distribusi:', distribusi(y_train))
    print('Testing (disimpan):', X_test.shape, '| distribusi:', distribusi(y_test))
    print('Scaling tidak diterapkan karena Tree numerik tidak memerlukan jarak.')
    print('________________________________________________\n')

    # -------------------------------------------------------------------------------------------------
    # 8. Training Decision Tree pada 600 sampel.
    # MAX_DEPTH=4 dan KRITERIA='gini' ditetapkan sebagai contoh pembelajaran.
    # Memperbesar depth dapat meningkatkan kompleksitas, belum tentu kualitas
    # pada data baru. Jangan menganggap konfigurasi ini sebagai model optimal.

    model = DecisionTree(criterion=KRITERIA, max_depth=MAX_DEPTH)
    model.fit(X_train, y_train)

    print('8. Training selesai.')
    print('Kriteria:', model.criterion)
    print('Batas depth:', model.max_depth)
    print('Statistik pohon:', model.tree_stats())
    print('Struktur pohon (maksimal dua level ditampilkan):')
    model.print_tree(FITUR, max_levels=2)
    # Ubah max_levels=None untuk menampilkan seluruh struktur.

    if not model.tree['is_leaf']:
        print('Root:', FITUR[model.tree['feature']], '<=', model.tree['threshold'])
        print('Gain root:', model.tree['gain'])
    print('________________________________________________\n')

    # -------------------------------------------------------------------------------------------------
    # 9. Memeriksa hasil training dan prediksi input buatan.
    # Accuracy training = jumlah prediksi training benar / jumlah training.
    # Ini hanya sanity check implementasi, bukan evaluasi generalisasi.
    # Jangan memilih hyperparameter berdasarkan accuracy training tertinggi.

    pred_train = model.predict(X_train)
    accuracy_train = np.mean(pred_train == y_train) * 100

    print('9. Lima hasil prediksi training:')
    print(pd.DataFrame({'Aktual': y_train[:5], 'Prediksi': pred_train[:5]}))
    print(f'Accuracy TRAINING (bukan testing): {accuracy_train:.2f}%')

    print('Prediksi input buatan:', model.predict(sampel_baru.reshape(1, -1)))
    print('Jalur input buatan:')
    for langkah in model.trace(sampel_baru, FITUR):
        print(langkah)

    # X_test dan y_test belum diprediksi atau dievaluasi pada materi ini.
    # Simpan untuk evaluasi final setelah pemilihan konfigurasi selesai.
    print('Testing akhir belum digunakan.')
    print('________________________________________________\n')

# -----------------------------------------------------------------------------------------------------
# 10. Menguji kondisi penghentian (stopping criteria) secara sederhana.
# - max_depth=0: hanya root menjadi leaf, prediksi mayoritas.
# - node murni : tidak perlu split lagi.
# - fitur konstan: tidak ada threshold yang valid.
# - pola tanpa gain positif: tree latihan berhenti.
# Pengujian ini memastikan recursion dan base case berjalan benar.

model_tanpa_split = DecisionTree(max_depth=0).fit(X, y)
model_murni = DecisionTree().fit(X, np.zeros(len(X), dtype=int))
model_konstan = DecisionTree().fit(np.ones((4, 1)), np.array([0, 1, 0, 1]))

print('10. Stopping criteria:')
print('Depth 0:', model_tanpa_split.tree['reason'], model_tanpa_split.tree_stats())
print('Murni:', model_murni.tree['reason'], model_murni.tree_stats())
print('Konstan:', model_konstan.tree['reason'], model_konstan.tree_stats())

if MAX_DEPTH is None or MAX_DEPTH >= 1:
    assert np.array_equal(model_kecil.predict(X), y)
assert model_tanpa_split.tree['is_leaf']
assert model_murni.tree['is_leaf']
assert model_konstan.tree['is_leaf']
print('Pemeriksaan dasar: OK.')
print('________________________________________________\n')

# -----------------------------------------------------------------------------------------------------
# LATIHAN MANDIRI - PERTEMUAN 9
# Saran waktu: 75 menit. Setelah membaca contoh, tutup file dan tulis ulang
# fungsi inti dari file kosong agar siap menghadapi live coding LKS.
#
# 1. Buat fungsi gini, entropy dan kelas_mayoritas tanpa Scikit-learn.
#    Hitung pada y=[0,0,0,1,1].
# 2. Buat class DecisionTree dengan constructor criterion dan max_depth.
#    Jelaskan peran self dan self.tree.
# 3. Buat fungsi _best_split. Cari best split lima sampel untuk Gini dan Entropy.
# 4. Buat fungsi rekursif _grow_tree dengan base case node murni, max_depth,
#    dan tidak ada split dengan gain positif. Latih pada X_demo/y_demo.
# 5. Buat predict() dan prediksikan data buatan dengan DO 3.5 dan DO 7.5.
# 6. Tampilkan jalur prediksi X_demo nilai 3.5 dan 5.5. Jelaskan setiap kondisi.
# 7. Bandingkan struktur pohon dengan max_depth=0, 1 dan 2 pada X_demo.
#    Ini demonstrasi mekanisme depth, bukan pemilihan model terbaik.
# 8. Latih model dengan seluruh training kualitas air. Tampilkan root,
#    jumlah node, jumlah leaf dan depth aktual. Jangan gunakan data testing.
# 9. Uji apakah model menolak prediksi sebelum fit, jumlah fitur salah,
#    label bukan 0/1, dan fitur mengandung NaN.
# 10. Jelaskan mengapa accuracy training tinggi tidak menjamin accuracy
#     testing tinggi dan apa peran validation.
#
# BONUS: periksa bahwa jumlah sampel parent = kiri + kanan untuk semua node.
# Pada materi ini fokus membuat algoritma benar, bukan mencari skor tertinggi.
# Ubah TAMPILKAN_JAWABAN=True untuk melihat contoh solusi.

if TAMPILKAN_JAWABAN:
    print('\n========== JAWABAN LATIHAN PERTEMUAN 9 ==========')

    # 1. Fungsi matematika pada bagian 2; Gini=0.48, H=0.97095.
    print('1. Gini:', gini(y), '| Entropy:', entropy(y),
          '| Mayoritas:', kelas_mayoritas(y))

    # 2. Constructor menyimpan konfigurasi; self.tree belum terisi sebelum fit.
    kosong = DecisionTree(criterion='entropy', max_depth=2)
    print('2. criterion:', kosong.criterion, '| max_depth:', kosong.max_depth,
          '| tree sebelum fit:', kosong.tree)

    # 3. Bandingkan split terbaik masing-masing kriteria pada lima sampel.
    for c in ['gini', 'entropy']:
        m = DecisionTree(criterion=c)
        best = m._best_split(X, y)
        print('3.', c, '| fitur:', FITUR[best['feature']],
              '| threshold:', best['threshold'], '| gain:', best['gain'])

    # 4. fit() memanggil recursion. Contoh memerlukan dua level.
    m_rekursif = DecisionTree(criterion='gini', max_depth=3).fit(X_demo, y_demo)
    print('4. Struktur rekursif:')
    m_rekursif.print_tree(['Nilai'])
    print('Statistik:', m_rekursif.tree_stats())

    # 5. Dua sampel buatan, 4 fitur dengan urutan fitur konsisten.
    m = DecisionTree(max_depth=2).fit(X, y)
    x_baru = np.array([[7.5, 27, 3.5, 40], [7.5, 27, 7.5, 40]])
    pred = m.predict(x_baru)
    print('5. Prediksi:', pred)  # [0 1]

    # 6. Jalur: nilai 3.5 ke kelas 1 dan nilai 5.5 ke kelas 0.
    for nilai in [3.5, 5.5]:
        print('6. Nilai:', nilai)
        for langkah in m_rekursif.trace([nilai], ['Nilai']):
            print('   ', langkah)

    # 7. Depth adalah jumlah edge dari root, bukan jumlah node.
    for depth in [0, 1, 2]:
        m = DecisionTree(max_depth=depth).fit(X_demo, y_demo)
        print('7. Batas depth:', depth, '| statistik:', m.tree_stats())
        m.print_tree(['Nilai'])
    print('Depth lebih besar memungkinkan lebih banyak split, tetapi bukan jaminan generalisasi.')

    # 8. Gunakan hasil dari training bagian 8 (tidak memilih parameter dari test).
    if DATASET_PENUH:
        print('8. Statistik:', model.tree_stats())
        model.print_tree(FITUR, max_levels=1)
    else:
        print('8. Aktifkan DATASET_PENUH untuk latihan CSV.')

    # 9. Contoh pengujian input tidak sah.
    # Gunakan try-except untuk memastikan model menolak input yang salah.
    def uji_error(nama, fungsi, error):
        try:
            fungsi()
        except error as e:
            print(nama, '-> OK:', e)
        else:
            raise AssertionError(nama + ' seharusnya gagal.')

    print('9. Uji validasi:')
    uji_error('Belum fit', lambda: DecisionTree().predict([[1, 2]]), RuntimeError)
    uji_error('Jumlah fitur salah', lambda: model_kecil.predict([[1, 2]]), ValueError)
    uji_error('Label salah', lambda: DecisionTree().fit(X, [0, 0, 2, 1, 1]), ValueError)
    uji_error('Data NaN', lambda: DecisionTree().fit([[np.nan], [1]], [0, 1]), ValueError)

    # 10. Overfitting = model terlalu menyesuaikan data training sehingga
    # performa pada data yang belum dilihat bisa buruk.
    print('10. Training mengukur kecocokan terhadap data yang dipelajari.')
    print('Validation dipakai memilih konfigurasi; testing untuk evaluasi akhir.')

    # BONUS. Audit jumlah sampel dan depth semua node secara rekursif.
    def audit_node(node):
        assert node['samples'] == sum(node['counts'].values())

        if node['is_leaf']:
            return True

        kiri, kanan = node['left'], node['right']
        assert node['samples'] == kiri['samples'] + kanan['samples']
        assert kiri['samples'] > 0 and kanan['samples'] > 0
        assert kiri['depth'] == kanan['depth'] == node['depth'] + 1
        return audit_node(kiri) and audit_node(kanan)

    print('BONUS. Audit model demo:', audit_node(model_demo.tree))
    if DATASET_PENUH:
        print('Audit model kualitas air:', audit_node(model.tree))

# Pertemuan 10: optimasi Decision Tree.
# Gini vs Entropy, max_depth, min_samples_split, min_samples_leaf,
# pre-pruning, post-pruning, dan pemilihan parameter menggunakan validation.
