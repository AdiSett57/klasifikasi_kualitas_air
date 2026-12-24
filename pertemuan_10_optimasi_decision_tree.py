# Pertemuan 10 - Optimasi Decision Tree from Scratch
# LKS AI Jatim 2026: Machine Learning (40% bobot lomba).
#
# Tujuan: mengendalikan overfitting, menguji hyperparameter, melakukan
# pre-pruning dan post-pruning, serta memilih model berdasarkan validation.
# Seluruh algoritma menggunakan NumPy dan Pandas, tanpa Scikit-learn.
#
# Letakkan dataset_water_quality.csv pada folder yang sama dengan file ini.
# Jalankan dari terminal folder tersebut:
# python pertemuan_10_optimasi_decision_tree.py
#
# Materi ini berdiri sendiri (tidak perlu mengimpor file pertemuan 9).
# Kode model dapat diimpor oleh file pertemuan berikutnya tanpa menjalankan
# eksperimen otomatis karena menggunakan if __name__ == '__main__'.

import numpy as np
import pandas as pd

CSV_PATH = 'dataset_water_quality.csv'
FITUR = ['pH', 'Suhu', 'DO', 'Kekeruhan']
TARGET = 'Target'
SEED = 42
SEED_VALIDATION = 43
TEST_RATIO = 0.20       # contoh, ikuti rasio dari juri
VAL_RATIO = 0.20        # 20% dari training, BUKAN 20% seluruh dataset
EPS = 1e-12

# Pilihan metrik: 'f1' = F1 kelas 1, 'f1_macro' = rata-rata F1 kelas 0 dan 1,
# 'accuracy' = proporsi prediksi benar. F1 kelas 1 dipilih sebagai contoh
# karena kelas 1 adalah minoritas pada dataset ini; ikuti metrik juri jika ada.
METRIK_OPTIMASI = 'f1'
TAMPILKAN_JAWABAN = False
SIMPAN_HASIL_GRID = False  # True: ekspor hasil eksperimen ke CSV baru

# Grid search: 2 x 4 x 2 x 3 = 48 konfigurasi.
GRID_CRITERION = ['gini', 'entropy']
GRID_DEPTH = [2, 4, 6, 8]
GRID_MIN_SPLIT = [2, 10]
GRID_MIN_LEAF = [1, 5, 10]

# -----------------------------------------------------------------------------------------------------
# 1. Hyperparameter dan overfitting
#
# Hyperparameter adalah konfigurasi yang kita tentukan sebelum training.
# Berbeda dengan feature dan threshold yang dipelajari model saat fit().
#
# criterion:
#   'gini'    = Gini Impurity
#   'entropy' = Entropy / Information Gain
# max_depth:
#   Kedalaman maksimum dari root (root = depth 0). None = tanpa batas.
# min_samples_split:
#   Minimal jumlah sampel pada sebuah parent agar boleh mencoba split.
# min_samples_leaf:
#   Minimal jumlah sampel di SETIAP anak hasil split.
# min_gain:
#   Minimal penurunan impurity. Split diterima jika gain > min_gain.
#
# Contoh: parent berisi 10 sampel, min_samples_split=10, min_samples_leaf=3.
# Split 2/8 tidak valid, tetapi 4/6 valid. Parent boleh mencoba split,
# namun tidak semua threshold memenuhi syarat jumlah sampel leaf.
#
# Pre-pruning  = membatasi pertumbuhan saat building tree.
# Post-pruning = melatih tree dulu, kemudian mempertimbangkan pemangkasan.
#
# Overfitting: sangat cocok pada training tetapi buruk pada data baru.
# Underfitting: terlalu sederhana sehingga tidak menangkap pola.
# Kita menilai konfigurasi lewat validation, bukan accuracy training tertinggi.

# -----------------------------------------------------------------------------------------------------
# 2. Impurity dan optimasi pencarian Best Split
#
# Pertemuan 9 menghitung impurity ulang untuk setiap threshold dengan mask.
# Di sini kita membuat versi lebih cepat, khusus klasifikasi biner 0/1:
#   a. Urutkan setiap fitur dan label dengan index sorting yang sama.
#   b. np.cumsum(label) menghitung jumlah label 1 kumulatif.
#   c. Dari jumlah sampel dan jumlah label 1, hitung jumlah label 0.
#   d. Evaluasi SEMUA celah berbeda sekaligus menggunakan operasi vektor.
#
# Contoh nilai terurut: [2, 4, 5, 8], label: [0, 1, 1, 0].
# Cumulative label 1: [0, 1, 2, 2].
# Pada split setelah posisi kedua: kiri [0,1], kanan [1,0].
# Threshold = (4+5)/2 = 4.5.
#
# Rumus tidak berubah:
# Gini    = 1 - (p0**2 + p1**2)
# Entropy = -(p0*log2(p0) + p1*log2(p1))
# Weighted impurity = (n_left * I_left + n_right * I_right) / n_parent
# Gain = I_parent - weighted impurity.

def impurity_dari_jumlah(n0, n1, criterion):
    total = np.asarray(n0) + np.asarray(n1)

    if criterion not in ('gini', 'entropy'):
        raise ValueError('Kriteria tidak dikenal.')

    # where menjaga pembagian aman jika total=0.
    p1 = np.divide(n1, total, out=np.zeros_like(total, dtype=float), where=total > 0)
    p0 = np.divide(n0, total, out=np.zeros_like(total, dtype=float), where=total > 0)

    if criterion == 'gini':
        return np.where(total > 0, 1 - p0**2 - p1**2, 0.0)

    # Konvensi matematika: 0*log2(0)=0; jangan menghitung log2 pada p=0.
    log0 = np.zeros_like(p0)
    log1 = np.zeros_like(p1)
    np.log2(p0, out=log0, where=p0 > 0)
    np.log2(p1, out=log1, where=p1 > 0)
    return -(p0*log0 + p1*log1)


def impurity(label, criterion):
    n1 = int(np.sum(label))
    return float(impurity_dari_jumlah(len(label)-n1, n1, criterion))


def best_split(X, y, criterion, min_samples_leaf=1):
    n = len(y)
    if n < 2 * min_samples_leaf:
        return None

    parent = impurity(y, criterion)
    total_1 = np.sum(y)
    best = None

    for j in range(X.shape[1]):
        # Sorting stabil: jika ada nilai sama, urutan relatif dipertahankan.
        urutan = np.argsort(X[:, j], kind='stable')
        x_urut = X[urutan, j]
        y_urut = y[urutan]

        # Kandidat split setelah index 0 sampai n-2.
        # Jumlah kiri 1..n-1; jumlah kanan n-1..1.
        n_left = np.arange(1, n)
        n_right = n - n_left

        # Threshold hanya boleh di antara nilai fitur yang BERBEDA.
        # Min samples leaf diperiksa sebelum menilai gain.
        valid = ((x_urut[:-1] < x_urut[1:]) &
                 (n_left >= min_samples_leaf) &
                 (n_right >= min_samples_leaf))

        if not valid.any():
            continue

        # Cumcount label 1: jumlah label 1 di kiri untuk tiap kandidat.
        left_1 = np.cumsum(y_urut)[:-1]
        right_1 = total_1 - left_1
        left_0 = n_left - left_1
        right_0 = n_right - right_1

        i_left = impurity_dari_jumlah(left_0, left_1, criterion)
        i_right = impurity_dari_jumlah(right_0, right_1, criterion)
        gain = parent - (n_left*i_left + n_right*i_right) / n

        # Abaikan kandidat invalid. Ambil urutan pertama jika gain seri.
        gain = np.where(valid, gain, -np.inf)
        tertinggi = np.max(gain)
        k = int(np.flatnonzero(gain >= tertinggi - EPS)[0])

        # Midpoint antara dua nilai yang berdekatan.
        threshold = x_urut[k] + (x_urut[k+1] - x_urut[k]) / 2
        kandidat = {
            'feature': j,
            'threshold': float(threshold),
            'gain': float(gain[k])
        }

        if best is None or kandidat['gain'] > best['gain'] + EPS:
            best = kandidat

    return best


# Catatan: cara ini setara dengan menghitung setiap partisi yang valid
# menggunakan mask, tetapi tidak mengulang penghitungan jumlah kelas untuk
# setiap threshold. Ini membuat grid search lebih praktis untuk lomba.
# Jangan mengubah arti kriteria split; optimasi hanya cara menghitungnya.

# -----------------------------------------------------------------------------------------------------
# 3. Decision Tree dengan Pre-Pruning
# Struktur dictionary node masih sama dengan pertemuan 9.
# Tambahan: min_samples_split, min_samples_leaf, min_gain.
# Model ini fokus pada klasifikasi numerik biner, sesuai studi kasus.

class DecisionTree:
    def __init__(self, criterion='gini', max_depth=None, min_samples_split=2,
                 min_samples_leaf=1, min_gain=0.0):
        if criterion not in ('gini', 'entropy'):
            raise ValueError("criterion harus 'gini' atau 'entropy'.")

        if max_depth is not None and (
            not isinstance(max_depth, (int, np.integer)) or max_depth < 0
        ):
            raise ValueError('max_depth harus integer nonnegatif atau None.')

        if not isinstance(min_samples_split, (int, np.integer)) or min_samples_split < 2:
            raise ValueError('min_samples_split minimal 2.')

        if not isinstance(min_samples_leaf, (int, np.integer)) or min_samples_leaf < 1:
            raise ValueError('min_samples_leaf minimal 1.')

        if not np.isfinite(min_gain) or min_gain < 0:
            raise ValueError('min_gain harus finite dan nonnegatif.')

        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_gain = min_gain
        self.tree = None
        self.n_features = None

    def _grow_tree(self, X, y, depth):
        n = len(y)
        n1 = int(np.sum(y))
        n0 = n - n1
        i = impurity(y, self.criterion)

        node = {
            'is_leaf': True,
            'prediction': int(n1 > n0),  # seri -> label 0
            'samples': n,
            'counts': {0: n0, 1: n1},
            'depth': depth,
            'impurity': i
        }

        # STOPPING CRITERIA / PRE-PRUNING
        if n0 == 0 or n1 == 0:
            node['reason'] = 'pure'
            return node

        if self.max_depth is not None and depth >= self.max_depth:
            node['reason'] = 'max_depth'
            return node

        if n < self.min_samples_split:
            node['reason'] = 'min_samples_split'
            return node

        # Dua anak masing-masing perlu memenuhi min_samples_leaf.
        if n < 2 * self.min_samples_leaf:
            node['reason'] = 'min_samples_leaf'
            return node

        best = best_split(X, y, self.criterion, self.min_samples_leaf)
        if best is None or best['gain'] <= self.min_gain + EPS:
            node['reason'] = 'no_valid_gain'
            return node

        # Rekursi: hanya subset data milik anak yang diteruskan.
        j, t = best['feature'], best['threshold']
        mask = X[:, j] <= t
        node.update(best)
        node['is_leaf'] = False
        node['left'] = self._grow_tree(X[mask], y[mask], depth+1)
        node['right'] = self._grow_tree(X[~mask], y[~mask], depth+1)
        return node

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y):
            raise ValueError('X harus 2D, y 1D, jumlah baris sama.')
        if len(y) == 0 or X.shape[1] == 0:
            raise ValueError('Training tidak boleh kosong.')
        if not np.isfinite(X).all() or not np.isin(y, [0, 1]).all():
            raise ValueError('Bersihkan X; label harus 0 atau 1.')

        self.tree = self._grow_tree(X, y.astype(int), depth=0)
        self.n_features = X.shape[1]
        return self

    def _predict_one(self, sampel, node):
        if node['is_leaf']:
            return node['prediction']
        if sampel[node['feature']] <= node['threshold']:
            return self._predict_one(sampel, node['left'])
        return self._predict_one(sampel, node['right'])

    def predict(self, X):
        if self.tree is None:
            raise RuntimeError('Jalankan fit() dahulu.')

        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features or not np.isfinite(X).all():
            raise ValueError('Input prediksi harus numerik finite dengan jumlah fitur sesuai.')

        return np.array([self._predict_one(row, self.tree) for row in X], dtype=int)

    def tree_stats(self):
        if self.tree is None:
            raise RuntimeError('Model belum dilatih.')

        def hitung(node):
            if node['is_leaf']:
                return 1, 1, node['depth']
            n_l, l_l, d_l = hitung(node['left'])
            n_r, l_r, d_r = hitung(node['right'])
            return 1+n_l+n_r, l_l+l_r, max(d_l, d_r)

        n, leaf, depth = hitung(self.tree)
        return {'nodes': n, 'leaves': leaf, 'depth': depth}

    def print_tree(self, feature_names=None, max_levels=2):
        if self.tree is None:
            raise RuntimeError('Model belum dilatih.')
        if feature_names is None:
            feature_names = [f'X[{j}]' for j in range(self.n_features)]

        def tampil(node, prefix='', nama='ROOT'):
            if node['is_leaf']:
                print(f'{prefix}{nama}: Leaf {node["prediction"]} '
                      f'(n={node["samples"]}, {node["reason"]})')
                return

            if max_levels is not None and node['depth'] >= max_levels:
                print(f'{prefix}{nama}: ... (n={node["samples"]})')
                return

            fitur = feature_names[node['feature']]
            print(f'{prefix}{nama}: {fitur} <= {node["threshold"]:.6g}? '
                  f'(n={node["samples"]}, gain={node["gain"]:.4f})')
            tampil(node['left'], prefix+'    ', 'Ya')
            tampil(node['right'], prefix+'    ', 'Tidak')

        tampil(self.tree)


# -----------------------------------------------------------------------------------------------------
# 4. Metrik minimum yang dibutuhkan untuk optimasi
# Confusion matrix untuk target positif=1:
#
#                  Prediksi 0     Prediksi 1
# Aktual 0             TN            FP
# Aktual 1             FN            TP
#
# accuracy  = (TP + TN) / total
# precision = TP / (TP + FP)
# recall    = TP / (TP + FN)
# F1        = 2 * precision * recall / (precision + recall)
#           = 2TP / (2TP + FP + FN)
#
# F1_macro = (F1 kelas 0 + F1 kelas 1) / 2.
# Jika pembagi 0, gunakan konvensi 0 untuk metrik tersebut.
# Seluruh pembahasan evaluasi yang lebih lengkap ada di pertemuan 11.

def safe_div(a, b):
    return float(a/b) if b else 0.0


def metrics(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if (y_true.ndim != 1 or y_pred.shape != y_true.shape or len(y_true) == 0
            or not np.isin(y_true, [0, 1]).all() or not np.isin(y_pred, [0, 1]).all()):
        raise ValueError('Label aktual/prediksi harus array biner nonkosong dengan ukuran sama.')

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    f1 = safe_div(2*tp, 2*tp+fp+fn)
    f1_0 = safe_div(2*tn, 2*tn+fn+fp)

    return {
        'accuracy': safe_div(tp+tn, len(y_true)),
        'precision': safe_div(tp, tp+fp),
        'recall': safe_div(tp, tp+fn),
        'f1': f1,
        'f1_macro': (f1_0+f1)/2,
        'TP': tp, 'TN': tn, 'FP': fp, 'FN': fn
    }


def nilai_model(model, X, y, metric):
    return metrics(y, model.predict(X))[metric]


# -----------------------------------------------------------------------------------------------------
# 5. Post-Pruning berbasis validation
#
# Reduced-error pruning klasik:
#   - Latih tree.
#   - Kunjungi node internal dari bawah ke atas (post-order).
#   - Coba ganti subtree dengan leaf berisi kelas mayoritas TRAINING node itu.
#   - Pertahankan pemangkasan jika accuracy validation tidak menurun.
#
# Pada latihan ini kita juga mendukung metrik F1 / F1 macro. Karena F1 tidak
# bersifat aditif antar cabang, keputusan menggunakan F1 SELURUH validation,
# bukan hanya F1 subset node. Jika skor seri, pilih tree yang lebih sederhana.
#
# Node tanpa sampel validation tidak dipangkas dalam implementasi ini
# (tidak ada bukti validasi pada cabang tersebut).
# Pemangkasan adalah greedy, bukan jaminan optimum global.
#
# PENTING: model dimodifikasi langsung. Latih model terpisah jika ingin
# membandingkan tree sebelum dan setelah post-pruning.

def post_prune(model, X_val, y_val, metric='f1'):
    if metric not in ('accuracy', 'f1', 'f1_macro'):
        raise ValueError('Metrik pruning tidak dikenal.')

    # Validasi awal melalui predict() dan metrics().
    X_val = np.asarray(X_val, dtype=float)
    y_val = np.asarray(y_val)
    skor_awal = nilai_model(model, X_val, y_val, metric)
    skor = skor_awal
    history = []

    def kunjungi(node, X_node_val):
        nonlocal skor

        if node['is_leaf'] or len(X_node_val) == 0:
            return

        # Post-order: pertimbangkan anak dahulu, baru parent.
        mask = X_node_val[:, node['feature']] <= node['threshold']
        kunjungi(node['left'], X_node_val[mask])
        kunjungi(node['right'], X_node_val[~mask])

        # Backup node setelah anak selesai diproses. Salinan dictionary
        # cukup karena kita akan mengganti isi node, bukan mengubah backup.
        backup = node.copy()

        # Simulasi mengganti subtree dengan leaf.
        leaf = {k: node[k] for k in
                ['prediction', 'samples', 'counts', 'depth', 'impurity']}
        leaf['is_leaf'] = True
        leaf['reason'] = 'post_pruned'
        node.clear()
        node.update(leaf)

        # Hitung skor GLOBAL validation menggunakan tree sementara.
        skor_baru = nilai_model(model, X_val, y_val, metric)
        diterima = skor_baru >= skor - EPS

        history.append({
            'depth': backup['depth'],
            'training_samples': backup['samples'],
            'validation_samples': len(X_node_val),
            'score_before': skor,
            'score_after_candidate': skor_baru,
            'accepted': diterima
        })

        if diterima:
            skor = skor_baru
        else:
            # Rollback: kembalikan kondisi dan kedua anak.
            node.clear()
            node.update(backup)

    kunjungi(model.tree, X_val)
    return {
        'before': skor_awal,
        'after': skor,
        'attempted': len(history),
        'accepted': sum(row['accepted'] for row in history),
        'history': history
    }


# -----------------------------------------------------------------------------------------------------
# 6. Pembagian data: training, validation, testing
# Pertemuan 6-9: 750 -> 600 development/training + 150 testing.
# Untuk tuning, split lagi 600 menjadi 480 fit dan 120 validation.
# Perbandingan keseluruhan: 64% fit, 16% validation, 20% testing.
#
# FIT        : membangun seluruh kandidat model.
# VALIDATION : membandingkan parameter dan mempertimbangkan pruning.
# TEST       : evaluasi akhir setelah model dikunci, pada pertemuan 11.
#
# Jangan memanggil model.predict(X_test) dalam materi ini.
# Jika preprocessing perlu dipelajari, fit median/encoding/scaling dari
# bagian fit saja, lalu terapkan parameter yang sama pada validation/test.
# CSV kualitas air sudah bersih, numerik; tidak diperlukan scaling.

def stratified_split(dataframe, test_ratio, seed):
    if not 0 < test_ratio < 1:
        raise ValueError('Rasio split harus antara 0 dan 1.')

    rng = np.random.default_rng(seed)
    posisi_train, posisi_test = [], []
    label = dataframe[TARGET].to_numpy()

    for k in np.unique(label):
        posisi = rng.permutation(np.flatnonzero(label == k))
        if len(posisi) < 2:
            raise ValueError('Kelas terlalu sedikit untuk stratifikasi.')
        n_test = max(1, min(int(round(len(posisi)*test_ratio)), len(posisi)-1))
        posisi_test.extend(posisi[:n_test])
        posisi_train.extend(posisi[n_test:])

    return (dataframe.iloc[rng.permutation(posisi_train)].copy(),
            dataframe.iloc[rng.permutation(posisi_test)].copy())


def load_split_data():
    try:
        df = pd.read_csv(CSV_PATH)
    except FileNotFoundError:
        raise SystemExit('CSV tidak ditemukan. Jalankan Python dari folder dataset.')

    df = df[FITUR + [TARGET]].copy()
    if not np.isfinite(df.to_numpy(dtype=float)).all():
        raise ValueError('Lakukan preprocessing seperti pertemuan 6.')
    if set(df[TARGET].unique()) != {0, 1}:
        raise ValueError('Data harus mengandung kelas 0 dan 1.')

    df = df.drop_duplicates().reset_index(drop=True)
    df[TARGET] = df[TARGET].astype(int)
    development, test = stratified_split(df, TEST_RATIO, SEED)
    fit, val = stratified_split(development, VAL_RATIO, SEED_VALIDATION)

    assert not len(fit.index.intersection(val.index))
    assert not len(fit.index.intersection(test.index))
    assert not len(val.index.intersection(test.index))
    assert len(fit)+len(val)+len(test) == len(df)

    return fit, val, test


# -----------------------------------------------------------------------------------------------------
# 7. Grid Search from Scratch
# Grid search = mencoba semua kombinasi nilai hyperparameter yang ditentukan.
# Tidak perlu library tuning eksternal.
#
# 2 kriteria x 4 kedalaman x 2 min split x 3 min leaf = 48 konfigurasi.
# Setiap model dipelajari dari X_fit dan y_fit yang sama; dinilai pada
# X_val dan y_val yang sama agar perbandingan adil.
#
# Ranking:
#   1. skor validation tertinggi (metrik terpilih)
#   2. jika skor seri, jumlah node lebih sedikit
#   3. jika masih seri, accuracy validation lebih tinggi
#   4. jika masih seri, depth aktual lebih kecil
#
# Grid ini hanya ruang eksperimen, bukan jaminan konfigurasi optimal global.

def ringkasan_model(model, X_fit, y_fit, X_val, y_val, metric):
    m_fit = metrics(y_fit, model.predict(X_fit))
    m_val = metrics(y_val, model.predict(X_val))
    stat = model.tree_stats()

    return {
        'criterion': model.criterion,
        'max_depth': str(model.max_depth),
        'min_split': model.min_samples_split,
        'min_leaf': model.min_samples_leaf,
        'fit_score': m_fit[metric],
        'val_score': m_val[metric],
        'fit_accuracy': m_fit['accuracy'],
        'val_accuracy': m_val['accuracy'],
        'val_f1': m_val['f1'],
        'val_f1_macro': m_val['f1_macro'],
        'gap': m_fit[metric] - m_val[metric],
        'nodes': stat['nodes'],
        'leaves': stat['leaves'],
        'depth_actual': stat['depth']
    }


def ranking(row):
    # Pembulatan hanya untuk tie-breaking numerik, bukan untuk perhitungan model.
    return (round(row['val_score'], 12), -row['nodes'],
            round(row['val_accuracy'], 12), -row['depth_actual'])


def grid_search(X_fit, y_fit, X_val, y_val, metric):
    hasil = []
    best_model = None
    best_row = None

    # Nested for: mudah ditulis ulang saat offline tanpa itertools.
    for criterion in GRID_CRITERION:
        for max_depth in GRID_DEPTH:
            for min_split in GRID_MIN_SPLIT:
                for min_leaf in GRID_MIN_LEAF:
                    model = DecisionTree(
                        criterion=criterion,
                        max_depth=max_depth,
                        min_samples_split=min_split,
                        min_samples_leaf=min_leaf
                    ).fit(X_fit, y_fit)

                    row = ringkasan_model(model, X_fit, y_fit, X_val, y_val, metric)
                    hasil.append(row)

                    if best_row is None or ranking(row) > ranking(best_row):
                        best_row = row
                        best_model = model

    tabel = pd.DataFrame(hasil)
    tabel = tabel.sort_values(
        ['val_score', 'nodes', 'val_accuracy', 'depth_actual'],
        ascending=[False, True, False, True]
    ).reset_index(drop=True)

    return best_model, best_row, tabel


def main():
    # Bagian utama eksperimen. Tidak menyentuh outcome pada test.
    fit, val, test = load_split_data()
    X_fit = fit[FITUR].to_numpy(dtype=float)
    y_fit = fit[TARGET].to_numpy(dtype=int)
    X_val = val[FITUR].to_numpy(dtype=float)
    y_val = val[TARGET].to_numpy(dtype=int)

    print('1. PEMBAGIAN DATA')
    for nama, subset in [('Fit', fit), ('Validation', val), ('Test (ditahan)', test)]:
        print(nama, '| jumlah:', len(subset),
              '| kelas:', subset[TARGET].value_counts().sort_index().to_dict())
    print('Metrik optimasi:', METRIK_OPTIMASI)
    print('________________________________________________\n')

    # 8. Baseline: tree yang tidak dibatasi kedalaman/min leaf eksplisit.
    # Masih memiliki stopping criteria dasar (murni dan gain positif).
    # Baseline memberi pembanding terhadap kompleksitas model setelah pruning.
    baseline = DecisionTree(criterion='gini').fit(X_fit, y_fit)
    row_baseline = ringkasan_model(baseline, X_fit, y_fit, X_val, y_val, METRIK_OPTIMASI)

    print('2. BASELINE SEBELUM PRUNING')
    print(pd.Series(row_baseline).to_string())
    print('Perhatikan gap fit-validation dan jumlah node.')
    print('________________________________________________\n')

    # 9. Pre-pruning via grid search.
    pre_model, row_pre, tabel_grid = grid_search(
        X_fit, y_fit, X_val, y_val, METRIK_OPTIMASI)

    kolom_grid = ['criterion', 'max_depth', 'min_split', 'min_leaf',
                  'fit_score', 'val_score', 'val_accuracy', 'nodes', 'depth_actual']
    print('3. GRID SEARCH:', len(tabel_grid), 'konfigurasi')
    print('10 konfigurasi terbaik berdasarkan validation:')
    print(tabel_grid[kolom_grid].head(10).round(4).to_string(index=False))
    print('\nKonfigurasi pre-pruning terpilih:')
    print(pd.Series(row_pre).to_string())
    print('________________________________________________\n')

    # 10. Post-pruning: latih ulang baseline yang sama lalu pangkas.
    # baseline asli tetap utuh sebagai pembanding.
    post_model = DecisionTree(criterion='gini').fit(X_fit, y_fit)

    sebelum = post_model.tree_stats()
    pruning = post_prune(post_model, X_val, y_val, METRIK_OPTIMASI)
    sesudah = post_model.tree_stats()
    row_post = ringkasan_model(post_model, X_fit, y_fit, X_val, y_val, METRIK_OPTIMASI)

    print('4. POST-PRUNING')
    print('Sebelum:', sebelum)
    print('Sesudah:', sesudah)
    print('Skor validation sebelum:', round(pruning['before'], 6))
    print('Skor validation sesudah:', round(pruning['after'], 6))
    print('Kandidat diuji:', pruning['attempted'], '| diterima:', pruning['accepted'])
    assert pruning['after'] >= pruning['before'] - EPS
    assert sesudah['nodes'] <= sebelum['nodes']
    print('________________________________________________\n')

    # 11. Bandingkan pendekatan, bukan hanya parameter.
    kandidat = [
        ('Baseline', baseline, row_baseline),
        ('Pre-pruning / grid', pre_model, row_pre),
        ('Post-pruning', post_model, row_post)
    ]

    tabel_band = pd.DataFrame([{'metode': nama, **row} for nama, _, row in kandidat])
    kolom_band = ['metode', 'criterion', 'fit_score', 'val_score',
                  'val_accuracy', 'val_f1', 'val_f1_macro',
                  'gap', 'nodes', 'leaves', 'depth_actual']

    print('5. PERBANDINGAN MODEL')
    print(tabel_band[kolom_band].round(4).to_string(index=False))

    nama_terbaik, model_terbaik, row_terbaik = max(
        kandidat, key=lambda item: ranking(item[2]))

    print('\nModel terpilih:', nama_terbaik)
    print(pd.Series(row_terbaik).to_string())
    print('Struktur model terpilih (maksimal 2 level):')
    model_terbaik.print_tree(FITUR, max_levels=2)

    # Model terpilih tetap merupakan tree yang fit pada 480 data. Tidak
    # melakukan refit otomatis pada 600: jika model dipangkas, pruning
    # bergantung pada validation. Simpan model/config dan prosedur ini;
    # pertemuan 11 akan mengevaluasi konfigurasi yang dikunci pada test.
    #
    # Skor validation sudah digunakan untuk grid/pruning/seleksi, sehingga
    # angka tersebut dapat optimistis. Tidak boleh dilaporkan sebagai
    # estimasi final generalisasi. Testing 150 data masih belum dievaluasi.
    print('TESTING AKHIR TETAP DITAHAN.')
    print('________________________________________________\n')

    if SIMPAN_HASIL_GRID:
        tabel_grid.to_csv('hasil_grid_decision_tree.csv', index=False)
        tabel_band.to_csv('perbandingan_pruning.csv', index=False)
        print('Hasil eksperimen tersimpan pada dua CSV baru.')

    return {
        'X_fit': X_fit, 'y_fit': y_fit, 'X_val': X_val, 'y_val': y_val,
        'test': test, 'baseline': baseline, 'pre_model': pre_model,
        'post_model': post_model, 'model_terbaik': model_terbaik,
        'nama_terbaik': nama_terbaik, 'row_terbaik': row_terbaik,
        'tabel_grid': tabel_grid, 'tabel_band': tabel_band, 'pruning': pruning
    }


# -----------------------------------------------------------------------------------------------------
# LATIHAN MANDIRI - PERTEMUAN 10
# Saran waktu: 90 menit tanpa internet. Tulis ulang bagian utama dari file kosong.
#
# 1. Jelaskan perbedaan hyperparameter dan parameter hasil training.
#    Berikan contoh max_depth dan threshold.
# 2. Parent memiliki 10 sampel, min_split=10, min_leaf=3.
#    Tentukan validitas split 2/8, 3/7, 4/6 dan 5/5.
# 3. Buat contoh X=[[1],[2],[3],[4],[5],[6]], y=[0,0,1,1,0,0].
#    Bandingkan tree max_depth=0, 1, 2 dan None. Amati jumlah node.
# 4. Tambahkan min_samples_split dan min_samples_leaf ke model pertemuan 9.
#    Uji pengaruhnya pada contoh nomor 3.
# 5. Pada kandidat [0,0,1,1] vs [0,1,0,1], jelaskan hubungan impurity dan
#    urutan fitur. Uji best split Gini/Entropy pada X=[1,2,3,4].
# 6. Hitung manual F1 untuk TP=6, FP=2, FN=4, TN=8.
#    Cocokkan dengan metrics().
# 7. Verifikasi 480 fit, 120 validation, 150 testing dan tidak overlap.
# 8. Jalankan 48 konfigurasi. Ambil 5 hasil teratas dan jelaskan ranking.
# 9. Lakukan post-pruning pada tree baseline lain. Pastikan skor validation
#    tidak turun, jumlah node tidak bertambah. Jelaskan rollback.
# 10. Bandingkan baseline, pre-pruning dan post-pruning. Pilih model
#     berdasarkan validation dan jelaskan risiko overfitting terhadap
#     validation. Mengapa testing wajib ditahan?
#
# BONUS: bandingkan optimasi F1 kelas 1 vs F1 macro (tanpa melihat test).
# Jangan mengklaim hasil terbaik pada dataset baru sebelum evaluasi final.
# Ubah TAMPILKAN_JAWABAN=True untuk menjalankan kunci jawaban.

def latihan(hasil):
    print('\n========== JAWABAN LATIHAN PERTEMUAN 10 ==========')

    print('1. Hyperparameter: max_depth ditetapkan sebelum fit.')
    print('   Parameter hasil training: fitur dan threshold dipelajari dari data.')

    print('2. Parent memenuhi min_split=10. Cek min_leaf=3:')
    for kiri, kanan in [(2, 8), (3, 7), (4, 6), (5, 5)]:
        print(kiri, kanan, '| valid:', kiri >= 3 and kanan >= 3)

    X_demo = np.arange(1, 7).reshape(-1, 1)
    y_demo = np.array([0, 0, 1, 1, 0, 0])

    print('3. Pengaruh max_depth:')
    for d in [0, 1, 2, None]:
        m = DecisionTree(max_depth=d).fit(X_demo, y_demo)
        print('Batas:', d, '| statistik:', m.tree_stats(),
              '| prediksi:', m.predict(X_demo))

    print('4. Pengaruh min split/min leaf:')
    for s, l in [(2, 1), (5, 1), (2, 3), (7, 1)]:
        m = DecisionTree(min_samples_split=s, min_samples_leaf=l).fit(X_demo, y_demo)
        print('split:', s, 'leaf:', l, '|', m.tree_stats())

    print('5. Kedua susunan label sama-sama Gini=0.5 dan Entropy=1.')
    # Namun distribusi label di cabang berbeda setelah fitur diurutkan.
    x = np.arange(1, 5).reshape(-1, 1)
    for label in [np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])]:
        for c in ['gini', 'entropy']:
            print('Label:', label, '|', c, '|', best_split(x, label, c))

    # TP=6, FP=2, FN=4, TN=8 (jumlah 20).
    aktual = np.array([1]*6+[0]*2+[1]*4+[0]*8)
    pred = np.array([1]*6+[1]*2+[0]*4+[0]*8)
    print('6. F1 manual:', 2*6/(2*6+2+4))
    print('Metrik:', metrics(aktual, pred))

    # Pemeriksaan integritas split.
    tr, va, te = load_split_data()
    print('7. Fit/validation/test:', len(tr), len(va), len(te))
    print('Overlap:', len(tr.index.intersection(va.index)),
          len(tr.index.intersection(te.index)), len(va.index.intersection(te.index)))

    print('8. Lima kandidat terbaik:')
    print(hasil['tabel_grid'].head(5).round(4).to_string(index=False))
    print('Ranking mengutamakan skor validation; seri -> node lebih sedikit.')

    # Ulangi post-pruning menggunakan model baru, bukan mengubah baseline.
    m = DecisionTree(criterion='gini').fit(hasil['X_fit'], hasil['y_fit'])
    sebelum = m.tree_stats()
    catatan = post_prune(m, hasil['X_val'], hasil['y_val'], METRIK_OPTIMASI)
    print('9. Sebelum:', sebelum, '| sesudah:', m.tree_stats())
    print('Skor:', catatan['before'], '->', catatan['after'])
    print('Rollback mengembalikan subtree bila pemangkasan menurunkan skor.')

    print('10. Perbandingan:\n', hasil['tabel_band'][
        ['metode', 'fit_score', 'val_score', 'nodes']].round(4).to_string(index=False))
    print('Model terpilih:', hasil['nama_terbaik'])
    print('Validation telah dipakai untuk memilih model, sehingga skornya mungkin optimistis.')
    print('Testing digunakan sekali setelah model dikunci untuk estimasi generalisasi.')

    # BONUS: pilih berdasarkan F1 macro, menjalankan ulang prosedur agar
    # post-pruning juga benar-benar menggunakan metrik baru.
    print('BONUS. Grid ulang dengan F1 macro (tanpa testing):')
    best, row, _ = grid_search(
        hasil['X_fit'], hasil['y_fit'], hasil['X_val'], hasil['y_val'], 'f1_macro')
    print(pd.Series(row).to_string())
    print('Bandingkan juga post-pruning dengan metric=f1_macro jika diperlukan.')


if __name__ == '__main__':
    hasil = main()
    if TAMPILKAN_JAWABAN:
        latihan(hasil)

# Pertemuan 11: Confusion Matrix, Accuracy, Precision, Recall, F1-Score,
# evaluasi model terpilih pada test yang telah ditahan, dan interpretasi.
