# Pertemuan 8 - Konsep dan Matematika Decision Tree
# LKS AI Jatim 2026, tahap Machine Learning (40% bobot lomba).
#
# Tujuan: memahami cara Decision Tree memilih fitur dan threshold dari data.
# Sebelum membangun tree rekursif (pertemuan 9), siswa harus bisa menghitung
# impurity, weighted impurity dan gain secara manual maupun dengan NumPy.
#
# Library yang digunakan: NumPy dan Pandas. Tidak menggunakan Scikit-learn.
# Jalankan file dari folder yang berisi dataset_water_quality.csv.
# Jika ingin belajar dengan lima sampel saja, set DATASET_PENUH = False.
#
# Catatan: threshold hanyalah kondisi model pada dataset latihan, bukan
# standar resmi kelayakan air. Arti label 0/1 harus mengikuti soal juri.

import numpy as np
import pandas as pd

CSV_PATH = 'dataset_water_quality.csv'
FITUR = ['pH', 'Suhu', 'DO', 'Kekeruhan']
TARGET = 'Target'
TEST_RATIO = 0.20            # contoh; rasio lomba ditentukan juri
SEED = 42
DATASET_PENUH = True         # True: cari root pada 600 sampel training
TAMPILKAN_JAWABAN = False   # True: jalankan kunci jawaban latihan
EPS = 1e-12                  # toleransi bagi selisih floating-point yang sangat kecil

# Lima sampel asli yang dipakai sejak pertemuan 1.
# Baris = sampel, kolom = [pH, Suhu, DO, Kekeruhan, Target].
data = np.array([
    [7.00, 23.4, 6.15, 16.6, 0],
    [9.30, 33.3, 5.83, 73.7, 0],
    [8.43, 29.5, 2.21, 56.8, 0],
    [8.96, 28.4, 6.27, 40.1, 1],
    [8.33, 31.5, 8.12, 40.4, 1]
], dtype=float)

X = data[:, :-1]
y = data[:, -1].astype(int)
print('Dataset latihan:')
print(pd.DataFrame(data, columns=FITUR + [TARGET]))
print('Feature X:', X.shape, '| Target y:', y)
print('________________________________________________\n')

# -----------------------------------------------------------------------------------------------------
# 1. Struktur Decision Tree
#
#                Root / akar
#                (DO <= t?)
#                /        \
#          Ya / True      Tidak / False
#           Node kiri       Node kanan
#           /    \               |
#          ...   ...        Leaf / prediksi
#
# Root node    : node awal berisi seluruh data training.
# Internal node: node yang mempunyai kondisi pemisahan (split).
# Leaf node    : node tanpa percabangan lagi; berisi prediksi kelas.
# Feature      : kolom yang diuji, misalnya DO.
# Threshold    : batas angka yang memisahkan dua cabang.
# Depth        : jarak node dari root; root dianggap depth=0.
#
# Pada materi ini kita fokus pada binary split fitur numerik: x <= t dan x > t.
# Pendekatan ini mirip CART untuk Gini; Entropy juga bisa dipakai sebagai
# kriteria pada tree biner. Ini bukan implementasi ID3 yang asli.
# Tree belajar dari data, bukan sekadar membuat if-else dengan batas tetap.

# Kandidat threshold contoh (belum tentu yang terbaik).
mask = X[:, 2] <= 6  # index 2 = DO
print('1. Membagi data berdasarkan DO <= 6')
print('Label node kiri (DO <= 6):', y[mask])   # [0 0]
print('Label node kanan (DO > 6):', y[~mask])  # [0 1 1]
print('Jumlah kiri/kanan:', mask.sum(), (~mask).sum())
print('________________________________________________\n')

# -----------------------------------------------------------------------------------------------------
# 2. Distribusi kelas dan impurity
# Impurity = ukuran campuran kelas pada suatu node.
# Semakin murni node, semakin mudah menentukan prediksi mayoritasnya.
# Probabilitas (proporsi) kelas k:
#    p_k = jumlah kelas k / jumlah sampel pada node
# Contoh y=[0,0,0,1,1]: p0=3/5=0.6, p1=2/5=0.4.
# Node [0,0,0,0] murni; node [0,1,0,1] seimbang.

def distribusi(label):
    kelas, jumlah = np.unique(label, return_counts=True)
    return {int(k): int(n) for k, n in zip(kelas, jumlah)}


def kelas_mayoritas(label):
    # Leaf memakai kelas terbanyak. np.unique mengurutkan kelas; argmax
    # mengambil kemunculan pertama jika seri, sehingga kelas terkecil menang.
    if len(label) == 0:
        raise ValueError('Node kosong tidak mempunyai kelas mayoritas.')
    kelas, jumlah = np.unique(label, return_counts=True)
    return int(kelas[np.argmax(jumlah)])


def proporsi_kelas(label):
    # Mengambil hanya kelas yang benar-benar muncul, tidak menghitung log2(0).
    if len(label) == 0:
        return np.array([], dtype=float)
    _, jumlah = np.unique(label, return_counts=True)
    return jumlah / len(label)


print('2. Distribusi dan proporsi kelas:', distribusi(y))
print('Proporsi kelas:', proporsi_kelas(y))
print('Kelas mayoritas:', kelas_mayoritas(y))
print('________________________________________________\n')

# -----------------------------------------------------------------------------------------------------
# 3. Gini Impurity
# Rumus:
#    Gini(S) = 1 - sum(p_k ** 2)
#
# Perhitungan manual untuk y=[0,0,0,1,1]:
#    p0=3/5=0.6; p1=2/5=0.4
#    Gini = 1 - (0.6**2 + 0.4**2)
#         = 1 - (0.36 + 0.16) = 0.48
#
# Untuk dua kelas:
#    murni [1,1,1,1] -> Gini = 1 - 1**2 = 0
#    seimbang [0,0,1,1] -> Gini = 1 - (0.5**2 + 0.5**2) = 0.5
# Gini maksimum biner 0.5. Untuk lebih dari dua kelas maksimum berbeda.

def gini(label):
    p = proporsi_kelas(label)
    if len(p) == 0:
        return 0.0  # konvensi komputasi; split dengan cabang kosong tetap tidak valid
    return float(1 - np.sum(p ** 2))


print('3. Gini Impurity')
print('Manual:', 1 - (3/5)**2 - (2/5)**2)
print('NumPy:', gini(y))
print('Node murni:', gini(np.array([1, 1, 1, 1])))
print('Node seimbang:', gini(np.array([0, 0, 1, 1])))
print('________________________________________________\n')

# -----------------------------------------------------------------------------------------------------
# 4. Entropy
# Rumus:
#    H(S) = -sum(p_k * log2(p_k))
#
# Perhitungan manual y=[0,0,0,1,1]:
#    H = -(0.6 * log2(0.6) + 0.4 * log2(0.4))
#      = 0.9709505945
#
# Murni: H=0. Untuk dua kelas seimbang: H=1 bit.
# Satuan entropy adalah bit ketika log menggunakan basis 2.
# Konvensi p*log2(p)=0 jika p=0, sehingga log2(0) tidak dihitung.
# Proporsi dari np.unique hanya mencakup kelas yang muncul.

def entropy(label):
    p = proporsi_kelas(label)
    if len(p) == 0:
        return 0.0
    return float(-np.sum(p * np.log2(p)))


print('4. Entropy')
print('Manual:', -(0.6*np.log2(0.6) + 0.4*np.log2(0.4)))
print('NumPy:', entropy(y))
print('Node murni:', entropy(np.array([0, 0, 0, 0])))
print('Node seimbang:', entropy(np.array([0, 0, 1, 1])))
print('________________________________________________\n')

# -----------------------------------------------------------------------------------------------------
# 5. Weighted Impurity dan Gain
# Setelah split, kita menilai impurity gabungan cabang kiri dan kanan.
# Rumus:
#   I_split = (n_kiri/n) * I(kiri) + (n_kanan/n) * I(kanan)
#   gain = I(parent) - I_split
#
# n adalah total sampel parent. Pembobotan berdasarkan jumlah sampel
# penting karena cabang yang besar harus berkontribusi lebih besar.
# Untuk Gini, sebut impurity decrease / Gini gain.
# Untuk Entropy, penurunan ini disebut Information Gain (IG).
#
# CONTOH: DO <= 6
# Parent: [0,0,0,1,1] (5 sampel)
# Kiri  : [0,0]       (2 sampel)
# Kanan : [0,1,1]     (3 sampel)
#
# GINI:
#   I_parent = 0.48
#   I_kiri   = 0
#   I_kanan  = 1 - (1/3)**2 - (2/3)**2 = 0.444444
#   I_split  = 2/5*0 + 3/5*0.444444 = 0.266667
#   gain     = 0.48 - 0.266667 = 0.213333
#
# ENTROPY:
#   H_parent = 0.970951
#   H_kiri   = 0
#   H_kanan  = -((1/3)*log2(1/3) + (2/3)*log2(2/3)) = 0.918296
#   H_split  = 2/5*0 + 3/5*0.918296 = 0.550978
#   IG       = 0.970951 - 0.550978 = 0.419973

def fungsi_impurity(kriteria):
    if kriteria == 'gini':
        return gini
    if kriteria == 'entropy':
        return entropy
    raise ValueError("Kriteria harus 'gini' atau 'entropy'.")


def skor_split(label, mask, kriteria='gini'):
    # Boolean mask True = cabang kiri, False = cabang kanan.
    label = np.asarray(label)
    mask = np.asarray(mask, dtype=bool)
    if label.ndim != 1 or mask.shape != label.shape:
        raise ValueError('Label dan mask harus satu dimensi dengan panjang sama.')

    impurity = fungsi_impurity(kriteria)
    kiri = label[mask]
    kanan = label[~mask]

    # Threshold yang membuat salah satu cabang kosong tidak layak dipilih.
    if len(kiri) == 0 or len(kanan) == 0:
        return None

    n = len(label)
    parent = impurity(label)
    i_kiri = impurity(kiri)
    i_kanan = impurity(kanan)
    weighted = (len(kiri)*i_kiri + len(kanan)*i_kanan) / n

    return {
        'n_kiri': len(kiri),
        'n_kanan': len(kanan),
        'impurity_parent': parent,
        'impurity_kiri': i_kiri,
        'impurity_kanan': i_kanan,
        'weighted_impurity': weighted,
        'gain': parent - weighted
    }


def tampil_skor(skor):
    if skor is None:
        print('Split tidak valid (ada cabang kosong).')
        return
    for nama, nilai in skor.items():
        print(f'  {nama}: {nilai:.6f}' if isinstance(nilai, float)
              else f'  {nama}: {nilai}')


print('5. Perhitungan DO <= 6 menggunakan Gini')
tampil_skor(skor_split(y, X[:, 2] <= 6, 'gini'))
print('Perhitungan DO <= 6 menggunakan Entropy')
tampil_skor(skor_split(y, X[:, 2] <= 6, 'entropy'))

print('Contoh split DO <= 0:')
tampil_skor(skor_split(y, X[:, 2] <= 0, 'gini'))
print('________________________________________________\n')

# -----------------------------------------------------------------------------------------------------
# 6. Kandidat threshold
# Decision Tree harus mencari sendiri threshold dari fitur numerik.
# Langkah:
#   a. Urutkan nilai unik fitur (np.unique otomatis mengurutkan).
#   b. Ambil titik tengah dari setiap pasangan nilai berbeda yang berdekatan.
#   c. Evaluasi setiap titik tengah sebagai split.
#
# Rumus:
#   threshold_i = (nilai_i + nilai_(i+1)) / 2
#
# DO terurut: [2.21, 5.83, 6.15, 6.27, 8.12]
# Kandidat:
#   (2.21+5.83)/2 = 4.02
#   (5.83+6.15)/2 = 5.99
#   (6.15+6.27)/2 = 6.21
#   (6.27+8.12)/2 = 7.195
#
# Hanya satu threshold representatif dari setiap celah yang diperlukan;
# nilai lain di celah itu menghasilkan partisi training yang sama.
# Fitur konstan tidak memiliki celah kandidat.

def kandidat_threshold(kolom):
    nilai = np.unique(np.asarray(kolom, dtype=float))
    # Bentuk nilai_i + selisih/2 sama dengan rata-rata dua nilai.
    return nilai[:-1] + (nilai[1:] - nilai[:-1]) / 2


print('6. Kandidat threshold DO')
print('Nilai DO unik terurut:', np.unique(X[:, 2]))
print('Kandidat:', kandidat_threshold(X[:, 2]))
print('Kandidat fitur konstan:', kandidat_threshold([3, 3, 3]))
print('________________________________________________\n')

# -----------------------------------------------------------------------------------------------------
# 7. Evaluasi semua threshold pada satu fitur
# Kita mencari gain terbesar. Karena impurity parent tetap, hal ini sama
# dengan memilih weighted impurity terkecil (untuk kriteria yang sama).
# Jangan membandingkan nilai Gini gain dan Information Gain secara langsung:
# kedua kriteria mempunyai skala berbeda.

hasil_do = []

for threshold in kandidat_threshold(X[:, 2]):
    mask_do = X[:, 2] <= threshold
    nilai_gini = skor_split(y, mask_do, 'gini')
    nilai_entropy = skor_split(y, mask_do, 'entropy')
    if nilai_gini is not None:
        hasil_do.append({
            'Threshold': threshold,
            'n_kiri': nilai_gini['n_kiri'],
            'n_kanan': nilai_gini['n_kanan'],
            'Gini_split': nilai_gini['weighted_impurity'],
            'Gini_gain': nilai_gini['gain'],
            'Entropy_split': nilai_entropy['weighted_impurity'],
            'Information_gain': nilai_entropy['gain']
        })

tabel_do = pd.DataFrame(hasil_do)
print('7. Evaluasi seluruh kandidat DO:')
print(tabel_do.round(6).to_string(index=False))
print('Threshold terbaik menurut Gini:', tabel_do.loc[tabel_do['Gini_gain'].idxmax(), 'Threshold'])
print('Threshold terbaik menurut Entropy:',
      tabel_do.loc[tabel_do['Information_gain'].idxmax(), 'Threshold'])
# Pada lima sampel, threshold 6.21 memisahkan kedua kelas secara sempurna.
# Hal ini tidak berarti 6.21 adalah threshold optimal pada 750 data asli.
print('________________________________________________\n')

# -----------------------------------------------------------------------------------------------------
# 8. Best Split: pencarian fitur dan threshold terbaik
# Proses yang dilakukan pada setiap node Decision Tree:
#   for setiap fitur:
#       for setiap threshold kandidat:
#           buat mask kiri/kanan
#           hitung gain
#           jika gain lebih besar -> simpan kandidat terbaik
#
# Data hasil setiap kandidat disimpan untuk tujuan pembelajaran.
# Dalam implementasi tree lengkap kita tidak perlu menyimpan seluruh tabel.
# Pemecahan seri: jika gain sama dalam toleransi EPS, pilih kandidat pertama
# berdasarkan urutan kolom dan threshold naik (deterministik).

KOLOM_SKOR = [
    'fitur_index', 'threshold', 'n_kiri', 'n_kanan', 'impurity_parent',
    'impurity_kiri', 'impurity_kanan', 'weighted_impurity', 'gain'
]

def cari_best_split(X_node, y_node, kriteria='gini'):
    X_node = np.asarray(X_node, dtype=float)
    y_node = np.asarray(y_node)
    impurity = fungsi_impurity(kriteria)

    if X_node.ndim != 2 or y_node.ndim != 1 or len(X_node) != len(y_node):
        raise ValueError('X harus 2D, y harus 1D dan jumlah sampelnya sama.')
    if not np.isfinite(X_node).all() or not np.isfinite(y_node).all():
        raise ValueError('Bersihkan missing value dan infinity dahulu.')

    # Node kosong, terlalu kecil, atau murni tidak perlu dipecah.
    if len(y_node) < 2 or impurity(y_node) <= EPS:
        return None, pd.DataFrame(columns=KOLOM_SKOR)

    terbaik = None
    semua_skor = []

    for j in range(X_node.shape[1]):
        for threshold in kandidat_threshold(X_node[:, j]):
            mask_node = X_node[:, j] <= threshold
            skor = skor_split(y_node, mask_node, kriteria)
            if skor is None:
                continue

            kandidat = {'fitur_index': j, 'threshold': float(threshold), **skor}
            semua_skor.append(kandidat)

            if terbaik is None or kandidat['gain'] > terbaik['gain'] + EPS:
                terbaik = kandidat

    return terbaik, pd.DataFrame(semua_skor, columns=KOLOM_SKOR)


def tampil_best(best, nama_fitur):
    if best is None:
        print('Tidak ada kandidat split yang valid / node sudah murni.')
        return

    fitur = nama_fitur[best['fitur_index']]
    print(f'{fitur} <= {best["threshold"]:.6f}')
    print(f'  Gain: {best["gain"]:.6f} | Kiri: {best["n_kiri"]} | Kanan: {best["n_kanan"]}')

    if best['gain'] <= EPS:
        print('  Gain sekitar nol: tidak ada pengurangan impurity langsung.')
        # Pilihan berhenti ketika gain=0 adalah kebijakan implementasi;
        # pola seperti XOR kadang memerlukan split awal tanpa gain.


def tampil_peringkat(tabel, nama_fitur, n=5):
    if tabel.empty:
        print('Tidak ada kandidat.')
        return
    hasil = tabel.copy()
    hasil['Fitur'] = hasil['fitur_index'].map(dict(enumerate(nama_fitur)))
    hasil = hasil.sort_values('gain', ascending=False, kind='stable')
    print(hasil[['Fitur', 'threshold', 'n_kiri', 'n_kanan', 'gain']]
          .head(n).round(6).to_string(index=False))


print('8. BEST SPLIT LIMA SAMPEL - GINI')
best_gini, skor_gini = cari_best_split(X, y, 'gini')
tampil_best(best_gini, FITUR)
print('Lima kandidat Gini terbaik:')
tampil_peringkat(skor_gini, FITUR)

print('\nBEST SPLIT LIMA SAMPEL - ENTROPY')
best_entropy, skor_entropy = cari_best_split(X, y, 'entropy')
tampil_best(best_entropy, FITUR)
print('Lima kandidat Entropy terbaik:')
tampil_peringkat(skor_entropy, FITUR)
print('________________________________________________\n')

# -----------------------------------------------------------------------------------------------------
# 9. Prediksi menggunakan satu split (Decision Stump)
# Decision stump = pohon dengan satu root dan maksimal dua leaf.
# Ini bukan tree lengkap. Tujuannya memperlihatkan bagaimana kondisi yang
# dipilih dari training digunakan untuk memprediksi sampel baru.
# Leaf memprediksi kelas mayoritas dari sampel training pada leaf tersebut.

def buat_stump(X_node, y_node, kriteria='gini'):
    if len(y_node) == 0:
        raise ValueError('Training tidak boleh kosong.')
    best, _ = cari_best_split(X_node, y_node, kriteria)
    if best is None or best['gain'] <= EPS:
        return {'kelas': kelas_mayoritas(y_node)}  # hanya satu leaf

    j = best['fitur_index']
    t = best['threshold']
    mask_node = X_node[:, j] <= t
    return {
        'fitur_index': j,
        'threshold': t,
        'kiri': kelas_mayoritas(y_node[mask_node]),
        'kanan': kelas_mayoritas(y_node[~mask_node])
    }


def prediksi_stump(stump, sampel):
    if 'kelas' in stump:
        return stump['kelas']
    j = stump['fitur_index']
    if sampel[j] <= stump['threshold']:
        return stump['kiri']
    return stump['kanan']


stump = buat_stump(X, y, 'gini')
print('9. Contoh struktur stump:', stump)
# Sampel baru buatan untuk latihan, urutan fitur harus sama.
sampel_baru = np.array([7.8, 27.0, 7.0, 35.0])
print('Sampel baru:', sampel_baru)
print('Prediksi stump:', prediksi_stump(stump, sampel_baru))
print('Prediksi adalah label model latihan, bukan penilaian ilmiah kualitas air.')
print('________________________________________________\n')

# -----------------------------------------------------------------------------------------------------
# 10. Studi kasus lengkap: cari ROOT menggunakan data training
# Mengulangi split yang sama dari pertemuan 6 dan 7.
# 750 data asli -> 600 training, 150 testing. Hanya training digunakan
# untuk memilih fitur, threshold, dan menghitung gain.
# Data testing ditahan; tidak digunakan untuk memilih kriteria Gini/Entropy.
#
# Default: CSV asli yang telah diperiksa sebelumnya. Jika terdapat data
# kotor pada CSV baru, lakukan preprocessing pertemuan 6.

def stratified_split(dataframe, test_ratio=0.2, seed=42):
    if not 0 < test_ratio < 1:
        raise ValueError('Rasio testing harus di antara 0 dan 1.')

    rng = np.random.default_rng(seed)
    posisi_train, posisi_test = [], []
    label = dataframe[TARGET].to_numpy()

    for kelas in np.unique(label):
        posisi = rng.permutation(np.flatnonzero(label == kelas))
        if len(posisi) < 2:
            raise ValueError(f'Kelas {kelas} terlalu sedikit untuk split.')
        n_test = max(1, min(int(round(len(posisi)*test_ratio)), len(posisi)-1))
        posisi_test.extend(posisi[:n_test])
        posisi_train.extend(posisi[n_test:])

    return (dataframe.iloc[rng.permutation(posisi_train)].copy(),
            dataframe.iloc[rng.permutation(posisi_test)].copy())


if DATASET_PENUH:
    try:
        df = pd.read_csv(CSV_PATH)
    except FileNotFoundError:
        raise SystemExit('CSV tidak ditemukan. Letakkan CSV di folder kerja atau set DATASET_PENUH=False.')

    df = df[FITUR + [TARGET]].copy()
    if not np.isfinite(df.to_numpy(dtype=float)).all():
        raise ValueError('Dataset mengandung missing/infinity; lakukan preprocessing dulu.')
    if set(df[TARGET].unique()) != {0, 1}:
        raise ValueError('Target harus memuat kelas 0 dan 1.')
    df = df.drop_duplicates().reset_index(drop=True)
    df[TARGET] = df[TARGET].astype(int)

    train, test = stratified_split(df, TEST_RATIO, SEED)
    assert not len(train.index.intersection(test.index))
    X_train = train[FITUR].to_numpy(dtype=float)
    y_train = train[TARGET].to_numpy(dtype=int)

    # Test dipertahankan sebagai holdout untuk tahap evaluasi berikutnya.
    print('10. PENCARIAN ROOT PADA DATA TRAINING')
    print('Training:', X_train.shape, '| Testing disimpan:', len(test))
    print('Distribusi kelas parent:', distribusi(y_train))
    print('Gini parent:', round(gini(y_train), 6))
    print('Entropy parent:', round(entropy(y_train), 6))

    best_root_gini, tabel_root_gini = cari_best_split(X_train, y_train, 'gini')
    best_root_entropy, tabel_root_entropy = cari_best_split(X_train, y_train, 'entropy')

    for nama, best, tabel in [
        ('Gini', best_root_gini, tabel_root_gini),
        ('Entropy', best_root_entropy, tabel_root_entropy)
    ]:
        print('\nRoot terbaik menurut', nama)
        tampil_best(best, FITUR)
        print('Total kandidat valid:', len(tabel))
        print('Lima kandidat terbaik:')
        tampil_peringkat(tabel, FITUR)
        if best is not None:
            m = X_train[:, best['fitur_index']] <= best['threshold']
            print('Distribusi kiri:', distribusi(y_train[m]))
            print('Distribusi kanan:', distribusi(y_train[~m]))

    # Pada dataset asli dan seed=42, kedua kriteria memperoleh root yang sama:
    # Suhu <= 30.15, kiri 390 sampel (269 label 0, 121 label 1);
    # kanan 210 sampel (196 label 0, 14 label 1).
    # Gini gain sekitar 0.026998; Information Gain sekitar 0.064762.
    # Meskipun kedua cabang masih mayoritas 0, impurity berkurang.
    # Satu split saja belum menyelesaikan masalah klasifikasi.

    # -------------------------------------------------------------------------------------------------
    # 11. Dari root menuju tree yang lebih dalam
    # Terapkan kembali cari_best_split pada subset setiap cabang.
    # Ini adalah prinsip greedy/repetition: terbaik lokal pada setiap node,
    # bukan jaminan tree optimal secara global.
    # Untuk mempermudah, kita hanya demonstrasikan level berikutnya.
    # Recursion lengkap, stopping criteria, class DecisionTree, fit/predict
    # dipelajari pertemuan 9; optimasi parameter dan pruning pada pertemuan 10.

    print('\n11. PENCARIAN SPLIT DI CABANG ROOT (GINI)')
    if best_root_gini is not None:
        mask_root = X_train[:, best_root_gini['fitur_index']] <= best_root_gini['threshold']

        for nama, mask_cabang in [('Kiri', mask_root), ('Kanan', ~mask_root)]:
            X_cabang = X_train[mask_cabang]  # hanya data pada cabang tersebut
            y_cabang = y_train[mask_cabang]
            best_anak, _ = cari_best_split(X_cabang, y_cabang, 'gini')
            print(nama, '| Jumlah:', len(y_cabang), '| Label:', distribusi(y_cabang))
            tampil_best(best_anak, FITUR)

    print('Belum melakukan evaluasi testing atau memilih konfigurasi terbaik.')
    print('________________________________________________\n')

# -----------------------------------------------------------------------------------------------------
# LATIHAN MANDIRI - PERTEMUAN 8
# Saran waktu: 60 menit. Gunakan kalkulator untuk cek perhitungan manual,
# kemudian tulis ulang fungsi dari file kosong tanpa internet.
#
# 1. Hitung proporsi kelas, Gini, dan Entropy untuk [0,0,0,0,1,1].
# 2. Bandingkan impurity node [1,1,1,1] vs [0,0,1,1]. Mengapa berbeda?
# 3. Hitung manual Gini gain dan Information Gain jika DO <= 6 pada 5 sampel.
# 4. Tuliskan seluruh kandidat threshold DO. Jelaskan mengapa nilai unik
#    berdekatan digunakan dan split dengan cabang kosong diabaikan.
# 5. Buat tabel Gini gain semua threshold untuk fitur pH; pilih tertinggi.
# 6. Bandingkan split DO <= 6, DO <= 6.21 dan pH <= 8 dengan Entropy.
#    Hitung gain untuk setiap kandidat; pilih yang terbaik dari tiga saja.
# 7. Tulis ulang cari_best_split untuk setiap fitur, jalankan untuk Gini dan
#    Entropy. Berikan alasan mengapa best split dipilih.
# 8. Buat stump dari lima sampel dan prediksikan dua sampel buatan dengan
#    DO 3.5 dan DO 7.5; jelaskan jalur masing-masing.
# 9. Cari root terbaik pada 600 training untuk Gini dan Entropy. Tuliskan
#    kondisi, gain dan distribusi kiri/kanan. Jangan memakai testing.
#    (Memerlukan DATASET_PENUH=True.)
# 10. Jelaskan mengapa Gini/IG lebih besar tidak selalu berarti akurasi test
#     lebih baik. Bedakan stopping criteria dan penilaian kualitas split.
#
# Bonus: uji fitur konstan dan node murni; pastikan tidak muncul split invalid.
# Ubah TAMPILKAN_JAWABAN=True setelah mencoba seluruh soal secara mandiri.

if TAMPILKAN_JAWABAN:
    print('\n========== JAWABAN LATIHAN PERTEMUAN 8 ==========')

    # 1. Manual p0=4/6, p1=2/6; Gini=4/9, H sekitar 0.918296.
    label = np.array([0, 0, 0, 0, 1, 1])
    print('1. Proporsi:', proporsi_kelas(label))
    print('Gini:', gini(label), '| Entropy:', entropy(label))

    # 2. Node murni mempunyai Gini=0 dan H=0; kelas seimbang paling campur.
    print('2. Murni:', gini([1, 1, 1, 1]), entropy([1, 1, 1, 1]))
    print('Seimbang:', gini([0, 0, 1, 1]), entropy([0, 0, 1, 1]))

    # 3. Manual: Gini gain=0.213333; IG=0.419973 (lihat bagian 5).
    print('3. Gini gain:', skor_split(y, X[:, 2] <= 6, 'gini')['gain'])
    print('Information Gain:', skor_split(y, X[:, 2] <= 6, 'entropy')['gain'])

    # 4. Threshold di celah nilai berbeda memastikan dua cabang tak kosong.
    print('4. Threshold DO:', kandidat_threshold(X[:, 2]))
    print('Fitur konstan tidak punya kandidat:', kandidat_threshold([5, 5, 5]))

    # 5. Tabel semua kandidat pH, dari gain terbesar.
    hasil = []
    for t in kandidat_threshold(X[:, 0]):
        skor = skor_split(y, X[:, 0] <= t, 'gini')
        if skor is not None:
            hasil.append({'threshold': t, 'gain': skor['gain']})
    tabel_ph = pd.DataFrame(hasil).sort_values('gain', ascending=False, kind='stable')
    print('5. Kandidat pH:\n', tabel_ph.round(6).to_string(index=False))
    print('Threshold pH terbaik:', tabel_ph.iloc[0]['threshold'])

    # 6. Tiga kandidat yang ditentukan soal.
    kandidat = [('DO <= 6', X[:, 2] <= 6),
                ('DO <= 6.21', X[:, 2] <= 6.21),
                ('pH <= 8', X[:, 0] <= 8)]
    hasil_ig = []
    for nama, m in kandidat:
        skor = skor_split(y, m, 'entropy')
        if skor is not None:
            hasil_ig.append((nama, skor['gain']))
            print('6.', nama, '| IG:', round(skor['gain'], 6))
    print('Terbaik:', max(hasil_ig, key=lambda item: item[1]))

    # 7. Solusi fungsi ada di bagian 8. Gain terbesar mengurangi impurity
    # parent paling banyak untuk kriteria yang dipilih.
    for metode in ['gini', 'entropy']:
        hasil, _ = cari_best_split(X, y, metode)
        print('7. Best split', metode)
        tampil_best(hasil, FITUR)

    # 8. Pada lima sampel, DO <= 6.21 menuju label 0; DO > 6.21 menuju 1.
    tree = buat_stump(X, y, 'gini')
    for nilai_do in [3.5, 7.5]:
        x_baru = np.array([7.5, 27, nilai_do, 40])
        print('8. DO:', nilai_do, '| Prediksi:', prediksi_stump(tree, x_baru))

    # 9. Root terbaik dari training; distribusinya dihitung tanpa test.
    if DATASET_PENUH:
        for metode, root in [('gini', best_root_gini), ('entropy', best_root_entropy)]:
            print('9. Root', metode)
            tampil_best(root, FITUR)
            if root is not None:
                m = X_train[:, root['fitur_index']] <= root['threshold']
                print('Kiri:', distribusi(y_train[m]), '| Kanan:', distribusi(y_train[~m]))
    else:
        print('9. Aktifkan DATASET_PENUH untuk latihan CSV.')

    # 10. Gain merupakan ukuran lokal pada training.
    print('10. Gain tinggi tidak menjamin akurasi test: model dapat overfit.')
    print('Kriteria split memilih percabangan; stopping criteria menentukan')
    print('kapan node menjadi leaf (misalnya node murni atau batas kedalaman).')
    print('Pemilihan konfigurasi menggunakan validation, bukan test akhir.')

    # Bonus: fungsi harus menolak cabang kosong, fitur konstan dan node murni.
    print('BONUS. Split invalid:', skor_split(y, X[:, 2] <= 0))
    print('Fitur konstan:', cari_best_split(np.ones((4, 1)), np.array([0, 1, 0, 1]))[0])
    print('Node murni:', cari_best_split(X, np.zeros(len(X), dtype=int))[0])

# Selanjutnya: Pertemuan 9 - Decision Tree from Scratch menggunakan recursion,
# struktur dictionary node, fit(), predict() dan penelusuran pohon.
