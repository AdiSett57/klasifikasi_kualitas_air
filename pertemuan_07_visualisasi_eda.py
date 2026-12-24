# Pertemuan 7 - Matplotlib dan Seaborn untuk Visualisasi EDA
# LKS AI Jatim 2026: fokus EDA (20%) dan persiapan Decision Tree.
# Tujuan: membuat visualisasi, memilih grafik yang tepat, membaca insight,
# dan menjelaskan maknanya kepada juri. Tidak menggunakan Scikit-learn.
#
# Letakkan dataset_water_quality.csv dan file Python ini pada folder yang sama.
# Jalankan dari terminal folder tersebut:
# python pertemuan_7_visualisasi_eda.py
#
# Library: Pandas, NumPy, Matplotlib dan Seaborn; dapat berjalan offline.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

CSV_PATH = 'dataset_water_quality.csv'
FITUR = ['pH', 'Suhu', 'DO', 'Kekeruhan']
TARGET = 'Target'
TEST_RATIO = 0.20
SEED = 42

TAMPILKAN_GRAFIK = True       # False untuk menjalankan tanpa jendela grafik
SIMPAN_GRAFIK = False         # True: simpan grafik PNG ke folder kerja
TAMPILKAN_JAWABAN = False     # True: jalankan kunci jawaban
# Semua gambar tersimpan dengan nama baru, tetapi menjalankan ulang ekspor
# akan menimpa gambar yang mempunyai nama sama. Dataset asli tidak diubah.

PALET = {0: '#356CB6', 1: '#E58B39'}  # warna target konsisten pada grafik
sns.set_theme(style='whitegrid', context='notebook')

# -----------------------------------------------------------------------------------------------------
# 1. Membaca dan menyiapkan dataset
# Seperti pertemuan 6, audit kualitas diperbolehkan sebelum split, tetapi
# visualisasi untuk menentukan keputusan model menggunakan training.
# Ini bukan pengulangan semua preprocessing. Gunakan pipeline pertemuan 6 jika
# dataset baru mengandung missing value, label tidak valid atau data kotor.

try:
    df = pd.read_csv(CSV_PATH)
except FileNotFoundError:
    raise SystemExit('File CSV tidak ditemukan. Buka terminal dari folder dataset.')

data = df[FITUR + [TARGET]].copy()
if data.isna().any().any() or not np.isfinite(data.to_numpy(dtype=float)).all():
    raise ValueError('Ada missing/invalid value. Bersihkan data dengan pertemuan 6.')
if set(data[TARGET].unique()) != {0, 1}:
    raise ValueError('Latihan ini membutuhkan target biner 0 dan 1.')
data = data.drop_duplicates().reset_index(drop=True)
data[TARGET] = data[TARGET].astype(int)

# Stratified split yang sama dengan pertemuan 6. Pembulatan dilakukan per kelas.
# Tujuannya agar grafik training tidak kehilangan kelas minoritas.
def stratified_training(data, test_ratio, seed):
    if not 0 < test_ratio < 1:
        raise ValueError('Rasio testing harus berada di antara 0 dan 1.')

    rng = np.random.default_rng(seed)
    posisi_train, posisi_test = [], []
    label = data[TARGET].to_numpy()

    for kelas in np.unique(label):
        posisi = rng.permutation(np.flatnonzero(label == kelas))
        if len(posisi) < 2:
            raise ValueError('Setiap kelas harus memiliki minimal dua baris.')
        n_test = max(1, min(int(round(len(posisi) * test_ratio)), len(posisi) - 1))
        posisi_test.extend(posisi[:n_test])
        posisi_train.extend(posisi[n_test:])

    train = data.iloc[rng.permutation(posisi_train)].copy()
    test = data.iloc[rng.permutation(posisi_test)].copy()
    return train, test


train, test = stratified_training(data, TEST_RATIO, SEED)
assert not len(train.index.intersection(test.index))

# Test disimpan untuk evaluasi akhir; tidak digunakan untuk mencari pola/split.
print('1. Dataset kualitas air')
print('Dataset:', data.shape)     # (750, 5)
print('Training:', train.shape)   # (600, 5) pada CSV asli
print('Testing:', test.shape)     # (150, 5) pada CSV asli
print('Missing:', df[FITUR + [TARGET]].isna().sum().to_dict())
print('Duplikat:', df[FITUR + [TARGET]].duplicated().sum())
print('Statistik fitur training:')
print(train[FITUR].describe().round(3))
print('________________________________________________\n')

# -----------------------------------------------------------------------------------------------------
# 2. Dasar Matplotlib: Figure dan Axes
# Figure = kanvas yang memuat satu atau beberapa Axes.
# Axes = tempat menggambar grafik: sumbu X, Y, label, judul dan legenda.
# plt.subplots() membuat Figure dan Axes sekaligus.
# figsize=(lebar, tinggi) dalam inci. dpi menentukan resolusi saat ekspor.
# sns menggunakan Matplotlib sebagai dasar visualisasi.
#
# Fungsi berikut merapikan grafik, menyimpan bila diminta, dan menutup grafik
# bila mode tampilan dinonaktifkan. plt.show() dipanggil sekali di akhir.
def finalisasi(fig, nama):
    # Sisakan ruang untuk judul keseluruhan saat memakai suptitle().
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    if SIMPAN_GRAFIK:
        fig.savefig(nama, dpi=150, bbox_inches='tight')
        print('Grafik tersimpan:', nama)

    if not TAMPILKAN_GRAFIK:
        plt.close(fig)


# Contoh sederhana: bar chart distribusi kelas menggunakan Matplotlib.
jumlah = train[TARGET].value_counts().reindex([0, 1], fill_value=0)
persen = jumlah / len(train) * 100

fig, ax = plt.subplots(figsize=(6.5, 4.5))
batang = ax.bar(['Target 0', 'Target 1'], jumlah.to_numpy(),
                color=[PALET[0], PALET[1]])
ax.set_title('Distribusi kelas (training)')
ax.set_xlabel('Kelas target')
ax.set_ylabel('Jumlah sampel')

# Tambahkan jumlah dan persentase di atas batang; sumbu dimulai dari nol.
for bar, n, p in zip(batang, jumlah, persen):
    ax.text(bar.get_x() + bar.get_width() / 2, n + len(train) * 0.012,
            f'{n} ({p:.1f}%)', ha='center')
ax.set_ylim(0, jumlah.max() * 1.18)

finalisasi(fig, '01_distribusi_target.png')
print('2. Jumlah kelas:', jumlah.to_dict())
print('Persentase kelas:', persen.round(2).to_dict())
print('Baseline mayoritas pada training:', round(persen.max(), 2), '%')
print('Insight: distribusi kelas tidak seimbang pada data ini; accuracy saja tidak cukup.')
print('________________________________________________\n')

# -----------------------------------------------------------------------------------------------------
# 3. Histogram: distribusi satu fitur numerik
# Histogram membagi rentang nilai menjadi interval (bin).
# X = interval nilai, Y = jumlah observasi pada interval tersebut.
# Tujuannya melihat bentuk distribusi, rentang, konsentrasi, dan asimetri.
# Jumlah bin berpengaruh terhadap tampilan; jangan langsung menganggap data normal.
#
# subplots(2, 2) menghasilkan empat Axes. flatten() membuatnya menjadi list
# satu dimensi agar mudah dipasangkan dengan daftar empat fitur melalui zip().

fig, axes = plt.subplots(2, 2, figsize=(10, 7))
fig.suptitle('Distribusi empat fitur pada training', fontsize=15)

for ax, kolom in zip(axes.flatten(), FITUR):
    sns.histplot(data=train, x=kolom, bins=15, kde=False,
                 color='#356CB6', ax=ax)
    ax.axvline(train[kolom].median(), linestyle='--', color='#D13F3F',
               label='Median')
    ax.set_title(kolom)
    ax.set_xlabel(kolom)  # gunakan satuan resmi jika tercantum dalam soal
    ax.set_ylabel('Jumlah sampel')
    ax.legend()

finalisasi(fig, '02_histogram_fitur.png')
print('3. Median fitur:', train[FITUR].median().round(3).to_dict())
print('Skewness:', train[FITUR].skew().round(3).to_dict())
print('Skewness dekat nol bukan bukti bahwa distribusi mengikuti normal.')
print('________________________________________________\n')

# -----------------------------------------------------------------------------------------------------
# 4. Boxplot: median, IQR dan kandidat outlier
# Kotak = rentang Q1 sampai Q3, garis tengah = median.
# IQR = Q3 - Q1.
# Whisker menunjukkan nilai terjauh yang masih berada dalam batas 1.5 * IQR.
# Titik di luar whisker = kandidat outlier; tidak otomatis data salah.
#
# Karena fitur mempunyai rentang/satuan berbeda, buat satu Axes untuk tiap fitur.

fig, axes = plt.subplots(2, 2, figsize=(10, 7))
fig.suptitle('Boxplot fitur numerik (training)', fontsize=15)

for ax, kolom in zip(axes.flatten(), FITUR):
    sns.boxplot(data=train, y=kolom, color='#84B5E5', whis=1.5, ax=ax)
    ax.set_title(kolom)
    ax.set_xlabel('')
    ax.set_ylabel(kolom)

finalisasi(fig, '03_boxplot_fitur.png')

q1 = train[FITUR].quantile(0.25)
q3 = train[FITUR].quantile(0.75)
iqr = q3 - q1
bawah, atas = q1 - 1.5 * iqr, q3 + 1.5 * iqr
mask_outlier = train[FITUR].lt(bawah) | train[FITUR].gt(atas)
ringkasan_outlier = pd.DataFrame({
    'Q1': q1, 'Q3': q3, 'IQR': iqr,
    'Batas bawah': bawah, 'Batas atas': atas,
    'Jumlah kandidat': mask_outlier.sum()
})

print('4. Ringkasan outlier (training):')
print(ringkasan_outlier.round(3))
print('Nilai ekstrem perlu diperiksa, bukan langsung dihapus.')
print('________________________________________________\n')

# -----------------------------------------------------------------------------------------------------
# 5. Histogram per kelas
# hue=Target memberi warna menurut kelas.
# stat='probability' + common_norm=False: tiap kelas memiliki total proporsi 1.
# Hal ini membantu membandingkan bentuk distribusi ketika jumlah kelas berbeda.
# common_bins=True: interval kedua kelas sama. Ini bukan probabilitas bahwa
# suatu titik air layak; grafik memperlihatkan distribusi fitur DALAM tiap kelas.

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
fig.suptitle('Perbandingan distribusi fitur menurut kelas', fontsize=15)

for ax, kolom in zip(axes, ['Suhu', 'DO']):
    sns.histplot(data=train, x=kolom, hue=TARGET, hue_order=[0, 1],
                 palette=PALET, bins=12, stat='probability',
                 common_norm=False, common_bins=True,
                 element='step', fill=False, ax=ax)
    ax.set_title(kolom)
    ax.set_ylabel('Proporsi dalam kelas')

finalisasi(fig, '04_histogram_per_kelas.png')
print('5. Rata-rata Suhu dan DO per kelas:')
print(train.groupby(TARGET)[['Suhu', 'DO']].mean().round(3))
print('Distribusi kelas bisa bertumpang tindih; satu fitur belum tentu cukup.')
print('________________________________________________\n')

# -----------------------------------------------------------------------------------------------------
# 6. Boxplot per kelas
# x = kategori target, y = fitur numerik.
# Berguna membandingkan median, sebaran dan tumpang tindih antarkelas.
# hue=Target mempertahankan palet warna. Sembunyikan legenda karena sumbu X
# sudah menyebut kelas; dodge=False agar kotak berada di tengah kelas.

fig, axes = plt.subplots(2, 2, figsize=(10, 7))
fig.suptitle('Perbandingan fitur berdasarkan target', fontsize=15)

for ax, kolom in zip(axes.flatten(), FITUR):
    sns.boxplot(data=train, x=TARGET, y=kolom, hue=TARGET,
                order=[0, 1], hue_order=[0, 1], palette=PALET,
                dodge=False, ax=ax)
    if ax.get_legend() is not None:
        ax.get_legend().remove()
    ax.set_title(kolom)
    ax.set_xlabel('Kelas target')

finalisasi(fig, '05_boxplot_per_kelas.png')
print('6. Median per kelas:')
print(train.groupby(TARGET)[FITUR].median().round(3))
print('Bandingkan median sekaligus rentang; jangan hanya melihat nilai rata-rata.')
print('________________________________________________\n')

# -----------------------------------------------------------------------------------------------------
# 7. Scatter plot: hubungan dua fitur
# X dan Y berupa nilai numerik; satu titik mewakili satu sampel.
# hue memberi warna kelas; alpha mengatur transparansi titik yang tumpang tindih.
# Nilai alpha 0.55 berarti titik transparan agar kepadatan lebih terlihat.
# Decision Tree memisahkan data menggunakan threshold satu fitur pada setiap node.

fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
fig.suptitle('Hubungan antarfitur dan kelas', fontsize=15)

for ax, (fitur_x, fitur_y) in zip(axes, [('Suhu', 'DO'), ('pH', 'Kekeruhan')]):
    sns.scatterplot(data=train, x=fitur_x, y=fitur_y, hue=TARGET,
                    hue_order=[0, 1], palette=PALET, alpha=0.60,
                    s=25, edgecolor=None, ax=ax)
    ax.set_title(f'{fitur_x} vs {fitur_y}')
    ax.legend(title='Target')

finalisasi(fig, '06_scatter_fitur.png')
print('7. Scatter plot menampilkan pola dua fitur; pemisahan yang kompleks')
print('dapat memerlukan beberapa percabangan pada Decision Tree.')
print('________________________________________________\n')

# -----------------------------------------------------------------------------------------------------
# 8. Heatmap korelasi Pearson
# Pearson r berada pada rentang -1 sampai +1.
# +1: hubungan linear positif sempurna, -1: negatif sempurna, 0: linear lemah.
# Heatmap menggunakan warna untuk membantu membaca matriks korelasi.
# vmin=-1 dan vmax=1 menyamakan skala warna; center=0 menjadi warna netral.
# annot=True menulis nilai korelasi, fmt='.2f' menggunakan dua desimal.
#
# Target biner 0/1 dapat dimasukkan untuk melihat asosiasi linear
# (point-biserial), tetapi jangan gunakan korelasi sebagai satu-satunya seleksi.
# Korelasi tidak menunjukkan sebab-akibat.

korelasi = train[FITUR + [TARGET]].corr()

fig, ax = plt.subplots(figsize=(7.5, 6))
sns.heatmap(korelasi, annot=True, fmt='.2f', cmap='RdBu_r',
            vmin=-1, vmax=1, center=0, square=True,
            linewidths=0.5, cbar_kws={'label': 'Korelasi Pearson'}, ax=ax)
ax.set_title('Korelasi fitur dan target (training)')
finalisasi(fig, '07_heatmap_korelasi.png')

print('8. Korelasi terhadap target:')
print(korelasi[TARGET].drop(TARGET).round(3))
print('Korelasi kecil tidak meniadakan hubungan nonlinear atau interaksi fitur.')
print('________________________________________________\n')

# -----------------------------------------------------------------------------------------------------
# 9. Pairplot: ringkasan hubungan semua pasangan fitur
# Diagonal = histogram masing-masing fitur.
# Di luar diagonal = scatter plot pasangan fitur.
# corner=True hanya menampilkan separuh matriks agar tidak berulang.
# diag_kind='hist' agar tidak perlu KDE.
# Pairplot bermanfaat saat fitur sedikit; untuk puluhan kolom pilih fitur penting
# agar grafik tidak terlalu besar dan sulit dibaca.

g = sns.pairplot(train[FITUR + [TARGET]], vars=FITUR, hue=TARGET,
                 hue_order=[0, 1], palette=PALET, corner=True,
                 diag_kind='hist', height=2,
                 plot_kws={'alpha': 0.5, 's': 16, 'edgecolor': 'none'})
g.fig.suptitle('Pairplot: fitur kualitas air', fontsize=15)
finalisasi(g.fig, '08_pairplot_fitur.png')
print('9. Pairplot: amati sebaran masing-masing fitur dan pemisahan kelas.')
print('________________________________________________\n')

# -----------------------------------------------------------------------------------------------------
# 10. Bar chart proporsi target per interval: insight untuk Decision Tree
# pd.cut() mengelompokkan fitur kontinu menjadi interval. Untuk latihan,
# gunakan batas suhu [22, 24, 26, 28, 30, 32, 34] dari rentang data training.
# Batas ini ilustratif, bukan standar kelayakan air atau threshold optimal.
# Rumus proporsi target 1 per interval:
# jumlah target 1 dalam interval / total sampel interval * 100.
# Karena target adalah 0/1, mean(target)*100 sama dengan proporsi target 1.
# Sertakan ukuran sampel supaya tidak salah membaca interval yang datanya sedikit.

def proporsi_per_interval(data, kolom, batas):
    # Label khusus agar batas awal 22 tidak ditampilkan sebagai 21.999.
    label = [f'[{a:g}, {b:g}]' if i == 0 else f'({a:g}, {b:g}]'
             for i, (a, b) in enumerate(zip(batas[:-1], batas[1:]))]
    interval = pd.cut(data[kolom], bins=batas, labels=label, include_lowest=True)
    hasil = (data.assign(Interval=interval)
             .groupby('Interval', observed=True)[TARGET]
             .agg(Jumlah='size', Proporsi_1='mean'))
    hasil['Proporsi_1'] *= 100
    return hasil


batas_suhu = np.arange(22, 35, 2)
# Pastikan semua data training tercakup. Sesuaikan batas jika memakai dataset lain.
if not train['Suhu'].between(batas_suhu[0], batas_suhu[-1]).all():
    raise ValueError('Batas suhu tidak mencakup data training. Sesuaikan untuk CSV baru.')

ringkasan_suhu = proporsi_per_interval(train, 'Suhu', batas_suhu)

def plot_proporsi(ringkasan, judul, nama):
    fig, ax = plt.subplots(figsize=(9, 5))
    label = [str(i) for i in ringkasan.index]
    batang = ax.bar(label, ringkasan['Proporsi_1'], color=PALET[1])

    for bar, p, n in zip(batang, ringkasan['Proporsi_1'], ringkasan['Jumlah']):
        ax.text(bar.get_x() + bar.get_width()/2, p+1,
                f'{p:.1f}%\n(n={n})', ha='center', fontsize=9)

    ax.set_title(judul)
    ax.set_xlabel('Interval fitur')
    ax.set_ylabel('Proporsi Target 1 (%)')
    ax.set_ylim(0, 110)  # 0..100% dengan ruang untuk label di atas batang
    ax.tick_params(axis='x', rotation=15)
    finalisasi(fig, nama)


plot_proporsi(ringkasan_suhu, 'Proporsi Target 1 menurut interval suhu',
              '09_proporsi_target_per_suhu.png')
print('10. Ringkasan proporsi Target 1 per interval suhu:')
print(ringkasan_suhu.round(2))
print('Pada data latihan, proporsi Target 1 berubah menurut interval suhu.')
print('Pola ini dapat menjadi petunjuk hubungan nonlinear meski korelasi rendah.')
print('Threshold Tree tetap harus dicari dari data training memakai Gini/Entropy.')
print('________________________________________________\n')

# -----------------------------------------------------------------------------------------------------
# 11. Menyusun insight EDA (contoh jawaban untuk presentasi juri)
# Gunakan pola: grafik -> temuan angka -> interpretasi -> tindakan berikutnya.
# Jangan menyatakan arti label 0/1 atau kelayakan air tanpa konfirmasi soal.
# Jangan mengklaim sebuah fitur paling penting hanya berdasarkan korelasi.
# Pernyataan di sini merujuk pada data training dengan seed dan rasio di atas.

print('11. RINGKASAN INSIGHT EDA')
print(f'- Dataset berisi {len(data)} baris, training {len(train)}, testing {len(test)}.')
print(f'- Target 0: {jumlah[0]} ({persen[0]:.2f}%), Target 1: {jumlah[1]} ({persen[1]:.2f}%).')
print(f'- Jumlah baris training terindikasi outlier IQR: {mask_outlier.any(axis=1).sum()}.')
r = korelasi[TARGET].drop(TARGET)
print('- Korelasi terbesar secara absolut:', r.abs().idxmax(),
      f'(r={r.loc[r.abs().idxmax()]:.3f}); ini bukan feature importance.')
print('- Perbandingan interval suhu menunjukkan pola yang perlu diuji dengan Tree.')
print('- Gunakan confusion matrix, precision, recall dan F1 ketika evaluasi.')
print('- Decision Tree biasanya tidak membutuhkan scaling; gunakan data numerik.')
print('- Semua keputusan model dipilih menggunakan training/validation.')
print('________________________________________________\n')

# -----------------------------------------------------------------------------------------------------
# LATIHAN MANDIRI PERTEMUAN 7
# Saran waktu: 45 menit. Kerjakan tanpa internet dan tanpa melihat jawaban.
# Gunakan dataset training, tambahkan judul, label, legenda yang bermakna.
#
# 1. Buat countplot kelas target dengan jumlah dan persentase.
# 2. Buat histogram empat fitur dalam layout 2 x 2 dengan bins=20.
# 3. Buat boxplot DO per target. Hitung IQR DO per kelas.
# 4. Buat scatter plot pH vs Suhu dengan warna kelas.
# 5. Buat heatmap fitur dan target dengan skala -1 sampai 1; temukan korelasi
#    absolut terbesar terhadap target dan jelaskan keterbatasannya.
# 6. Buat histogram Kekeruhan per target dengan common_norm=False.
# 7. Buat pairplot khusus pH, Suhu dan DO, menggunakan histogram di diagonal.
# 8. Buat grafik proporsi target 1 berdasarkan interval DO. Sertakan n per bar.
# 9. Gunakan IQR untuk menghitung jumlah outlier fitur pada training.
#    Apakah outlier harus dihapus? Berikan alasan.
# 10. Tulis minimal tiga insight berbasis angka beserta tindakan lanjutan.
#
# Bonus: simpan grafik ke PNG dengan dpi=150. Jangan menimpa CSV asli.
# Ubah TAMPILKAN_JAWABAN=True untuk melihat contoh kunci jawaban.

if TAMPILKAN_JAWABAN:
    print('\n========== JAWABAN LATIHAN PERTEMUAN 7 ==========')

    # 1. Countplot (menghitung jumlah baris setiap kategori).
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sns.countplot(data=train, x=TARGET, hue=TARGET, order=[0, 1],
                  hue_order=[0, 1], palette=PALET,
                  dodge=False, ax=ax)
    if ax.get_legend() is not None:
        ax.get_legend().remove()
    for bar in ax.patches:
        n = int(bar.get_height())
        if n > 0:
            ax.text(bar.get_x()+bar.get_width()/2, n+5,
                    f'{n} ({n/len(train)*100:.1f}%)', ha='center')
    ax.set_ylim(0, jumlah.max()*1.2)
    ax.set_title('Latihan 1 - Distribusi kelas training')
    ax.set_ylabel('Jumlah')
    finalisasi(fig, 'latihan_01_countplot.png')

    # 2. Histogram 2 x 2 dengan dua puluh bin.
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    fig.suptitle('Latihan 2 - Histogram 20 bin')
    for ax, c in zip(axes.flatten(), FITUR):
        sns.histplot(data=train, x=c, bins=20, ax=ax)
        ax.set_title(c)
        ax.set_ylabel('Jumlah')
    finalisasi(fig, 'latihan_02_histogram.png')

    # 3. Boxplot DO per kelas + perhitungan IQR.
    fig, ax = plt.subplots(figsize=(6.5, 5))
    sns.boxplot(data=train, x=TARGET, y='DO', hue=TARGET,
                palette=PALET, hue_order=[0, 1],
                dodge=False, ax=ax)
    if ax.get_legend() is not None:
        ax.get_legend().remove()
    ax.set_title('Latihan 3 - DO menurut target')
    finalisasi(fig, 'latihan_03_boxplot.png')

    q1_do = train.groupby(TARGET)['DO'].quantile(0.25)
    q3_do = train.groupby(TARGET)['DO'].quantile(0.75)
    print('3. IQR DO per kelas:', (q3_do-q1_do).round(3).to_dict())

    # 4. Scatter pH vs Suhu.
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.scatterplot(data=train, x='pH', y='Suhu', hue=TARGET,
                    hue_order=[0, 1], palette=PALET, alpha=0.6, ax=ax)
    ax.set_title('Latihan 4 - pH dan Suhu')
    finalisasi(fig, 'latihan_04_scatter.png')

    # 5. Heatmap dan korelasi absolut terbesar.
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(train[FITUR + [TARGET]].corr(), annot=True, fmt='.2f',
                cmap='RdBu_r', vmin=-1, vmax=1, center=0, ax=ax)
    ax.set_title('Latihan 5 - Matriks korelasi')
    finalisasi(fig, 'latihan_05_heatmap.png')
    terbesar = r.abs().idxmax()
    print('5. Korelasi terbesar:', terbesar, '| r =', round(r[terbesar], 3))
    print('   Hanya asosiasi linear, bukan bukti fitur paling penting.')

    # 6. Distribusi Kekeruhan per kelas tanpa dominasi jumlah kelas mayoritas.
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.histplot(data=train, x='Kekeruhan', hue=TARGET, hue_order=[0, 1],
                 palette=PALET, stat='probability', common_norm=False,
                 common_bins=True, element='step', fill=False, bins=15, ax=ax)
    ax.set_title('Latihan 6 - Distribusi Kekeruhan per kelas')
    ax.set_ylabel('Proporsi dalam kelas')
    finalisasi(fig, 'latihan_06_histogram_kelas.png')

    # 7. Pairplot tiga fitur yang dipilih.
    grid = sns.pairplot(train, vars=['pH', 'Suhu', 'DO'], hue=TARGET,
                        hue_order=[0, 1], palette=PALET,
                        corner=True, diag_kind='hist', height=2.2,
                        plot_kws={'alpha': 0.5, 's': 16})
    grid.fig.suptitle('Latihan 7 - Pairplot tiga fitur')
    finalisasi(grid.fig, 'latihan_07_pairplot.png')

    # 8. Interval DO mencakup rentang training pada dataset asli.
    batas_do = [2, 4, 6, 8, 10]
    if not train['DO'].between(batas_do[0], batas_do[-1]).all():
        raise ValueError('Sesuaikan interval DO untuk dataset baru.')
    ringkasan_do = proporsi_per_interval(train, 'DO', batas_do)
    plot_proporsi(ringkasan_do, 'Latihan 8 - Proporsi Target 1 menurut DO',
                  'latihan_08_proporsi_do.png')
    print('8. Proporsi Target 1 menurut DO:\n', ringkasan_do.round(2))

    # 9. IQR dan kandidat outlier.
    print('9. Kandidat outlier per fitur:', mask_outlier.sum().to_dict())
    print('   Tidak otomatis dihapus: periksa apakah kesalahan atau nilai valid.')

    # 10. Contoh tiga insight yang didukung angka.
    print('10. Contoh insight untuk presentasi:')
    print(f' a. Target 1 hanya {persen[1]:.2f}% pada training; evaluasi harus')
    print('    menyertakan recall/F1, bukan accuracy saja.')
    print(f' b. Kandidat outlier IQR berjumlah {mask_outlier.any(axis=1).sum()} baris;')
    print('    pertahankan data jika tidak ada alasan sah untuk menghapus.')
    best_interval = ringkasan_suhu['Proporsi_1'].idxmax()
    print(f' c. Interval suhu {best_interval} memiliki proporsi Target 1')
    print(f'    {ringkasan_suhu.loc[best_interval, "Proporsi_1"]:.2f}%; uji kandidat')
    print('    threshold berdasarkan Gini/Entropy, bukan menetapkan dari grafik.')

    if SIMPAN_GRAFIK:
        print('Bonus: PNG latihan tersimpan dengan dpi 150.')

# plt.show() menampilkan semua grafik yang dibuat. Tutup jendela untuk selesai.
# Jika banyak jendela, set TAMPILKAN_GRAFIK=False dan SIMPAN_GRAFIK=True
# untuk membuka grafik PNG satu per satu dari folder latihan.
if TAMPILKAN_GRAFIK:
    plt.show()

# Pertemuan berikutnya: Konsep dan matematika Decision Tree, meliputi
# Gini Impurity, Entropy, Information Gain dan pencarian threshold terbaik.
