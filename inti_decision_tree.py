# VERSI INTI untuk dihafal: EDA -> preprocessing -> Decision Tree -> metrik -> GUI.
# Bisa untuk CSV apa pun dan 2 kelas atau lebih. Jalankan: python inti_decision_tree.py
# Penanda TAHAP I-IV mengikuti kisi-kisi LKS AI Jatim 2026 (cari kata "TAHAP").
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tkinter as tk
from tkinter import ttk, filedialog, messagebox


# ========== TAHAP I: EDA ==========
# Struktur data, statistik deskriptif, outlier, distribusi, korelasi, dan grafik.
def ke_angka(kolom):
    """Teks salah dan inf menjadi NaN. Dipakai juga di Tahap II."""
    return pd.to_numeric(kolom, errors='coerce').replace([np.inf, -np.inf], np.nan)


def eda(df, target):
    """Buat grafik EDA (ditampilkan dengan plt.show) dan kembalikan ringkasan teksnya."""
    angka = df.apply(ke_angka)
    angka = angka.loc[:, angka.notna().sum() >= 0.9 * df.notna().sum()]  # kolom angka saja
    fitur = angka.columns.drop(target, errors='ignore')
    kelas = df[target].convert_dtypes().astype(str)

    q1, q3 = angka[fitur].quantile(0.25), angka[fitur].quantile(0.75)
    jarak = 1.5 * (q3 - q1)  # outlier menurut aturan IQR
    struktur = pd.DataFrame({'tipe': df.dtypes, 'kosong': df.isna().sum(), 'unik': df.nunique()})
    statistik = angka[fitur].describe().T.assign(
        outlier=((angka[fitur] < q1 - jarak) | (angka[fitur] > q3 + jarak)).sum(),
        teks_salah=(df[fitur].notna() & angka[fitur].isna()).sum())

    urut = np.unique(kelas.dropna())  # urutan kelas di grafik: 0, 1, 2
    plt.close('all')
    _, (kiri, kanan) = plt.subplots(1, 2, figsize=(12, 5), layout='constrained')
    sns.countplot(x=kelas, order=urut, ax=kiri)  # distribusi kelas
    sns.heatmap(angka.corr(), annot=True, fmt='.2f', cmap='coolwarm', ax=kanan)  # korelasi
    angka[fitur].hist(bins=20, figsize=(11, 7))  # distribusi fitur
    plt.tight_layout()
    _, sumbu = plt.subplots((len(fitur) + 2) // 3, 3, figsize=(11, 7),
                            squeeze=False, layout='constrained')
    for c, ax in zip(fitur, sumbu.flat):
        sns.boxplot(x=kelas, y=angka[c], order=urut, ax=ax)  # outlier dan beda antarkelas
    for ax in sumbu.flat[len(fitur):]:
        ax.remove()  # buang kotak kosong

    return (f'\n{len(df)} baris, {df.shape[1]} kolom, duplikat: {df.duplicated().sum()}\n\n'
            f'{struktur.to_string()}\n\n{statistik.round(2).to_string()}\n\n'
            f'Jumlah per kelas:\n{kelas.value_counts().to_string()}\n\n'
            f'Rata-rata per kelas:\n{angka[fitur].groupby(kelas).mean().round(2).T.to_string()}')


# ========== TAHAP II: REPRESENTASI MASALAH (Data Pre-processing) ==========
# Ada: missing value, encoding, split. Hapus duplikat ada di Model.__init__.
# Belum ada: normalisasi (tree tidak memerlukannya), feature engineering/selection,
# data augmentation.
def split(y, rasio_test, seed=42):
    """Stratified split: tiap kelas diacak lalu dipotong sesuai rasio."""
    rng = np.random.default_rng(seed)
    train, test = [], []
    for k in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == k))
        n = int(round(len(idx) * rasio_test))
        test += list(idx[:n])
        train += list(idx[n:])
    return np.array(train), np.array(test)


def siapkan(train, lain):
    """Semua keputusan (tipe kolom, median, kategori) dipelajari dari train saja."""
    A, B = [], []
    for c in train.columns:
        a = ke_angka(train[c])
        if a.notna().sum() >= 0.9 * train[c].notna().sum():  # kolom angka
            b = ke_angka(lain[c])
            median = a.median() if a.notna().any() else 0
            A.append(a.fillna(median))
            B.append(b.fillna(median))
        else:  # kolom teks: one-hot, kategori baru menjadi 0 semua
            a = pd.get_dummies(train[c], prefix=c)
            A.append(a)
            B.append(pd.get_dummies(lain[c], prefix=c).reindex(columns=a.columns, fill_value=0))
    return pd.concat(A, axis=1).to_numpy(float), pd.concat(B, axis=1).to_numpy(float)


# ========== TAHAP III: PROBLEM SOLVING (Machine Learning: Decision Tree) ==========
def impurity(jumlah, kriteria):
    """jumlah: banyak data per kelas, satu baris per node."""
    p = jumlah / jumlah.sum(axis=-1, keepdims=True)
    if kriteria == 'gini':
        return 1 - (p ** 2).sum(axis=-1)
    return -(p * np.log2(np.where(p > 0, p, 1))).sum(axis=-1)


def buat_tree(X, y, K, kriteria='gini', max_depth=5, min_leaf=1, depth=0):
    """Node = (fitur, batas, kiri, kanan). Leaf = nomor kelas."""
    total = np.bincount(y, minlength=K)
    mayoritas = int(total.argmax())
    if depth >= max_depth or total.max() == len(y):
        return mayoritas

    terbaik, gain_terbaik = None, 1e-12
    n_kiri = np.arange(1, len(y))
    n_kanan = len(y) - n_kiri
    for j in range(X.shape[1]):
        urut = np.argsort(X[:, j])
        x = X[urut, j]
        kiri = np.cumsum(np.eye(K)[y[urut]], axis=0)[:-1]  # jumlah kelas di kiri
        gain = impurity(total, kriteria) - (
            n_kiri * impurity(kiri, kriteria) +
            n_kanan * impurity(total - kiri, kriteria)) / len(y)
        boleh = (x[1:] > x[:-1]) & (n_kiri >= min_leaf) & (n_kanan >= min_leaf)
        gain = np.where(boleh, gain, -1)
        if len(gain) and gain.max() > gain_terbaik:
            i = gain.argmax()
            gain_terbaik, terbaik = gain[i], (j, (x[i] + x[i + 1]) / 2)

    if terbaik is None:
        return mayoritas
    j, batas = terbaik
    m = X[:, j] <= batas
    opsi = (K, kriteria, max_depth, min_leaf, depth + 1)
    return (j, batas, buat_tree(X[m], y[m], *opsi), buat_tree(X[~m], y[~m], *opsi))


def prediksi(tree, X):
    hasil = []
    for baris in X:
        node = tree
        while isinstance(node, tuple):
            j, batas, kiri, kanan = node
            node = kiri if baris[j] <= batas else kanan
        hasil.append(node)
    return np.array(hasil)


# ========== TAHAP IV: EVALUASI MODEL (confusion matrix, precision, recall, F1) ==========
def evaluasi(y, p, K):
    cm = np.zeros((K, K), dtype=int)  # baris = aktual, kolom = prediksi
    np.add.at(cm, (y, p), 1)
    benar = np.diag(cm)
    precision = benar / np.maximum(cm.sum(axis=0), 1)
    recall = benar / np.maximum(cm.sum(axis=1), 1)
    f1 = 2 * benar / np.maximum(cm.sum(axis=0) + cm.sum(axis=1), 1)
    return {'cm': cm, 'accuracy': benar.sum() / cm.sum(),
            'precision': precision, 'recall': recall, 'f1': f1, 'f1_macro': f1.mean()}


# ========== ALUR MODEL: menyambung TAHAP II, III, IV ==========
class Model:
    def __init__(self, df, target, rasio_test=0.2, seed=42):
        # [TAHAP II] hapus duplikat, encoding target, split train/validation/test.
        df = df.drop_duplicates().dropna(subset=[target]).reset_index(drop=True)
        self.kelas, y = np.unique(df[target].convert_dtypes().astype(str), return_inverse=True)
        X, self.K = df.drop(columns=target), len(self.kelas)
        tr, te = split(y, rasio_test, seed)
        fit, val = split(y[tr], 0.2, seed + 1)  # validation diambil dari train
        self.train, self.y_train = X.iloc[tr], y[tr]
        self.test, self.y_test = X.iloc[te], y[te]
        self.X_fit, self.X_val = siapkan(self.train.iloc[fit], self.train.iloc[val])
        self.y_fit, self.y_val = self.y_train[fit], self.y_train[val]

    # [TAHAP IV] mencoba berbagai skenario untuk mencari model paling optimal.
    def coba(self, kriteria, max_depth, min_leaf):
        """Nilai satu kombinasi parameter di validation."""
        tree = buat_tree(self.X_fit, self.y_fit, self.K, kriteria, max_depth, min_leaf)
        return evaluasi(self.y_val, prediksi(tree, self.X_val), self.K)['f1_macro']

    def cari_terbaik(self):
        opsi = [(k, d, l) for d in range(2, 11) for l in (1, 5, 10) for k in ('gini', 'entropy')]
        return max(opsi, key=lambda o: self.coba(*o))  # seri: depth terkecil

    # [TAHAP III + IV] latih model final, lalu evaluasi di data test.
    def final(self, kriteria, max_depth, min_leaf):
        """Latih ulang di seluruh train, lalu uji di test."""
        X, X_test = siapkan(self.train, self.test)
        self.tree = buat_tree(X, self.y_train, self.K, kriteria, max_depth, min_leaf)
        return evaluasi(self.y_test, prediksi(self.tree, X_test), self.K)

    # [TAHAP III] prediksi data baru dengan model final.
    def tebak(self, nilai):
        baris = pd.DataFrame([nilai], columns=self.train.columns)
        X = siapkan(self.train, baris)[1]
        return self.kelas[prediksi(self.tree, X)[0]]


# ========== GUI: dinilai di TAHAP IV ("Optimasi Model dengan GUI") ==========
class Aplikasi:
    def __init__(self, root):
        self.root, self.df, self.model = root, None, None
        root.title('Klasifikasi Decision Tree')
        root.report_callback_exception = lambda jenis, e, tb: messagebox.showerror('Error', str(e))

        atas = ttk.Frame(root, padding=8)
        atas.pack(fill='x')
        ttk.Button(atas, text='Pilih CSV', command=self.pilih).grid(row=0, column=0)
        self.target = self.isian(atas, 0, 1, 'Target', ttk.Combobox)
        self.rasio = self.isian(atas, 0, 3, 'Rasio test', nilai='0.2')
        self.kriteria = self.isian(atas, 1, 1, 'Kriteria', ttk.Combobox, 'gini')
        self.kriteria['values'] = ['gini', 'entropy']
        self.depth = self.isian(atas, 1, 3, 'Max depth', nilai='5')
        self.leaf = self.isian(atas, 1, 5, 'Min leaf', nilai='1')

        tombol = ttk.Frame(root, padding=8)
        tombol.pack(fill='x')
        for teks, aksi in [('1. EDA', self.tampil_eda), ('2. Coba parameter', self.coba),
                           ('3. Cari terbaik', self.cari), ('4. Evaluasi test', self.final)]:
            ttk.Button(tombol, text=teks, command=aksi).pack(side='left', padx=4)

        self.log = tk.Text(root, width=100, height=18, font=('Consolas', 10))
        self.log.pack(fill='both', expand=True, padx=8)
        self.form = ttk.Frame(root, padding=8)
        self.form.pack(fill='x')

    def isian(self, induk, baris, kolom, label, jenis=ttk.Entry, nilai=''):
        ttk.Label(induk, text=label).grid(row=baris, column=kolom, padx=4)
        w = jenis(induk, width=12)
        w.insert(0, nilai)
        w.grid(row=baris, column=kolom + 1, pady=2)
        return w

    def tulis(self, teks):
        self.log.insert('end', teks + '\n')
        self.log.see('end')

    def pilih(self):
        path = filedialog.askopenfilename(filetypes=[('CSV', '*.csv')])
        if path:
            self.muat(path)

    def muat(self, path):
        self.df, self.model = pd.read_csv(path), None
        self.target['values'] = list(self.df.columns)
        self.target.set(self.df.columns[-1])  # biasanya target di kolom terakhir
        # [TAHAP I] EDA ringkas: jumlah baris, duplikat, data kosong.
        self.tulis(f'{len(self.df)} baris | duplikat: {self.df.duplicated().sum()} | '
                   f'kosong: {self.df.isna().sum().sum()}')

    # [TAHAP I] ringkasan lengkap di kotak teks, grafik di jendela terpisah.
    def tampil_eda(self):
        if self.df is None:
            raise ValueError('Pilih CSV dulu.')
        awal = self.log.index('end-1c')
        self.tulis(eda(self.df, self.target.get()))
        self.log.yview(awal)  # tampilkan dari awal ringkasan
        plt.show(block=False)

    def siap(self):
        """Buat model sekali per kombinasi target dan rasio."""
        if self.df is None:
            raise ValueError('Pilih CSV dulu.')
        kunci = (self.target.get(), float(self.rasio.get()))
        if self.model is None or self.kunci != kunci:
            self.model, self.kunci = Model(self.df, *kunci), kunci
            for w in self.form.winfo_children():
                w.destroy()
        return self.model

    def parameter(self):
        return self.kriteria.get(), int(self.depth.get()), int(self.leaf.get())

    def coba(self):
        skor = self.siap().coba(*self.parameter())
        self.tulis(f'{self.parameter()} -> F1 macro validation: {skor:.4f}')

    def cari(self):
        kriteria, depth, leaf = self.siap().cari_terbaik()
        for w, v in [(self.kriteria, kriteria), (self.depth, depth), (self.leaf, leaf)]:
            w.delete(0, 'end')
            w.insert(0, v)
        self.coba()

    def final(self):
        m = self.siap()
        h = m.final(*self.parameter())
        # Parameter jangan diubah lagi setelah melihat hasil test.
        self.tulis(f'\nHASIL TEST {self.parameter()}\nKelas: {list(m.kelas)}')
        self.tulis(f'Confusion matrix (baris aktual, kolom prediksi):\n{h["cm"]}')
        for i, k in enumerate(m.kelas):
            self.tulis(f'{k:>10}  precision {h["precision"][i]:.3f}  '
                       f'recall {h["recall"][i]:.3f}  f1 {h["f1"][i]:.3f}')
        self.tulis(f'Accuracy {h["accuracy"]:.3f} | F1 macro {h["f1_macro"]:.3f}')
        self.buat_form()

    def buat_form(self):
        """Form prediksi mengikuti kolom dataset."""
        for w in self.form.winfo_children():
            w.destroy()
        isi = [self.isian(self.form, i // 3, i % 3 * 2, c) for i, c in enumerate(self.model.train.columns)]
        ttk.Button(self.form, text='Prediksi', command=lambda: self.tulis(
            'Prediksi: ' + self.model.tebak([w.get() for w in isi]))).grid(row=len(isi), column=0)


if __name__ == '__main__':
    root = tk.Tk()
    Aplikasi(root)
    root.mainloop()
