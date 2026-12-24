# -*- coding: utf-8 -*-
# =====================================================================
# PERTEMUAN 12 - GUI OPTIMASI DECISION TREE DENGAN TKINTER
# Persiapan LKS AI Dikmen Jawa Timur 2026
# =====================================================================
# TUJUAN: membuat antarmuka untuk pemuatan dataset, eksperimen parameter,
# pemilihan model, prediksi satu sampel, dan evaluasi model final.
#
# Siapkan dalam folder yang sama:
#   pertemuan_12_gui_decision_tree.py
#   pertemuan_11_evaluasi_decision_tree.py
#   pertemuan_10_optimasi_decision_tree.py
#   dataset_water_quality.csv
# Jalankan: python pertemuan_12_gui_decision_tree.py
# Library: Tkinter, NumPy, Pandas (tanpa Scikit-learn dan internet).
# Kisi-kisi mencantumkan optimasi model dengan GUI. Tampilan dan alur ini
# adalah rancangan latihan, bukan template resmi yang harus ditiru juri.
# Jangan membawa materi atau source siap pakai ke komputer saat lomba.

from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import pandas as pd
import pertemuan_10_optimasi_decision_tree as dt
from pertemuan_11_evaluasi_decision_tree import evaluasi, laporan_per_kelas

FOLDER = Path(__file__).resolve().parent
DATASET_DEFAULT = Path('dataset_water_quality.csv')  # path relatif terhadap folder terminal
TAMPILKAN_JAWABAN = False
# Tetapkan rasio/metrik SEBELUM eksperimen; ikuti instruksi juri saat lomba.
TEST_RATIO = dt.TEST_RATIO                 # 20% seluruh dataset
VAL_RATIO = dt.VAL_RATIO                   # 20% development
METRIK = dt.METRIK_OPTIMASI                 # f1 kelas 1 (default)
FITUR = dt.FITUR
TARGET = dt.TARGET


# =====================================================================
# 1. FUNDAMENTAL TKINTER (contoh minimal, baca dan coba dari file kosong)
# =====================================================================
# root = tk.Tk()                       # membuat jendela utama
# root.title('Contoh GUI')
# nama = tk.StringVar()                # menyimpan state input/output
# ttk.Entry(root, textvariable=nama).pack()
# hasil = tk.StringVar(value='')
# def klik():                         # fungsi CALLBACK dieksekusi saat klik
#     hasil.set('Halo ' + nama.get())  # get() membaca, set() mengubah isi
# ttk.Button(root, text='OK', command=klik).pack()
# ttk.Label(root, textvariable=hasil).pack()
# root.mainloop()                      # event loop: menunggu interaksi
#
# PENTING: command=klik, bukan command=klik(). Yang pertama menyerahkan
# referensi fungsi, yang kedua memanggil fungsi saat widget dibuat.
# ttk memberi widget bertema sistem operasi. Frame mengelompokkan widget.
# grid(row=..., column=...) menempatkan widget berdasarkan baris/kolom.
# pack() menempatkan widget secara berurutan. Jangan mencampur grid dan
# pack pada anak-anak dari parent yang sama; parent berbeda boleh.
# Notebook = kumpulan tab; Treeview = tabel; Combobox = pilihan dropdown.
# messagebox = feedback kesalahan/konfirmasi; filedialog = memilih file.
# =====================================================================
# 2. PEMISAHAN LOGIC MODEL DARI GUI
# =====================================================================
# Widget hanya mengumpulkan input dan menampilkan output. Class SesiModel
# menangani dataset, training, pemilihan model, dan testing. Dengan ini,
# algoritma/model dapat diuji tanpa membuka jendela Tkinter.
#
# Rumus yang dipakai kembali dari materi 10 & 11:
# Gini = 1 - sum(p_k**2)
# Entropy = -sum(p_k*log2(p_k)), dengan 0*log2(0) dianggap 0
# Gain = impurity_parent - (n_left/n)*I_left - (n_right/n)*I_right
# Accuracy = (TP+TN)/(TP+TN+FP+FN)
# Precision = TP/(TP+FP); Recall = TP/(TP+FN)
# F1 = 2*Precision*Recall/(Precision+Recall) = 2*TP/(2*TP+FP+FN)
#
# Alur GUI: muat CSV -> fit/validation -> bandingkan parameter -> pilih
# model dengan validation -> kunci -> test SEKALI -> tampilkan evaluasi.
# Tidak ada prediksi test sebelum finalisasi dan tidak ada tuning setelah
# testing. Membuka ulang program tidak membuat test lama independen lagi.
#
# Karena dataset Water Quality sudah numerik bersih, hanya pemeriksaan
# schema, nilai finite, label biner dan duplikat yang diperlukan di sini.
# Gunakan preprocessing sesuai dataset lomba; fit transformasi dari fit.


def baca_input_fitur(teks):
    """Entry mengembalikan string. Konversi ke float, validasi, buat X 2D."""
    if len(teks) != len(FITUR):
        raise ValueError(f'Harus ada {len(FITUR)} nilai fitur.')
    angka = []
    for nama, isi in zip(FITUR, teks):
        try:
            nilai = float(isi)
        except (ValueError, TypeError) as exc:
            raise ValueError(f'{nama} harus berupa angka (gunakan titik desimal).') from exc
        if not np.isfinite(nilai):
            raise ValueError(f'{nama} tidak boleh NaN atau infinity.')
        angka.append(nilai)
    return np.array([angka], dtype=float)  # shape (1, 4), bukan (4,)


def baca_parameter(criterion, depth, min_split, min_leaf):
    """Entry berisi string, ubah menjadi tipe hyperparameter yang tepat."""
    try:
        # 'None' berarti tanpa batas depth. Depth 0 berarti hanya root.
        max_depth = None if depth.strip().lower() == 'none' else int(depth)
        params = dict(criterion=criterion, max_depth=max_depth,
                      min_samples_split=int(min_split), min_samples_leaf=int(min_leaf))
    except ValueError as exc:
        raise ValueError('Depth: bilangan bulat/None; minimum split/leaf: bilangan bulat.') from exc
    # Constructor model pertemuan 10 memvalidasi seluruh parameter.
    dt.DecisionTree(**params)
    return params


class SesiModel:
    def __init__(self):
        self.data = None
        self.best = None  # tuple (nama, model, ringkasan skor)
        self.riwayat = []
        self.terkunci = False
        self.hasil_test = None

    def _boleh_tuning(self):
        if self.terkunci:
            raise RuntimeError('Model sudah dikunci. Tidak boleh tuning memakai hasil testing.')
        if self.data is None:
            raise RuntimeError('Muat dataset terlebih dahulu.')

    def muat(self, path):
        if self.terkunci:
            raise RuntimeError('Sesi testing final tidak dapat diubah.')
        df = pd.read_csv(path)
        kurang = [c for c in FITUR + [TARGET] if c not in df.columns]
        if kurang:
            raise ValueError('Kolom belum tersedia: ' + ', '.join(kurang))
        df = df[FITUR + [TARGET]].copy().apply(pd.to_numeric, errors='raise')
        if not np.isfinite(df.to_numpy(dtype=float)).all():
            raise ValueError('Ada nilai missing/NaN/infinity. Lakukan preprocessing dahulu.')
        if set(df[TARGET].unique()) != {0, 1}:
            raise ValueError('Target harus memiliki kelas 0 dan 1.')
        df = df.drop_duplicates().reset_index(drop=True)
        df[TARGET] = df[TARGET].astype(int)
        # Fungsi split yang sama dengan pertemuan 10, bukan split baru.
        development, test = dt.stratified_split(df, TEST_RATIO, dt.SEED)
        fit, val = dt.stratified_split(development, VAL_RATIO, dt.SEED_VALIDATION)
        assert not len(fit.index.intersection(val.index))
        assert not len(fit.index.intersection(test.index))
        assert not len(val.index.intersection(test.index))
        assert len(fit) + len(val) + len(test) == len(df)
        # Baru reset sesi kalau dataset benar-benar berhasil dimuat.
        self.data = (fit, val, test)
        self.best = None
        self.riwayat.clear()
        self.hasil_test = None
        return len(fit), len(val), len(test)

    def _fit_val(self):
        fit, val, _ = self.data
        return (fit[FITUR].to_numpy(dtype=float), fit[TARGET].to_numpy(dtype=int),
                val[FITUR].to_numpy(dtype=float), val[TARGET].to_numpy(dtype=int))

    def _catat(self, nama, model, row):
        # Ranking dari pertemuan 10: skor validation tertinggi, node lebih
        # sedikit jika seri, lalu accuracy dan depth. TEST tidak dilibatkan.
        self.riwayat.append({'metode': nama, **row})
        if self.best is None or dt.ranking(row) > dt.ranking(self.best[2]):
            self.best = (nama, model, row)

    def latih(self, params, pruning=False):
        self._boleh_tuning()
        X_fit, y_fit, X_val, y_val = self._fit_val()
        model = dt.DecisionTree(**params).fit(X_fit, y_fit)
        if pruning:
            dt.post_prune(model, X_val, y_val, METRIK)
        row = dt.ringkasan_model(model, X_fit, y_fit, X_val, y_val, METRIK)
        self._catat('Manual + pruning' if pruning else 'Manual', model, row)
        return row

    def grid_search(self):
        self._boleh_tuning()
        X_fit, y_fit, X_val, y_val = self._fit_val()
        # Tiga pendekatan persis seperti materi 10. Tabel GUI menampilkan
        # baseline, kandidat grid terbaik, dan post-pruning; bukan semua 48.
        baseline = dt.DecisionTree(criterion='gini').fit(X_fit, y_fit)
        row = dt.ringkasan_model(baseline, X_fit, y_fit, X_val, y_val, METRIK)
        pre, row_pre, tabel = dt.grid_search(X_fit, y_fit, X_val, y_val, METRIK)
        post = dt.DecisionTree(criterion='gini').fit(X_fit, y_fit)
        dt.post_prune(post, X_val, y_val, METRIK)
        row_post = dt.ringkasan_model(post, X_fit, y_fit, X_val, y_val, METRIK)
        self._catat('Baseline', baseline, row)
        self._catat('Grid terbaik', pre, row_pre)
        self._catat('Post-pruning', post, row_post)
        return len(tabel)

    def prediksi(self, teks):
        if self.best is None:
            raise RuntimeError('Latih model terlebih dahulu.')
        X = baca_input_fitur(teks)
        model = self.best[1]
        label = int(model.predict(X)[0])
        # Telusuri tree untuk menerangkan alasan prediksi dari root ke leaf.
        node = model.tree
        jalur = []
        while not node['is_leaf']:
            j, t = node['feature'], node['threshold']
            kiri = X[0, j] <= t
            jalur.append(f'{FITUR[j]} = {X[0,j]:g} {"<=" if kiri else ">"} {t:.4g}')
            node = node['left'] if kiri else node['right']
        jalur.append(f'Leaf kelas {label} | {node["samples"]} sampel fit')
        # Peringatan ekstrapolasi: bandingkan dengan rentang data FIT saja.
        fit = self.data[0][FITUR]
        di_luar = [nama for j, nama in enumerate(FITUR)
                   if X[0, j] < fit[nama].min() or X[0, j] > fit[nama].max()]
        return label, jalur, di_luar

    def test_final(self):
        if self.best is None:
            raise RuntimeError('Belum ada model terpilih.')
        if self.terkunci:
            raise RuntimeError('Testing final sudah dijalankan/dikunci.')
        # Setelah ini semua fit, pruning, pemuatan data baru dilarang dalam
        # sesi ini. Jangan mengubah parameter karena skor testing rendah.
        self.terkunci = True
        test = self.data[2]
        y_test = test[TARGET].to_numpy(dtype=int)
        y_pred = self.best[1].predict(test[FITUR].to_numpy(dtype=float))
        self.hasil_test = evaluasi(y_test, y_pred)
        return self.hasil_test


# =====================================================================
# 3. IMPLEMENTASI GUI
# =====================================================================
# Class Aplikasi menyimpan widget dan sebuah SesiModel. Method callback
# mengambil nilai widget -> validasi -> memanggil logic -> refresh GUI.
# Model tidak bergantung pada widget. Semua operasi Tkinter pada main thread.
# Training sinkron cukup untuk contoh 750 data; untuk data besar perlu
# desain worker/background yang aman, bukan topik wajib latihan ini.


class Aplikasi:
    def __init__(self, root):
        self.root = root
        self.sesi = SesiModel()
        root.title('Water Quality | Decision Tree')
        root.geometry('1050x700')
        root.minsize(880, 640)
        style = ttk.Style(root)
        style.configure('Heading.TLabel', font=('TkDefaultFont', 17, 'bold'))
        style.configure('Value.TLabel', font=('TkDefaultFont', 16, 'bold'), foreground='#185e4c')
        style.configure('Treeview', rowheight=25)

        utama = ttk.Frame(root, padding=14)
        utama.pack(fill='both', expand=True)
        ttk.Label(utama, text='Water Quality — Decision Tree', style='Heading.TLabel').pack(anchor='w')
        bar = ttk.Frame(utama)
        bar.pack(fill='x', pady=(10, 8))
        self.btn_muat = ttk.Button(bar, text='Pilih dataset CSV', command=self.pilih_dataset)
        self.btn_muat.pack(side='left')
        self.info_data = tk.StringVar(value='Belum ada dataset')
        ttk.Label(bar, textvariable=self.info_data, wraplength=720).pack(side='left', padx=12, fill='x', expand=True)
        self.status = tk.StringVar(value='Muat data untuk mulai.')
        ttk.Label(utama, textvariable=self.status, foreground='#1d5f76', wraplength=960).pack(side='bottom', anchor='w', pady=(8, 0))

        self.tabs = ttk.Notebook(utama)
        self.tabs.pack(fill='both', expand=True)
        self.tab_opt = ttk.Frame(self.tabs, padding=12)
        self.tab_pred = ttk.Frame(self.tabs, padding=12)
        self.tab_test = ttk.Frame(self.tabs, padding=12)
        self.tabs.add(self.tab_opt, text='Optimasi / validasi')
        self.tabs.add(self.tab_pred, text='Prediksi sampel')
        self.tabs.add(self.tab_test, text='Evaluasi final')
        self.buat_optimasi()
        self.buat_prediksi()
        self.buat_testing()
        self.refresh()
        if DATASET_DEFAULT.is_file():
            self.muat_dataset(DATASET_DEFAULT)

    def buat_optimasi(self):
        frame = ttk.LabelFrame(self.tab_opt, text='Hyperparameter', padding=10)
        frame.pack(fill='x')
        self.criterion = tk.StringVar(value='gini')
        self.depth = tk.StringVar(value='4')
        self.min_split = tk.StringVar(value='2')
        self.min_leaf = tk.StringVar(value='5')
        self.pruning = tk.BooleanVar(value=False)
        field = [('Criterion', self.criterion), ('Max depth (int/None)', self.depth),
                 ('Min samples split', self.min_split), ('Min samples leaf', self.min_leaf)]
        self.kontrol_tuning = []
        for j, (label, var) in enumerate(field):
            ttk.Label(frame, text=label).grid(row=0, column=j, sticky='w', padx=5)
            if j == 0:
                w = ttk.Combobox(frame, textvariable=var, values=['gini', 'entropy'], state='readonly', width=15)
            else:
                w = ttk.Entry(frame, textvariable=var, width=17)
            w.grid(row=1, column=j, sticky='ew', padx=5, pady=4)
            self.kontrol_tuning.append(w)
            frame.columnconfigure(j, weight=1)
        chk = ttk.Checkbutton(frame, text='Post-pruning (validation)', variable=self.pruning)
        chk.grid(row=2, column=0, columnspan=2, sticky='w', padx=5, pady=5)
        self.kontrol_tuning.append(chk)
        self.btn_latih = ttk.Button(frame, text='Latih & bandingkan', command=self.latih)
        self.btn_latih.grid(row=3, column=0, columnspan=2, sticky='ew', padx=5, pady=3)
        self.btn_grid = ttk.Button(frame, text='Grid Search + pruning', command=self.grid_search)
        self.btn_grid.grid(row=3, column=2, columnspan=2, sticky='ew', padx=5, pady=3)

        self.info_best = tk.StringVar(value='Belum ada model. Latih kandidat terlebih dahulu.')
        ttk.Label(self.tab_opt, textvariable=self.info_best, wraplength=900, foreground='#185e4c').pack(anchor='w', pady=10)
        ttk.Label(self.tab_opt, text=f'Riwayat kandidat — pemilihan model menggunakan {METRIK} validation').pack(anchor='w')
        wadah = ttk.Frame(self.tab_opt)
        wadah.pack(fill='both', expand=True, pady=(5, 0))
        cols = [('metode','Metode',130), ('criterion','Criterion',70), ('depth','Max depth',72),
                ('split','Min split',65), ('leaf','Min leaf',65), ('fit','Skor fit',76),
                ('val','Skor val',76), ('accuracy','Acc val',76), ('nodes','Node',52)]
        self.tabel = ttk.Treeview(wadah, columns=[c[0] for c in cols], show='headings', height=7)
        for key, label, width in cols:
            self.tabel.heading(key, text=label)
            self.tabel.column(key, width=width, minwidth=width, anchor='center', stretch=False)
        scroll = ttk.Scrollbar(wadah, orient='vertical', command=self.tabel.yview)
        bar_x = ttk.Scrollbar(wadah, orient='horizontal', command=self.tabel.xview)
        self.tabel.configure(yscrollcommand=scroll.set, xscrollcommand=bar_x.set)
        self.tabel.grid(row=0, column=0, sticky='nsew')
        scroll.grid(row=0, column=1, sticky='ns')
        bar_x.grid(row=1, column=0, sticky='ew')
        wadah.columnconfigure(0, weight=1)
        wadah.rowconfigure(0, weight=1)

    def buat_prediksi(self):
        ttk.Label(self.tab_pred, text='Prediksi satu sampel menggunakan model terbaik dari validasi.').pack(anchor='w', pady=(0, 12))
        form = ttk.LabelFrame(self.tab_pred, text='Input fitur numerik', padding=10)
        form.pack(fill='x')
        self.input_fitur = {}
        for i, nama in enumerate(FITUR):
            var = tk.StringVar()
            self.input_fitur[nama] = var
            ttk.Label(form, text=nama).grid(row=i, column=0, sticky='w', pady=4)
            ttk.Entry(form, textvariable=var, width=25).grid(row=i, column=1, sticky='ew', padx=10, pady=4)
        form.columnconfigure(1, weight=1)
        self.btn_prediksi = ttk.Button(form, text='Prediksi', command=self.prediksi)
        self.btn_prediksi.grid(row=len(FITUR), column=0, sticky='ew', pady=8)
        ttk.Button(form, text='Kosongkan', command=self.reset_prediksi).grid(row=len(FITUR), column=1, sticky='w', padx=10)
        self.hasil_prediksi = tk.StringVar(value='Belum ada prediksi')
        ttk.Label(self.tab_pred, textvariable=self.hasil_prediksi, style='Value.TLabel').pack(anchor='w', pady=(15, 5))
        self.detail_prediksi = tk.StringVar(value='Arti kelas 0/1 mengikuti definisi target pada soal.')
        ttk.Label(self.tab_pred, textvariable=self.detail_prediksi, wraplength=820, justify='left').pack(anchor='w')

    def buat_testing(self):
        ttk.Label(self.tab_test, text='Evaluasi model yang telah dipilih berdasarkan validation.', wraplength=800).pack(anchor='w')
        self.btn_test = ttk.Button(self.tab_test, text='Kunci model & evaluasi testing', command=self.test_final)
        self.btn_test.pack(anchor='w', pady=10)
        self.info_test = tk.StringVar(value='Testing belum digunakan. Selesaikan optimasi terlebih dahulu.')
        ttk.Label(self.tab_test, textvariable=self.info_test, wraplength=860).pack(anchor='w')
        panel = ttk.Frame(self.tab_test)
        panel.pack(fill='both', expand=True, pady=10)
        kiri = ttk.LabelFrame(panel, text='Confusion Matrix (baris aktual, kolom prediksi)', padding=10)
        kiri.pack(side='left', fill='both', expand=True, padx=(0, 10))
        kanan = ttk.LabelFrame(panel, text='Metrik testing', padding=10)
        kanan.pack(side='left', fill='both', expand=True)
        self.cm_vars = {}
        for i in range(2):
            ttk.Label(kiri, text=f'Aktual {i}').grid(row=i+1, column=0, padx=5, pady=6, sticky='w')
            ttk.Label(kiri, text=f'Prediksi {i}').grid(row=0, column=i+1, padx=5, pady=6)
        for i in range(2):
            for j in range(2):
                var = tk.StringVar(value='—')
                self.cm_vars[i, j] = var
                # Hijau untuk tepat (diagonal), oranye untuk kesalahan.
                tk.Label(kiri, textvariable=var, bg='#e1f2e9' if i==j else '#fde7dc',
                         fg='#163c32' if i==j else '#8b3e24', font=('TkDefaultFont', 13, 'bold'),
                         width=10, height=3).grid(row=i+1, column=j+1, padx=3, pady=3, sticky='nsew')
        self.metrik_vars = {}
        for i, (key, label) in enumerate([('accuracy','Accuracy'), ('precision','Precision (kelas 1)'),
             ('recall','Recall (kelas 1)'), ('f1','F1-Score (kelas 1)'),
             ('f1_macro','Macro F1'), ('specificity','Specificity'), ('balanced_accuracy','Balanced accuracy')]):
            var = tk.StringVar(value='—')
            self.metrik_vars[key] = var
            ttk.Label(kanan, text=label).grid(row=i, column=0, sticky='w', pady=5)
            ttk.Label(kanan, textvariable=var, style='Value.TLabel' if key=='f1' else 'TLabel').grid(row=i, column=1, sticky='e', padx=10)
        kanan.columnconfigure(1, weight=1)
        self.interpretasi = tk.StringVar(value='')
        ttk.Label(self.tab_test, textvariable=self.interpretasi, wraplength=860).pack(anchor='w')

    # ---------------------------------------------------------------
    # 4. CALLBACK: fungsi dipanggil oleh klik tombol / event pengguna
    # ---------------------------------------------------------------
    def refresh(self):
        # Status widget mengikuti state, tetapi aturan utama juga dijaga
        # oleh SesiModel, tidak hanya tombol disabled.
        tuning = self.sesi.data is not None and not self.sesi.terkunci
        best = self.sesi.best
        self.btn_muat.configure(state='disabled' if self.sesi.terkunci else 'normal')
        for w in self.kontrol_tuning:
            w.configure(state=('readonly' if w is self.kontrol_tuning[0] else 'normal') if tuning else 'disabled')
        for b in (self.btn_latih, self.btn_grid):
            b.configure(state='normal' if tuning else 'disabled')
        self.btn_prediksi.configure(state='normal' if best else 'disabled')
        self.btn_test.configure(state='normal' if best and not self.sesi.terkunci else 'disabled')
        # Hapus isi tabel lama dan render riwayat dalam urutan eksperimen.
        for iid in self.tabel.get_children():
            self.tabel.delete(iid)
        for row in self.sesi.riwayat:
            self.tabel.insert('', 'end', values=(row['metode'], row['criterion'], row['max_depth'],
                row['min_split'], row['min_leaf'], f"{row['fit_score']:.2%}",
                f"{row['val_score']:.2%}", f"{row['val_accuracy']:.2%}", row['nodes']))
        if best:
            nama, _, r = best
            self.info_best.set(f"Terbaik: {nama} | {r['criterion']} | depth={r['max_depth']} | split={r['min_split']} | "
                               f"leaf={r['min_leaf']} | skor val={r['val_score']:.2%} | {r['nodes']} node")
        else:
            self.info_best.set('Belum ada model. Latih kandidat terlebih dahulu.')

    def pilih_dataset(self):
        path = filedialog.askopenfilename(title='Pilih dataset Water Quality', filetypes=[('CSV', '*.csv')])
        if path:
            self.muat_dataset(path)

    def muat_dataset(self, path):
        try:
            fit, val, test = self.sesi.muat(path)
        except (ValueError, RuntimeError, OSError, pd.errors.ParserError) as exc:
            messagebox.showerror('Gagal memuat dataset', str(exc))
            return
        self.info_data.set(f'{Path(path).name} | Fit {fit} • Val {val} • Test {test}')
        self.status.set('Dataset dimuat. Eksperimen menggunakan data validasi.')
        self.reset_prediksi()
        self.refresh()

    def latih(self):
        try:
            params = baca_parameter(self.criterion.get(), self.depth.get(), self.min_split.get(), self.min_leaf.get())
            self.status.set('Melatih model, harap tunggu...')
            self.root.update_idletasks()  # tampilkan status sebelum komputasi
            r = self.sesi.latih(params, self.pruning.get())
            self.status.set(f"Kandidat selesai: {METRIK} validation {r['val_score']:.2%}.")
            self.reset_prediksi()
            self.refresh()
        except (ValueError, RuntimeError) as exc:
            self.status.set('Eksperimen gagal; periksa parameter.')
            messagebox.showerror('Parameter / model', str(exc))

    def grid_search(self):
        try:
            self.status.set('Mencoba kombinasi grid dan pruning memakai validation...')
            self.root.update_idletasks()
            n = self.sesi.grid_search()
            self.status.set(f'{n} konfigurasi grid diuji; tabel menampilkan 3 pendekatan pembanding.')
            self.reset_prediksi()
            self.refresh()
        except (ValueError, RuntimeError) as exc:
            self.status.set('Grid search gagal.')
            messagebox.showerror('Grid Search', str(exc))

    def reset_prediksi(self):
        for var in self.input_fitur.values():
            var.set('')
        self.hasil_prediksi.set('Belum ada prediksi')
        self.detail_prediksi.set('Arti kelas 0/1 mengikuti definisi target pada soal.')

    def prediksi(self):
        try:
            label, jalur, di_luar = self.sesi.prediksi([self.input_fitur[n].get() for n in FITUR])
        except (ValueError, RuntimeError) as exc:
            self.hasil_prediksi.set('Prediksi belum berhasil')
            self.detail_prediksi.set(str(exc))
            messagebox.showerror('Input tidak valid', str(exc))
            return
        self.hasil_prediksi.set(f'Hasil prediksi: kelas {label}')
        info = 'Jalur keputusan:\n' + '\n'.join(jalur)
        if di_luar:
            info += '\nPerhatian: di luar rentang fit: ' + ', '.join(di_luar)
        self.detail_prediksi.set(info)
        self.status.set('Prediksi selesai menggunakan model terbaik.')

    def test_final(self):
        if not messagebox.askyesno('Konfirmasi finalisasi',
                'Model akan dikunci dan testing dijalankan satu kali. Lanjutkan?'):
            return
        try:
            self.status.set('Mengevaluasi model final...')
            self.root.update_idletasks()
            h = self.sesi.test_final()
            cm = h['matrix']
            for i in range(2):
                for j in range(2):
                    kode = [['TN','FP'], ['FN','TP']][i][j]
                    self.cm_vars[i,j].set(f'{kode}\n{cm[i,j]}')
            macro = laporan_per_kelas(cm).loc['macro avg', 'f1']
            for key, var in self.metrik_vars.items():
                var.set(f"{macro if key=='f1_macro' else h[key]:.2%}")
            self.info_test.set(f"Model dikunci: {self.sesi.best[0]} | {h['n']} sampel testing")
            self.interpretasi.set(f"{h['TP']+h['TN']} benar, {h['FP']+h['FN']} salah. "
                                  f"FP={h['FP']}; FN={h['FN']}. Akurasi tinggi tidak selalu berarti F1 tinggi. "
                                  'Jangan mengoptimasi ulang berdasarkan hasil testing ini.')
            self.status.set('Evaluasi final selesai. Optimasi dinonaktifkan.')
        except (ValueError, RuntimeError) as exc:
            self.status.set('Evaluasi gagal. Model tetap dikunci jika testing telah dimulai.')
            messagebox.showerror('Evaluasi', str(exc))
        finally:
            self.refresh()


# =====================================================================
# 5. LATIHAN MANDIRI (90 menit, offline)
# =====================================================================
# 1. Buat jendela sederhana dengan Label, Entry, Button, StringVar.
# 2. Jelaskan beda command=fungsi dengan command=fungsi().
# 3. Buat form empat fitur; ubah string menjadi float dan array 2D.
# 4. Uji input kosong, huruf, nan, inf. Tampilkan pesan kesalahan.
# 5. Buat dropdown gini/entropy dan input max_depth/min split/min leaf.
# 6. Latih model di fit; tampilkan F1 dan accuracy VAL dalam tabel.
# 7. Buat tombol grid search. Jelaskan kenapa ranking menggunakan val.
# 8. Tampilkan jalur root sampai leaf dan kelas hasil prediksi.
# 9. Buat confusion matrix visual 2x2 dari hasil evaluasi final.
# 10. Nonaktifkan training dan file loader sesudah finalisasi. Uji bahwa
#     model juga menolak training secara programatik (bukan cuma widget).
# BONUS: tambah kolom F1 kelas 1, macro F1 validation, atau actual depth
# pada tabel (gunakan data validation saja). Jangan tuning ulang pada test.
# =====================================================================
# KUNCI JAWABAN: TAMPILKAN_JAWABAN=True. Contoh berikut menguji LOGIC
# pada data SINTETIS, bukan testing dataset asli. GUI tetap dapat dibuka.


def kunci_jawaban():
    print('\n=== KUNCI JAWABAN PERTEMUAN 12 ===')
    print('1. Lihat contoh minimal bagian 1. Tk(), Label, Entry, Button, mainloop().')
    print('2. command=fungsi memberikan referensi; fungsi() langsung memanggil.')
    X = baca_input_fitur(['7', '28', '6.5', '20'])
    assert X.shape == (1, 4)
    print('3. Input X:', X, '| shape:', X.shape)
    for nilai in ('', 'abc', 'nan', 'inf'):
        try:
            baca_input_fitur([nilai, '28', '6.5', '20'])
        except ValueError as exc:
            print('4. Input ditolak:', exc)
        else:
            raise AssertionError('Validasi input gagal')
    params = baca_parameter('entropy', '4', '2', '1')
    print('5. Parameter:', params, '| gunakan Combobox readonly dan Entry.')
    # Contoh sintetis: empat fitur dengan kelas terpisah oleh pH.
    data = pd.DataFrame([[2, 28, 6, 20, 0], [3, 28, 6, 20, 0],
                         [8, 28, 6, 20, 1], [9, 28, 6, 20, 1]], columns=FITUR+[TARGET])
    sesi = SesiModel()
    # Untuk drill kecil, buat tiga subset sintetis dengan nilai berbeda.
    # Ini bukan estimasi kualitas nyata; hanya menguji alur program.
    val = data.copy(); val[FITUR[0]] += 0.1
    test = data.copy(); test[FITUR[0]] += 0.2
    sesi.data = (data, val, test)
    r = sesi.latih(params)
    print('6. F1 validation:', r['val_f1'], 'Accuracy validation:', r['val_accuracy'])
    print('7. Grid menguji', sesi.grid_search(), 'kombinasi; pilih skor validation tertinggi.')
    label, jalur, _ = sesi.prediksi(['8.5','28','6','20'])
    print('8. Prediksi', label, 'Jalur:', jalur)
    h = sesi.test_final()
    print('9. Matrix sintetis:', h['matrix'].tolist())
    assert sesi.terkunci
    try:
        sesi.latih(params)
    except RuntimeError as exc:
        print('10. Tuning ditolak setelah model dikunci:', exc)
    else:
        raise AssertionError('Testing tidak seharusnya mengizinkan tuning')
    print('BONUS. Kolom tambahan dari row["val_f1"] / row["val_f1_macro"] / row["depth_actual"].')


if __name__ == '__main__':
    if TAMPILKAN_JAWABAN:
        kunci_jawaban()
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise SystemExit('Tkinter membutuhkan lingkungan desktop/display aktif: ' + str(exc)) from exc
    aplikasi = Aplikasi(root)
    root.mainloop()
