# Cek versi inti: python test_inti.py
import matplotlib
matplotlib.use('Agg')  # uji tanpa membuka jendela grafik
import numpy as np
import pandas as pd
import tkinter as tk
from inti_decision_tree import Model, Aplikasi, siapkan, evaluasi, eda, plt

plt.show = lambda **kw: None

# Data kotor 3 kelas: nilai kosong, teks salah, inf, duplikat, kolom kategori.
rng = np.random.default_rng(0)
x = rng.uniform(0, 30, 300)
df = pd.DataFrame({'nilai': x.astype(object), 'lokasi': rng.choice(['hulu', 'hilir'], 300),
                   'mutu': np.array(['baik', 'sedang', 'buruk'])[(x // 10).astype(int)]})
df.loc[0, 'nilai'] = np.nan
df.loc[1, 'nilai'] = 'error'
df.loc[2, 'nilai'] = np.inf
df.loc[3, 'mutu'] = np.nan
df = pd.concat([df, df.iloc[[5]]], ignore_index=True)

m = Model(df, 'mutu')
assert m.K == 3 and len(m.y_train) + len(m.y_test) == 299
params = m.cari_terbaik()
assert m.final(*params)['f1_macro'] > 0.9
assert m.tebak(['25', 'danau']) == 'buruk'  # kategori baru tetap bisa diprediksi

a, b = siapkan(pd.DataFrame({'v': [1, 3, None]}), pd.DataFrame({'v': [None]}))
assert a[2, 0] == 2 and b[0, 0] == 2  # median dari train

h = evaluasi(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]), 2)
assert h['cm'].tolist() == [[1, 1], [0, 2]] and np.isclose(h['f1'][1], 0.8)

# EDA: satu outlier (500) dan satu teks salah ('x') harus terhitung; 3 jendela grafik.
kotor = pd.DataFrame({'a': list(range(20)) + [500, 'x'], 'kelas': [0, 1] * 11})
baris = [b.split() for b in eda(kotor, 'kelas').splitlines()]
assert next(b for b in baris if b[:1] == ['a'] and len(b) == 11)[-2:] == ['1', '1']
assert len(plt.get_fignums()) == 3

# Dataset asli lewat alur GUI.
root = tk.Tk()
root.withdraw()
app = Aplikasi(root)
app.muat('dataset_water_quality.csv')
app.tampil_eda()
app.coba()
app.cari()
app.final()
next(w for w in app.form.winfo_children() if w.winfo_class() == 'TButton').invoke()
print(app.log.get('1.0', 'end'))
root.destroy()
print('SEMUA CEK LULUS')
