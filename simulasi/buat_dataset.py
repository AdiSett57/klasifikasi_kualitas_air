# KHUSUS MENTOR: berisi aturan label. Jangan diberikan ke siswa.
# Data sintetis untuk latihan, bukan pengukuran atau baku mutu air yang asli.
# Jalankan: python simulasi/buat_dataset.py
from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
n = 1200

lokasi = rng.choice(['hulu', 'tengah', 'hilir'], n, p=[0.35, 0.35, 0.30])
geser = pd.Series(lokasi).map({'hulu': 0, 'tengah': 1, 'hilir': 2}).to_numpy()
ph = rng.normal(7.4, 0.8, n).clip(5.5, 9.5).round(2)
suhu = rng.normal(28, 2.5, n).round(1)
do = (rng.normal(7.0, 1.6, n) - 0.6 * geser).clip(1, 10).round(2)
bod = (rng.gamma(3, 1.0, n) + 0.7 * geser).clip(0.5, 15).round(2)
keruh = (rng.gamma(4, 8, n) + 6 * geser).clip(3, 120).round(1)
tds = (rng.normal(300, 70, n) + 40 * geser).round()
konduktivitas = (tds / 0.64 + rng.normal(0, 15, n)).round()  # sengaja kembar dengan TDS

# Aturan label: kumpulkan poin pencemaran, lalu kelompokkan.
skor = (2 * (do < 4) + ((do >= 4) & (do < 6)) + 2 * (bod > 6) + ((bod > 4) & (bod <= 6))
        + (keruh > 55) + ((ph < 6.5) | (ph > 8.5)))
mutu = np.where(skor <= 1, 0, np.where(skor <= 3, 1, 2))
acak = rng.choice(n, 36, replace=False)  # 3% label salah, seperti data lapangan
mutu[acak] = (mutu[acak] + 1) % 3

df = pd.DataFrame({'id_sampel': np.arange(1, n + 1), 'Lokasi': lokasi, 'pH': ph, 'Suhu': suhu,
                   'DO': do, 'BOD': bod, 'Kekeruhan': keruh, 'TDS': tds,
                   'Konduktivitas': konduktivitas, 'Mutu': pd.array(mutu, dtype='Int64')})
df['Suhu'] = df['Suhu'].astype(object)

# Kotoran sengaja. Tiap jenis memakai baris berbeda agar jumlahnya pasti.
pool = iter(rng.permutation(n))
ambil = lambda banyak: [next(pool) for _ in range(banyak)]
df.loc[ambil(30), 'DO'] = np.nan
df.loc[ambil(36), 'BOD'] = np.nan
df.loc[ambil(24), 'Kekeruhan'] = np.nan
df.loc[ambil(10), 'Suhu'] = 'error'
df.loc[ambil(5), 'pH'] = [15.8, 21.0, 77.0, -1.0, 99.0]  # pH mustahil
df.loc[ambil(6), 'DO'] = -999  # kode sensor rusak
df.loc[ambil(8), 'Mutu'] = pd.NA
salinan = df.loc[ambil(30)]  # duplikat persis, diambil dari baris bersih
df = pd.concat([df, salinan]).sample(frac=1, random_state=7).reset_index(drop=True)

assert df.duplicated().sum() == 30
assert df['Mutu'].isna().sum() == 8 and df['Mutu'].nunique() == 3
assert (df['Suhu'] == 'error').sum() == 10 and (df['DO'] == -999).sum() == 6

path = Path(__file__).parent / 'dataset_simulasi.csv'
df.to_csv(path, index=False)
print('Tersimpan:', path, df.shape)
