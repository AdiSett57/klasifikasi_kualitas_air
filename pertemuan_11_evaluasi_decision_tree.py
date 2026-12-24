# -*- coding: utf-8 -*-
# =====================================================================
# PERTEMUAN 11 - EVALUASI MODEL DECISION TREE FROM SCRATCH
# Persiapan LKS AI Dikmen Jawa Timur 2026
# =====================================================================
# TUJUAN:
# 1. Memahami dan menghitung confusion matrix secara manual dan Python.
# 2. Menghitung Accuracy, Precision, Recall, F1-Score, dan Specificity.
# 3. Membandingkan F1 kelas 1, macro, dan weighted untuk data tidak seimbang.
# 4. Mengevaluasi model terpilih dari pertemuan 10 pada data testing.
# 5. Membuat grafik confusion matrix serta menginterpretasikan kesalahan.
#
# PERSIAPAN (satu folder):
# - pertemuan_11_evaluasi_decision_tree.py (file ini)
# - pertemuan_10_optimasi_decision_tree.py (model from scratch sebelumnya)
# - dataset_water_quality.csv
# Jalankan: python pertemuan_11_evaluasi_decision_tree.py
# Library: NumPy, Pandas, Matplotlib; tanpa Scikit-learn dan internet.
# Khusus latihan. Jangan membawa file materi, dataset pribadi atau source
# siap pakai ke lomba; ikuti Do & Don't dan instruksi juri.
#
# File ini mengimpor model pertemuan 10 untuk menghindari duplikasi kode.
# Siswa tetap wajib bisa menulis sendiri model DAN evaluasinya dari nol.

from pathlib import Path
import numpy as np
import pandas as pd

FOLDER = Path(__file__).resolve().parent
CSV_PATH = Path('dataset_water_quality.csv')  # path relatif terhadap folder terminal
TAMPILKAN_JAWABAN = False
SIMPAN_GRAFIK = True
TAMPILKAN_GRAFIK = False  # True untuk membuka jendela grafik
SIMPAN_PREDIKSI = False   # True untuk mengekspor hasil prediksi latihan


# =====================================================================
# 1. KENAPA MODEL HARUS DIEVALUASI?
# =====================================================================
# Alur yang sama seperti pertemuan 10:
# 750 sampel --+--> 600 development --+--> 480 fit (melatih tree)
#              |                       +--> 120 validation (memilih model)
#              +--> 150 testing (evaluasi akhir model yang sudah dikunci)
#
# Fit        : model belajar fitur, threshold dan leaf.
# Validation : membandingkan criterion, max_depth, pruning, dan parameter.
# Testing    : mengukur kinerja akhir pada data yang tidak digunakan untuk
#              melatih, memilih, atau memangkas model.
#
# Jika hasil testing rendah, jangan mencoba ulang parameter pada testing
# lalu memilih yang paling tinggi. Itu menjadikan testing sebagai validation
# dan membuat estimasi performa bias. Lakukan eksperimen baru pada data
# development dan siapkan held-out test baru yang independen bila perlu.
# Gunakan rasio pembagian dan jenis metrik sesuai soal/penguji saat lomba.
#
# Dataset menggunakan Target 0 dan 1. Pada materi ini kelas 1 dianggap
# positif karena konvensi evaluasi; arti kondisi air masing-masing label
# belum dikonfirmasi. Jangan menganggap kelas 1 otomatis berarti air layak.


# =====================================================================
# 2. CONFUSION MATRIX (2 x 2)
# =====================================================================
#                     PREDIKSI
#                    0        1
# AKTUAL 0          TN       FP
# AKTUAL 1          FN       TP
#
# TN (True Negative)  : aktual 0, diprediksi 0, BENAR.
# FP (False Positive) : aktual 0, diprediksi 1, SALAH.
# FN (False Negative) : aktual 1, diprediksi 0, SALAH.
# TP (True Positive)  : aktual 1, diprediksi 1, BENAR.
#
# Sumbu baris = AKTUAL; sumbu kolom = PREDIKSI. Jangan terbalik!
# Contoh dengan NumPy: (y_true == 1) & (y_pred == 1) menghasilkan
# array boolean; np.sum() menghitung jumlah True (True bernilai 1).
# Gunakan & (AND elemen per elemen), bukan keyword and pada NumPy array.


def confusion_matrix(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # Data harus sama panjang, sejajar, 1 dimensi, dan memiliki label 0/1.
    if (y_true.ndim != 1 or y_pred.shape != y_true.shape or len(y_true) == 0
            or not np.isin(y_true, [0, 1]).all()
            or not np.isin(y_pred, [0, 1]).all()):
        raise ValueError('Aktual dan prediksi harus array 1D biner, nonkosong, dan sama panjang.')

    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    tp = np.sum((y_true == 1) & (y_pred == 1))
    return np.array([[tn, fp], [fn, tp]], dtype=int)


# =====================================================================
# 3. RUMUS METRIK EVALUASI
# =====================================================================
# N = TP + TN + FP + FN
#
# Accuracy = (TP + TN) / N
# -> Dari seluruh data, berapa proporsi prediksi BENAR?
#
# Precision = TP / (TP + FP)
# -> Dari semua yang DIPREDIKSI positif, berapa yang benar-benar positif?
# -> Precision turun jika banyak FP.
#
# Recall (Sensitivity) = TP / (TP + FN)
# -> Dari semua yang AKTUAL positif, berapa yang berhasil dikenali?
# -> Recall turun jika banyak FN.
#
# F1-Score = 2 * (Precision * Recall) / (Precision + Recall)
#          = 2 * TP / (2 * TP + FP + FN)
# -> Harmonic mean dari precision dan recall. F1 tinggi membutuhkan
#    precision dan recall yang baik; bukan rata-rata aritmetika.
#
# Specificity = TN / (TN + FP)
# -> Dari semua aktual negatif, berapa yang dikenali sebagai negatif?
#
# Balanced Accuracy = (Recall + Specificity) / 2 (jika kedua kelas ada).
# -> Rata-rata recall kedua kelas, memberi bobot sama meski jumlah berbeda.
#
# Jika penyebut 0, metrik terkait tidak terdefinisi secara matematis.
# Konvensi latihan: kembalikan 0, dan beri tahu jika penyebut nol.
# Semua metrik berupa 0..1; kalikan 100 untuk format persen.


def safe_div(a, b):
    return float(a / b) if b != 0 else 0.0


def evaluasi(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    # ravel() membaca baris pertama (TN, FP), lalu baris kedua (FN, TP).
    tn, fp, fn, tp = map(int, cm.ravel())
    n = tn + fp + fn + tp

    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    specificity = safe_div(tn, tn + fp)

    return {
        'accuracy': safe_div(tp + tn, n),
        'precision': precision,
        'recall': recall,
        'f1': safe_div(2 * tp, 2 * tp + fp + fn),
        'specificity': specificity,
        'balanced_accuracy': (recall + specificity) / 2,
        'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp,
        'n': n, 'matrix': cm,
    }


# =====================================================================
# 4. LAPORAN PER KELAS, MACRO DAN WEIGHTED AVERAGE
# =====================================================================
# Kelas 1 sebagai positif: TP=TP, FP=FP, FN=FN, TN=TN.
# Bila kelas 0 diperlakukan sebagai kelas yang dievaluasi (one-vs-rest),
# TP_0=TN, FP_0=FN, FN_0=FP. Rumus precision/recall/F1 tetap sama.
#
# Support = banyak sampel AKTUAL pada kelas tersebut (jumlah baris).
# Macro F1 = (F1_0 + F1_1) / 2, kedua kelas diberi bobot sama.
# Weighted F1 = (F1_0*support_0 + F1_1*support_1) / (support_0+support_1).
# Weighted dapat didominasi kelas mayoritas. Macro dapat lebih informatif
# pada data imbalanced. Nama metrik yang dipakai harus dinyatakan jelas.
# Untuk klasifikasi single-label, micro F1 = accuracy. Materi fokus pada
# F1 kelas 1, macro dan weighted. Pastikan jenis F1 yang diminta oleh juri.


def laporan_per_kelas(cm):
    rows = []
    for label in (0, 1):
        tp = int(cm[label, label])
        fp = int(cm[:, label].sum() - tp)
        fn = int(cm[label, :].sum() - tp)
        rows.append({
            'kelas': str(label),
            'precision': safe_div(tp, tp + fp),
            'recall': safe_div(tp, tp + fn),
            'f1': safe_div(2 * tp, 2 * tp + fp + fn),
            'support': tp + fn,
        })
    report = pd.DataFrame(rows).set_index('kelas')
    kolom_metrik = ['precision', 'recall', 'f1']
    total = int(report['support'].sum())
    macro = report[kolom_metrik].mean()
    weighted = report[kolom_metrik].mul(report['support'], axis=0).sum() / total
    report.loc['macro avg'] = [*macro, total]
    report.loc['weighted avg'] = [*weighted, total]
    report['support'] = report['support'].astype(int)
    return report


# =====================================================================
# 5. CONTOH HITUNG MANUAL (bukan data testing)
# =====================================================================
# Misal 20 sampel: TN=8, FP=2, FN=4, TP=6.
# Accuracy    = (8+6)/20 = 0.70      = 70.00%
# Precision   = 6/(6+2)  = 0.75      = 75.00%
# Recall      = 6/(6+4)  = 0.60      = 60.00%
# F1-Score    = 12/(12+2+4) = 0.6667 = 66.67%
# Specificity = 8/(8+2)  = 0.80      = 80.00%
# Ada 4 aktual positif yang gagal dikenali dan 2 aktual negatif yang
# salah disebut positif. Akurasi 70% saja tidak menjelaskan keduanya.


def tampilkan_evaluasi(hasil):
    cm = hasil['matrix']
    tabel = pd.DataFrame(cm, index=['Aktual 0', 'Aktual 1'],
                         columns=['Prediksi 0', 'Prediksi 1'])
    print(tabel.to_string())
    print(f"TN={hasil['TN']} | FP={hasil['FP']} | FN={hasil['FN']} | TP={hasil['TP']}")
    for key, label in [('accuracy', 'Accuracy'), ('precision', 'Precision kelas 1'),
                       ('recall', 'Recall kelas 1'), ('f1', 'F1-Score kelas 1'),
                       ('specificity', 'Specificity'), ('balanced_accuracy', 'Balanced Accuracy')]:
        print(f'{label:22s}: {hasil[key]:.4f} ({hasil[key]:.2%})')
    if np.any(cm.sum(axis=0) == 0) or np.any(cm.sum(axis=1) == 0):
        print('Catatan: ada kelas tanpa prediksi/aktual; pembagian nol diberi nilai 0.')
    if np.any(cm.sum(axis=1) == 0):
        print('Balanced Accuracy di sini rata-rata recall kelas 0 dan 1 dengan konvensi nol.')
    print('\nLaporan tiap kelas (nilai 0-1):')
    print(laporan_per_kelas(cm).round(4).to_string())


def contoh_manual():
    y_true = [0]*10 + [1]*10
    y_pred = [0]*8 + [1]*2 + [0]*4 + [1]*6
    hasil = evaluasi(y_true, y_pred)
    print('\n========== CONTOH HITUNG MANUAL ==========')
    tampilkan_evaluasi(hasil)
    return hasil


# =====================================================================
# 6. VISUALISASI CONFUSION MATRIX MENGGUNAKAN MATPLOTLIB
# =====================================================================
# imshow() mengubah angka matrix menjadi warna. Tambahkan angka asli,
# label sumbu, dan colorbar agar grafik jelas dan tidak ambigu.
# Simpan grafik sebelum plt.show(), agar file tidak kosong pada backend
# tertentu. Matplotlib hanya diimpor jika grafik digunakan.


def plot_confusion_matrix(cm):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    im = ax.imshow(cm, cmap='Blues', vmin=0, vmax=max(1, int(cm.max())))
    fig.colorbar(im, ax=ax, label='Jumlah sampel')
    ax.set_xticks([0, 1], labels=['0', '1'])
    ax.set_yticks([0, 1], labels=['0', '1'])
    ax.set_xlabel('Kelas prediksi')
    ax.set_ylabel('Kelas aktual')
    ax.set_title('Confusion Matrix — Decision Tree (Testing)')
    nama = [['TN', 'FP'], ['FN', 'TP']]
    for i in range(2):
        for j in range(2):
            warna = 'white' if cm[i, j] > cm.max()/2 else 'black'
            ax.text(j, i, f'{nama[i][j]}\n{cm[i,j]}', ha='center', va='center',
                    color=warna, fontsize=16, fontweight='bold')
    fig.tight_layout()
    if SIMPAN_GRAFIK:
        path = FOLDER / 'confusion_matrix_testing.png'
        fig.savefig(path, dpi=150, bbox_inches='tight')
        print('\nGrafik tersimpan:', path)
    if TAMPILKAN_GRAFIK:
        plt.show()
    plt.close(fig)


# =====================================================================
# 7. EVALUASI AKHIR DATASET WATER QUALITY
# =====================================================================
# Reproduksi proses pemilihan pertemuan 10 dengan seed dan grid yang sama.
# main() pertemuan 10 tidak memprediksi testing; menghasilkan model terbaik
# berdasarkan validation. Mengulangi proses yang sudah ditetapkan berguna
# karena model sebelumnya disimpan dalam memori, bukan file model.
# Setelah hasil terpilih, jangan melakukan fit/refit/pruning lagi.


def main():
    try:
        import pertemuan_10_optimasi_decision_tree as materi10
    except ModuleNotFoundError as exc:
        if exc.name != 'pertemuan_10_optimasi_decision_tree':
            raise
        raise SystemExit('Letakkan file pertemuan 10 di folder yang sama dengan materi ini.') from exc

    contoh_manual()
    print('\n========== FASE 1: REPRODUKSI SELEKSI VALIDATION ==========')
    materi10.CSV_PATH = str(CSV_PATH)
    materi10.SIMPAN_HASIL_GRID = False
    # Default pertemuan 10: metrik optimasi F1 kelas 1. Jangan diganti
    # berdasarkan hasil testing. Jika juri menetapkan lain, tentukan sejak awal.
    hasil10 = materi10.main()
    model = hasil10['model_terbaik']
    nama_model = hasil10['nama_terbaik']
    test = hasil10['test']
    X_test = test[materi10.FITUR].to_numpy(dtype=float)
    y_test = test[materi10.TARGET].to_numpy(dtype=int)

    print('\n========== FASE 2: EVALUASI TESTING FINAL ==========')
    print('Model dikunci:', nama_model, '| Struktur:', model.tree_stats())
    print('Jumlah data test:', len(y_test))
    y_pred = model.predict(X_test)  # prediksi data test SETELAH model dikunci
    hasil = evaluasi(y_test, y_pred)
    assert hasil['matrix'].sum() == len(y_test)
    tampilkan_evaluasi(hasil)

    # Konsistensi perhitungan dengan metrik yang digunakan saat tuning.
    # Fungsi metrics menerima prediksi yang sudah ada, bukan melatih model.
    cek = materi10.metrics(y_test, y_pred)
    report = laporan_per_kelas(hasil['matrix'])
    for key in ('accuracy', 'precision', 'recall', 'f1'):
        assert np.isclose(hasil[key], cek[key])
    assert np.isclose(report.loc['macro avg', 'f1'], cek['f1_macro'])

    # Bandingkan dengan tebakan kelas mayoritas TRAINING yang ditentukan
    # tanpa melihat testing. Ini pembanding tetap, bukan kandidat tuning.
    mayoritas = int(np.argmax(np.bincount(hasil10['y_fit'], minlength=2)))
    pred_mayoritas = np.full_like(y_test, mayoritas)
    pembanding = evaluasi(y_test, pred_mayoritas)
    print('\n========== INTERPRETASI ==========')
    print(f'Pembanding tebak selalu kelas {mayoritas}: '
          f"accuracy={pembanding['accuracy']:.2%}, F1 kelas 1={pembanding['f1']:.2%}")
    print(f"Decision Tree: accuracy={hasil['accuracy']:.2%}, F1 kelas 1={hasil['f1']:.2%}")
    print(f"F1 kelas 1 validation: {hasil10['row_terbaik']['val_f1']:.2%} "
          f"| testing: {hasil['f1']:.2%}")
    print(f"FP={hasil['FP']}: aktual 0 diprediksi 1; FN={hasil['FN']}: aktual 1 diprediksi 0.")
    print('Jangan hanya mengejar accuracy. Cermati precision, recall dan F1.')
    print('Makna dampak FP/FN di dunia nyata bergantung definisi label dan tujuan kasus.')
    print('Skor validasi dapat optimistis karena digunakan untuk tuning/pruning.')
    print('Hasil testing ini adalah evaluasi pada satu split, bukan jaminan data baru.')
    print('Jangan memilih ulang model melalui hasil testing ini.')

    # Analisis kesalahan: simpan indeks asli dan fitur agar sampel dapat
    # ditelusuri, tetapi jangan gunakan testing untuk tuning susulan.
    prediksi = test.copy()
    prediksi['Prediksi'] = y_pred
    prediksi['Jenis'] = np.where(y_pred == y_test,
                                np.where(y_test == 1, 'TP', 'TN'),
                                np.where(y_test == 1, 'FN', 'FP'))
    salah = prediksi[prediksi['Prediksi'] != prediksi[materi10.TARGET]]
    print('\nContoh maksimum 8 prediksi salah (indeks dataset setelah pembersihan):')
    print(salah.head(8).to_string())
    assert len(salah) == hasil['FP'] + hasil['FN']
    if SIMPAN_PREDIKSI:
        path = FOLDER / 'hasil_prediksi_testing.csv'
        prediksi.to_csv(path, index=True, index_label='Index_Data')
        print('Prediksi tersimpan:', path)
    if SIMPAN_GRAFIK or TAMPILKAN_GRAFIK:
        plot_confusion_matrix(hasil['matrix'])

    return {'hasil10': hasil10, 'hasil': hasil, 'report': report,
            'y_test': y_test, 'y_pred': y_pred, 'prediksi': prediksi,
            'pembanding': pembanding}


# =====================================================================
# 8. LATIHAN MANDIRI (saran 90 menit, tanpa internet)
# =====================================================================
# 1. Buat confusion matrix dari:
#    aktual   = [0, 1, 0, 1, 1, 0, 0, 1]
#    prediksi = [0, 1, 1, 0, 1, 0, 1, 1]
#    Hitung TN, FP, FN, TP manual; cek dengan kode.
# 2. Hitung accuracy, precision, recall, F1, specificity nomor 1 manual.
# 3. Tulis ulang confusion_matrix() dengan for loop tanpa np.sum().
# 4. Verifikasi F1 melalui harmonic mean dan formula 2*TP/(2*TP+FP+FN).
# 5. Buat contoh 100 data (90 kelas 0, 10 kelas 1), semua prediksi 0.
#    Mengapa accuracy tinggi tapi F1 kelas 1 = 0?
# 6. Dari contoh nomor 5, hitung F1 per kelas, macro, weighted dan balanced
#    accuracy. Jelaskan mengapa nilainya berbeda.
# 7. Uji kasus penyebut nol: aktual semua 1, semua prediksi 0; serta aktual
#    dan prediksi semua 0. Apa arti hasilnya?
# 8. Evaluasi model terpilih pada test; verifikasi jumlah matrix = 150 dan
#    bandingkan F1 validation dengan testing, tanpa mengganti model.
# 9. Bandingkan confusion matrix teks dengan grafik. Jelaskan posisi FP/FN
#    dan tunjukkan jumlah prediksi salah pada sampel FP serta FN.
# 10. Berlatih live code: jelaskan beda precision dan recall tanpa melihat
#     catatan. Mengapa tidak boleh memilih hyperparameter dengan testing?
# BONUS: dengan contoh SINTETIS, ubah satu FN menjadi TP dan hitung kembali
#        recall/F1; jangan mengubah label atau prediksi testing asli.
#
# KUNCI: ubah TAMPILKAN_JAWABAN = True untuk menjalankan bagian berikut.


def latihan(hasil_main):
    print('\n========== KUNCI JAWABAN PERTEMUAN 11 ==========')
    y = np.array([0, 1, 0, 1, 1, 0, 0, 1])
    p = np.array([0, 1, 1, 0, 1, 0, 1, 1])
    h = evaluasi(y, p)
    print('1. TN=2, FP=2, FN=1, TP=3.')
    assert np.array_equal(h['matrix'], [[2, 2], [1, 3]])
    print('2. Accuracy=5/8, Precision=3/5, Recall=3/4, F1=6/9, Specificity=2/4.')
    tampilkan_evaluasi(h)
    cm_loop = np.zeros((2, 2), dtype=int)
    for aktual, prediksi in zip(y, p):
        cm_loop[aktual, prediksi] += 1
    assert np.array_equal(cm_loop, h['matrix'])
    print('3. Loop: cm[aktual, prediksi] += 1.', cm_loop.tolist())
    f1_harmonik = safe_div(2*h['precision']*h['recall'], h['precision']+h['recall'])
    assert np.isclose(f1_harmonik, h['f1'])
    print('4. F1 harmonic mean sama dengan formula hitungan:', f1_harmonik)

    imbalanced = evaluasi([0]*90 + [1]*10, [0]*100)
    print('5-6. Accuracy 90%, kelas 1 tak pernah dikenali. F1 kelas 1=0;')
    print('     F1 kelas 0=180/190, Macro F1=(180/190+0)/2,')
    print('     Weighted F1=(90*180/190+10*0)/100, Balanced Accuracy=50%.')
    tampilkan_evaluasi(imbalanced)
    print('7. Aktual semua 1 / prediksi semua 0: precision tak terdefinisi -> 0; recall=0.')
    print('   Aktual dan prediksi semua 0: accuracy=1, F1 kelas 1 tak terdefinisi -> 0.')
    for yy, pp in [([1, 1], [0, 0]), ([0, 0], [0, 0])]:
        tampilkan_evaluasi(evaluasi(yy, pp))

    tes = hasil_main['hasil']
    validasi = hasil_main['hasil10']['row_terbaik']['val_f1']
    print(f"8. Total test={tes['n']}; F1 validation={validasi:.2%}; F1 test={tes['f1']:.2%}.")
    print('   Perbedaan wajar: data berbeda; validation pernah dipakai saat pemilihan.')
    print(f"9. FP di [0,1]={tes['FP']}; FN di [1,0]={tes['FN']}; total salah={tes['FP']+tes['FN']}.")
    print('10. Precision: periksa semua prediksi positif; recall: periksa semua aktual positif.')
    print('    Tuning dengan test membuat evaluasi akhir tidak lagi independen.')
    p_baru = p.copy()
    posisi_fn = np.flatnonzero((y == 1) & (p == 0))[0]
    p_baru[posisi_fn] = 1
    baru = evaluasi(y, p_baru)
    print(f"BONUS. FN menjadi TP: recall {h['recall']:.2%} -> {baru['recall']:.2%}, "
          f"F1 {h['f1']:.2%} -> {baru['f1']:.2%} (data sintetis).")


if __name__ == '__main__':
    hasil_main = main()
    if TAMPILKAN_JAWABAN:
        latihan(hasil_main)
