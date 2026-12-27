# Desain: Aplikasi Prediksi Churn Nasabah Bank (Naive Bayes)

Tanggal: 27 Desember 2026

## Tujuan

Program untuk Final Project Statistika Komputasi. Memenuhi tiga permintaan dosen:
dataset dari jurnal, perhitungan probabilitas Naive Bayes, dan kode untuk
memprediksi data baru. Kode juga harus mudah dipelajari dan dijelaskan.

## Acuan

Aksama & Wahyuniati (2022), "Prediksi Churn Nasabah Bank Menggunakan Klasifikasi
Naive Bayes dan ID3", Processor 17(1). https://doi.org/10.33998/processor.2022.17.1.1170

## Pendekatan yang dipertimbangkan

| Pendekatan | Pertimbangan |
|---|---|
| **Aplikasi web Streamlit (dipilih)** | Input data baru mudah dan demo menarik; kode dijelaskan terpisah |
| Jupyter/Colab | Kode dan penjelasan menyatu; input data baru kurang praktis |
| Skrip terminal | Paling sederhana; tabel probabilitas kurang enak dibaca |
| Excel | Rumus terlihat; kurang memenuhi permintaan "kode program" |

## Isi aplikasi

1. **Dataset**: data asli, hasil pengelompokan (Tabel 5 jurnal), dan jumlah tiap kelas.
2. **Perhitungan Probabilitas**: peluang awal, tabel peluang tiap atribut, confusion
   matrix, dan perbandingan dengan hasil jurnal.
3. **Prediksi Data Baru**: form satu nasabah beserta langkah hitungnya, atau unggah CSV.

## Aturan perhitungan

- Umur, CreditScore, Balance, dan EstimatedSalary dikelompokkan sesuai Tabel 5 jurnal.
- Laplace Correction: `(jumlah + 1) / (n kelas + k)`, dengan k = jumlah kategori atribut.
- Model hanya belajar dari data training. Data testing hanya untuk evaluasi.
- Rumus ditulis sendiri, lalu dicocokkan dengan `CategoricalNB` dari scikit-learn.

## Batasan

- ID3 tidak dibuat karena tidak diminta dosen.
- Nilai di luar rentang Tabel 5 ditolak dengan pesan yang jelas, bukan ditebak.
- Berjalan di laptop, tanpa hosting. File di Google Drive tidak diubah.
