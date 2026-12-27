# Rencana Pengerjaan

Acuan: [desain.md](desain.md). Cara kerja: tulis tes dulu, lihat gagal, tulis kode, lihat lulus.

## Pembagian file

| File | Tugas |
|---|---|
| `pengelompokan.py` | Mengubah angka menjadi rentang (Tabel 5) dan memeriksa data masukan |
| `naive_bayes.py` | Menghitung peluang dan memprediksi |
| `evaluasi.py` | Confusion matrix, akurasi, recall, precision |
| `app.py` | Tampilan web; tidak berisi rumus |
| `tests/` | Tes untuk setiap file di atas |

## Langkah

- [x] 1. `pengelompokan.py`: `KATEGORI`, `kelompokkan_nilai(nilai, rentang)`, `kelompokkan_data(df)`, `periksa_data(df) -> list[str]`
- [x] 2. `naive_bayes.py`: `NaiveBayes.latih(X, y)`, `.langkah_hitung(nasabah)`, `.peluang_churn(X)`
- [x] 3. `evaluasi.py`: `confusion_matrix(asli, prediksi)`, `hitung_metrik(cm)`
- [x] 4. `app.py`: tab Dataset, Perhitungan Probabilitas, Prediksi Data Baru
- [x] 5. Coba di browser, lalu tulis `README.md` dan `docs/PENJELASAN.md`

## Kasus yang wajib diuji

- Nilai batas: umur 30 dan 31, saldo 50.000 dan 50.000,50 (tidak boleh jatuh di celah).
- Nilai di luar rentang Tabel 5, misalnya umur 101: ditolak dengan pesan jelas.
- CSV dengan kolom kurang, sel kosong, atau teks yang tidak dikenal: pesan menyebut baris dan kolom.
- Kategori yang tidak pernah muncul di kelas churn: peluang tidak boleh nol (Laplace).
- Hasil hitung sama dengan `CategoricalNB` scikit-learn; akurasi testing 84,525% (tampil 84,52%).
