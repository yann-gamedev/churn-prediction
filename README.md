# Prediksi Churn Nasabah Bank dengan Naive Bayes

Program Final Project Statistika Komputasi. Memprediksi apakah nasabah bank akan
churn (meninggalkan bank), memakai metode dari Aksama & Wahyuniati (2022),
https://doi.org/10.33998/processor.2022.17.1.1170

## Menjalankan

```
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Browser akan terbuka di http://localhost:8501. Untuk berhenti, tekan `Ctrl+C` di terminal.

## Isi

| File | Fungsi |
|---|---|
| `app.py` | Tampilan web |
| `pengelompokan.py` | Mengubah angka menjadi kategori, memeriksa data baru |
| `naive_bayes.py` | Perhitungan probabilitas dan prediksi |
| `evaluasi.py` | Confusion matrix, akurasi, recall, precision |
| `data/` | 6.000 data training dan 4.000 data testing |
| `docs/PENJELASAN.md` | Penjelasan kode dan rumus untuk belajar |
| `tests/` | Tes otomatis: `python -m pytest` |

## Hasil pada data testing

| | Program ini | Jurnal |
|---|---|---|
| Akurasi | 84,52% | 85,17% |
| Recall churn | 42,70% | 44,67% |
| Precision churn | 69,60% | 69,16% |
