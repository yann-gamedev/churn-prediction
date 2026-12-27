# Penjelasan Program

Baca sambil membuka file kodenya. Urutannya mengikuti perjalanan data:
**CSV → dikelompokkan → dicacah menjadi peluang → dikalikan → prediksi → dinilai**.

## 1. Ide dasar Naive Bayes

Pertanyaannya: "Kalau nasabah punya ciri-ciri X, berapa peluang ia churn?"

```
P(churn | X) = P(X | churn) × P(churn) / P(X)
```

| Simbol | Arti | Contoh |
|---|---|---|
| P(churn) | Peluang awal, sebelum melihat ciri nasabah | 1222/6000 = 0,2037 |
| P(X \| churn) | Seberapa sering ciri itu muncul pada nasabah churn | umur 45-58: 0,4308 |
| P(churn \| X) | Peluang akhir, setelah melihat ciri nasabah | 0,8849 |

Disebut *naive* (naif) karena setiap ciri dianggap tidak saling memengaruhi. Akibatnya,
peluang 10 atribut cukup dikalikan satu per satu.

## 2. `pengelompokan.py`: angka menjadi kategori

Peluang dihitung dengan mencacah. Kalau saldo 125.510,82 hanya dimiliki satu orang,
tidak ada yang bisa dicacah. Karena itu nilainya dikelompokkan menjadi 100.001-150.000.

- `buat_rentang(17, 14, 6)` membuat 6 rentang selebar 14, mulai dari 17: 17-30, 31-44,
  dan seterusnya. Ini Tabel 5 jurnal.
- `kelompokkan_nilai` mencari rentang pertama yang batas atasnya ≥ nilai.
- `KATEGORI` berisi semua pilihan setiap atribut. Panjang daftarnya adalah **k** di rumus Laplace.
- `periksa_data` memeriksa CSV baru dan menyebutkan baris serta kolom yang salah.

## 3. `naive_bayes.py`: inti program

### `latih`: belajar dari data training

Tidak ada proses rumit di sini, hanya mencacah:

1. Hitung nasabah churn (1.222) dan tidak churn (4.778). Hasil baginya adalah peluang awal.
2. Untuk setiap atribut, `value_counts()` menghitung kemunculan setiap nilai di setiap kelas.
3. Ubah hasil cacahan menjadi peluang dengan Laplace Correction:

```python
(cacah[kelas] + 1) / (self.jumlah_kelas[kelas] + k)
```

Contoh umur 45-58 pada nasabah churn: `(528 + 1) / (1222 + 6) = 0,4308`.

**Mengapa ditambah 1?** Di data training tidak ada nasabah churn berumur 73-86. Tanpa
tambahan 1 peluangnya 0, dan perkalian dengan 0 membuat seluruh hasil menjadi 0, apa pun
ciri lainnya. **Mengapa ditambah k?** Supaya jumlah peluang semua kategori tetap 1.

### `peluang_churn`: memprediksi

Untuk setiap kelas: mulai dari peluang awal, kalikan dengan peluang 10 atribut. Hasilnya
disebut skor. Lalu:

```
P(churn | X) = skor churn / (skor churn + skor tidak churn)
```

Pembagi itu adalah P(X). Jika hasilnya ≥ 0,5, nasabah diprediksi churn.

Contoh nasabah awal di form: `6,27e-06 / (6,27e-06 + 8,16e-07) = 0,8849`.
Tulisan `6,27e-06` berarti 0,00000627. Skornya kecil karena 11 angka di bawah 1 dikalikan.

### `langkah_hitung`

Hitungan yang sama, tetapi setiap pecahannya ditampilkan supaya bisa diperiksa dengan kalkulator.

## 4. `evaluasi.py`: menilai hasil

Model diuji pada 4.000 data testing yang tidak pernah dilihatnya saat belajar.

| | Sebenarnya churn | Sebenarnya tidak churn |
|---|---|---|
| **Prediksi churn** | TP = 348 (benar) | FP = 152 (salah alarm) |
| **Prediksi tidak churn** | FN = 467 (terlewat) | TN = 3.033 (benar) |

- **Akurasi** = (348 + 3033) / 4000 = 84,525%. Dari semua tebakan, berapa yang benar?
- **Recall churn** = 348 / (348 + 467) = 42,70%. Dari yang benar-benar churn, berapa yang ketahuan?
- **Precision churn** = 348 / (348 + 152) = 69,60%. Dari yang ditebak churn, berapa yang benar?

> Penjelasan TN, FP, dan FN di jurnal bagian 2.5 keliru. Pakai tabel di atas untuk laporan.
> Rumus dan angka di Gambar 6 jurnal sendiri benar.

## 5. `app.py`: tampilan

Tidak ada rumus di sini, hanya memanggil tiga file di atas.

- Streamlit menjalankan ulang seluruh file setiap kali ada klik. `@st.cache_resource`
  menyimpan hasil `siapkan()`, sehingga model cukup dilatih sekali.
- `st.tabs`, `st.table`, dan `st.number_input` masing-masing membuat tab, tabel, dan isian angka.
- `st.form` menunggu tombol Prediksi ditekan sebelum menghitung.

## 6. `tests/`: bukti bahwa hitungannya benar

Tes terpenting ada di `test_naive_bayes.py`:

- Data 6 baris dihitung dengan tangan, lalu dicocokkan dengan program.
- Peluang 4.000 data testing dicocokkan dengan `CategoricalNB` dari scikit-learn. Hasilnya sama.

## 7. Kemungkinan pertanyaan dosen

**Mengapa akurasinya tidak sama dengan jurnal (85,17%)?**
Pembagian datanya berbeda. Data testing jurnal berisi 788 churn, data kami 815. Metodenya sama.

**Apakah akurasi 84,52% sudah bagus?**
Belum tentu. Menebak "tidak churn" untuk semua orang saja sudah benar 79,63%, karena
datanya tidak seimbang. Model hanya menemukan 42,70% nasabah churn. Recall jurnal juga
rendah, yaitu 44,67%.

**Mengapa tidak langsung memakai scikit-learn?**
Supaya setiap angka bisa dijelaskan. scikit-learn dipakai sebagai pembanding di tes.

**Apa kelemahan Naive Bayes di sini?**
Ciri dianggap saling bebas, padahal belum tentu. Pengelompokan juga membuang detail:
umur 45 dan 58 dianggap sama.

**Atribut apa yang membedakan churn?**
Contohnya umur 45-58: 0,4308 pada nasabah churn dan 0,1104 pada yang tidak. Lihat atribut
lain di tab 2. Ini menunjukkan hubungan, bukan bukti sebab-akibat.

## 8. Latihan

1. Di tab 2, pilih `Geography`. Hitung sendiri P(Germany | churn) dengan kalkulator.
2. Di tab 3, ubah umur dari 48 menjadi 35. Angka mana yang berubah, dan mengapa hanya itu?
3. Ubah `BATAS` di `app.py` dari 0.5 menjadi 0.3. Recall naik, tetapi apa yang turun?
   Kembalikan ke 0.5 setelah selesai, karena tes mengharapkan nilai itu.
