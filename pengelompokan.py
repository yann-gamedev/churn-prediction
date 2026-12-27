"""
Tahap "Modify" di jurnal: mengubah angka menjadi kelompok (kategori).

Contoh: umur 48 menjadi "45-58". Naive Bayes kategorik menghitung peluang dengan
cara mencacah, jadi setiap nilai harus berupa kategori yang jumlahnya terbatas.
"""
import pandas as pd


def buat_rentang(awal, lebar, jumlah):
    """Membuat daftar rentang (bawah, atas). Contoh: (17, 14, 2) -> [(17, 30), (31, 44)]"""
    return [(awal + i * lebar, awal + (i + 1) * lebar - 1) for i in range(jumlah)]


# Rentang dari Tabel 5 jurnal. Rentang uang pertama dimulai dari 0, bukan 1.
RENTANG = {
    "CreditScore": buat_rentang(345, 22, 23),
    "Age": buat_rentang(17, 14, 6),
    "Balance": [(0, 50_000)] + buat_rentang(50_001, 50_000, 5),
    "EstimatedSalary": [(0, 50_000)] + buat_rentang(50_001, 50_000, 3),
}


def nama_rentang(bawah, atas):
    """(50001, 100000) -> '50.001-100.000' (titik sebagai pemisah ribuan)"""
    return f"{bawah:,}-{atas:,}".replace(",", ".")


def kelompokkan_nilai(nilai, rentang):
    """Mencari nama rentang yang memuat sebuah nilai."""
    terkecil, terbesar = rentang[0][0], rentang[-1][1]
    if not terkecil <= nilai <= terbesar:
        raise ValueError(f"{nilai} di luar rentang {nama_rentang(terkecil, terbesar)}")
    # Cukup bandingkan dengan batas atas. Dengan begitu 50.000,50 tetap masuk
    # rentang 50.001-100.000 dan tidak jatuh di celah antara dua rentang.
    for bawah, atas in rentang:
        if nilai <= atas:
            return nama_rentang(bawah, atas)


# Tabel 4 jurnal: 0 menjadi No, 1 menjadi Yes.
YA_TIDAK = {0: "No", 1: "Yes"}

# Semua kategori yang mungkin untuk setiap atribut. Panjang setiap daftar adalah
# nilai k pada rumus Laplace Correction.
KATEGORI = {
    "CreditScore": [nama_rentang(b, a) for b, a in RENTANG["CreditScore"]],
    "Geography": ["France", "Germany", "Spain"],
    "Gender": ["Female", "Male"],
    "Age": [nama_rentang(b, a) for b, a in RENTANG["Age"]],
    "Tenure": [str(i) for i in range(11)],
    "Balance": [nama_rentang(b, a) for b, a in RENTANG["Balance"]],
    "NumOfProducts": ["1", "2", "3", "4"],
    "HasCrCard": ["No", "Yes"],
    "IsActiveMember": ["No", "Yes"],
    "EstimatedSalary": [nama_rentang(b, a) for b, a in RENTANG["EstimatedSalary"]],
}
ATRIBUT = list(KATEGORI)


def kelompokkan_data(df):
    """Mengubah seluruh tabel nasabah menjadi kategori. Tabel aslinya tidak berubah."""
    hasil = pd.DataFrame(index=df.index)
    for kolom in ATRIBUT:
        if kolom in RENTANG:
            hasil[kolom] = [kelompokkan_nilai(v, RENTANG[kolom]) for v in df[kolom]]
        elif kolom in ("HasCrCard", "IsActiveMember"):
            hasil[kolom] = [YA_TIDAK[v] for v in df[kolom]]
        elif kolom in ("Tenure", "NumOfProducts"):
            hasil[kolom] = [str(int(v)) for v in df[kolom]]
        else:  # Geography dan Gender sudah berupa kategori
            hasil[kolom] = df[kolom]
    return hasil


def periksa_nilai(kolom, nilai):
    """Mengembalikan pesan kesalahan, atau None jika nilainya benar."""
    if pd.isna(nilai):
        return "kosong"
    if kolom in ("Geography", "Gender"):
        if nilai not in KATEGORI[kolom]:
            return f"'{nilai}' tidak dikenal, pilihannya {', '.join(KATEGORI[kolom])}"
        return None

    angka = pd.to_numeric(nilai, errors="coerce")  # teks akan menjadi NaN
    if pd.isna(angka):
        return f"'{nilai}' bukan angka"
    if kolom in RENTANG:
        try:
            kelompokkan_nilai(angka, RENTANG[kolom])
        except ValueError as kesalahan:
            return str(kesalahan)
        return None

    pilihan = {"HasCrCard": [0, 1], "IsActiveMember": [0, 1],
               "Tenure": list(range(11)), "NumOfProducts": [1, 2, 3, 4]}[kolom]
    if angka not in pilihan:
        return f"{nilai} tidak sesuai, pilihannya {', '.join(map(str, pilihan))}"
    return None


def periksa_data(df):
    """Memeriksa data baru sebelum diprediksi. Daftar kosong berarti data aman."""
    kurang = [k for k in ATRIBUT if k not in df.columns]
    if kurang:
        return [f"Kolom tidak ditemukan: {', '.join(kurang)}"]
    if df.empty:
        return ["File tidak berisi data nasabah."]

    masalah = []
    for kolom in ATRIBUT:
        for nomor, nilai in enumerate(df[kolom], start=1):
            pesan = periksa_nilai(kolom, nilai)
            if pesan:
                masalah.append(f"Data ke-{nomor}, kolom {kolom}: {pesan}")
    return masalah
