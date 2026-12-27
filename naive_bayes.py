"""
Naive Bayes kategorik yang ditulis sendiri, sesuai rumus di jurnal.

Rumus (1), Teorema Bayes:      P(H | X) = P(X | H) . P(H) / P(X)
Rumus (2), Laplace Correction: P(nilai | kelas) = (jumlah + 1) / (n + k)
    jumlah = banyaknya data di kelas itu yang memiliki nilai tersebut
    n      = banyaknya data di kelas itu
    k      = banyaknya kategori pada atribut itu
"""
import pandas as pd

CHURN, TIDAK = 1, 0  # sama dengan isi kolom Exited


class NaiveBayes:
    def __init__(self, kategori):
        """kategori: dictionary berisi daftar kategori setiap atribut."""
        self.kategori = kategori

    def latih(self, X, y):
        """Belajar dari data training. "Belajar" di sini artinya mencacah."""
        # n: jumlah data setiap kelas
        self.jumlah_kelas = {kelas: int((y == kelas).sum()) for kelas in (CHURN, TIDAK)}

        # P(H): peluang awal setiap kelas, sebelum melihat ciri nasabah
        self.peluang_awal = {kelas: n / len(y) for kelas, n in self.jumlah_kelas.items()}

        self.cacah = {}    # berapa kali setiap nilai muncul di setiap kelas
        self.peluang = {}  # P(nilai | kelas) setelah Laplace Correction
        for atribut, daftar in self.kategori.items():
            cacah = pd.DataFrame({
                kelas: X.loc[y == kelas, atribut].value_counts()
                for kelas in (CHURN, TIDAK)
            }).reindex(daftar).fillna(0).astype(int)  # nilai yang tidak muncul = 0

            k = len(daftar)
            self.cacah[atribut] = cacah
            self.peluang[atribut] = pd.DataFrame({
                kelas: (cacah[kelas] + 1) / (self.jumlah_kelas[kelas] + k)
                for kelas in (CHURN, TIDAK)
            })
        return self

    def peluang_churn(self, X):
        """Menghitung P(churn | ciri nasabah) untuk setiap baris."""
        skor = {}
        for kelas in (CHURN, TIDAK):
            # Mulai dari P(H), lalu kalikan dengan P(nilai | kelas) setiap atribut.
            # Atribut dianggap saling bebas; inilah arti kata "naive".
            hasil = pd.Series(self.peluang_awal[kelas], index=X.index)
            for atribut in self.kategori:
                hasil = hasil * X[atribut].map(self.peluang[atribut][kelas])
            skor[kelas] = hasil
        # P(X) adalah jumlah skor kedua kelas, sehingga total peluangnya menjadi 1.
        return (skor[CHURN] / (skor[CHURN] + skor[TIDAK])).to_numpy()

    def langkah_hitung(self, nasabah):
        """Menampilkan setiap angka yang dikalikan untuk satu nasabah."""
        total = sum(self.jumlah_kelas.values())
        baris = [{
            "Langkah": "P(kelas)",
            "Hitungan churn": f"{self.jumlah_kelas[CHURN]} / {total}",
            "Churn": self.peluang_awal[CHURN],
            "Hitungan tidak churn": f"{self.jumlah_kelas[TIDAK]} / {total}",
            "Tidak churn": self.peluang_awal[TIDAK],
        }]
        for atribut, daftar in self.kategori.items():
            nilai, k = nasabah[atribut], len(daftar)
            cacah, peluang = self.cacah[atribut], self.peluang[atribut]

            def pecahan(kelas):
                return f"({cacah.loc[nilai, kelas]} + 1) / ({self.jumlah_kelas[kelas]} + {k})"

            baris.append({
                "Langkah": f"P({atribut} = {nilai} | kelas)",
                "Hitungan churn": pecahan(CHURN),
                "Churn": peluang.loc[nilai, CHURN],
                "Hitungan tidak churn": pecahan(TIDAK),
                "Tidak churn": peluang.loc[nilai, TIDAK],
            })
        return pd.DataFrame(baris)
