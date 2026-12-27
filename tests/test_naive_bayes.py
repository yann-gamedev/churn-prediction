"""Tes untuk naive_bayes.py"""
import numpy as np
import pandas as pd
import pytest
from sklearn.naive_bayes import CategoricalNB

from naive_bayes import NaiveBayes
from pengelompokan import ATRIBUT, KATEGORI, kelompokkan_data


@pytest.fixture
def model_kecil():
    """Data kecil yang bisa dihitung dengan tangan: 2 churn, 4 tidak churn."""
    X = pd.DataFrame({"Warna": ["A", "A", "B", "B", "B", "A"]})
    y = pd.Series([1, 1, 0, 0, 0, 0])
    return NaiveBayes({"Warna": ["A", "B", "C"]}).latih(X, y)


def test_peluang_awal(model_kecil):
    assert model_kecil.peluang_awal == {1: pytest.approx(2 / 6), 0: pytest.approx(4 / 6)}


def test_peluang_atribut_memakai_laplace(model_kecil):
    tabel = model_kecil.peluang["Warna"]
    assert tabel.loc["A", 1] == pytest.approx((2 + 1) / (2 + 3))
    assert tabel.loc["B", 1] == pytest.approx((0 + 1) / (2 + 3))  # tidak nol
    assert tabel.loc["C", 0] == pytest.approx((0 + 1) / (4 + 3))
    assert tabel.sum().tolist() == pytest.approx([1, 1])


def test_peluang_churn_dihitung_dengan_teorema_bayes(model_kecil):
    churn, tidak = (2 / 6) * (3 / 5), (4 / 6) * (2 / 7)
    hasil = model_kecil.peluang_churn(pd.DataFrame({"Warna": ["A"]}))
    assert hasil.tolist() == pytest.approx([churn / (churn + tidak)])


@pytest.fixture(scope="module")
def nyata():
    latih, uji = pd.read_csv("data/data_training.csv"), pd.read_csv("data/data_testing.csv")
    X, X_uji = kelompokkan_data(latih), kelompokkan_data(uji)
    return X, latih["Exited"], X_uji, uji["Exited"], NaiveBayes(KATEGORI).latih(X, latih["Exited"])


def test_sama_dengan_scikit_learn(nyata):
    X, y, X_uji, _, model = nyata

    def kode(tabel):
        return np.column_stack([tabel[a].map(KATEGORI[a].index) for a in ATRIBUT])

    pembanding = CategoricalNB(alpha=1, min_categories=[len(KATEGORI[a]) for a in ATRIBUT])
    pembanding.fit(kode(X), y)
    np.testing.assert_allclose(
        model.peluang_churn(X_uji), pembanding.predict_proba(kode(X_uji))[:, 1])


def test_langkah_hitung_menghasilkan_peluang_yang_sama(nyata):
    _, _, X_uji, _, model = nyata
    nasabah = X_uji.iloc[0]
    langkah = model.langkah_hitung(nasabah)
    assert len(langkah) == 11  # peluang awal + 10 atribut
    skor = langkah[["Churn", "Tidak churn"]].prod()
    assert skor["Churn"] / skor.sum() == pytest.approx(model.peluang_churn(X_uji.iloc[:1])[0])


def test_langkah_hitung_menampilkan_pecahan(model_kecil):
    baris = model_kecil.langkah_hitung(pd.Series({"Warna": "A"})).iloc[1]
    assert baris["Langkah"] == "P(Warna = A | kelas)"
    assert baris["Hitungan churn"] == "(2 + 1) / (2 + 3)"
    assert baris["Hitungan tidak churn"] == "(1 + 1) / (4 + 3)"
