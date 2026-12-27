"""Tes untuk pengelompokan.py"""
import pandas as pd
import pytest

from pengelompokan import (
    KATEGORI, RENTANG, kelompokkan_data, kelompokkan_nilai, periksa_data,
)

NASABAH = {
    "CreditScore": 600, "Geography": "Germany", "Gender": "Female", "Age": 48,
    "Tenure": 3, "Balance": 120000.0, "NumOfProducts": 1, "HasCrCard": 1,
    "IsActiveMember": 0, "EstimatedSalary": 80000.0,
}


def data(**ubah):
    return pd.DataFrame([{**NASABAH, **ubah}])


@pytest.mark.parametrize("kolom, nilai, harapan", [
    ("Age", 17, "17-30"), ("Age", 30, "17-30"), ("Age", 31, "31-44"),
    ("Age", 100, "87-100"),
    ("CreditScore", 366, "345-366"), ("CreditScore", 367, "367-388"),
    ("CreditScore", 850, "829-850"),
    ("Balance", 0, "0-50.000"), ("Balance", 50000, "0-50.000"),
    ("Balance", 50000.5, "50.001-100.000"),  # tidak boleh jatuh di celah
    ("Balance", 250898.09, "250.001-300.000"),
    ("EstimatedSalary", 200000, "150.001-200.000"),
])
def test_nilai_masuk_rentang_tabel_5(kolom, nilai, harapan):
    assert kelompokkan_nilai(nilai, RENTANG[kolom]) == harapan


@pytest.mark.parametrize("nilai", [16, 101])
def test_nilai_di_luar_rentang_ditolak(nilai):
    with pytest.raises(ValueError, match="di luar rentang"):
        kelompokkan_nilai(nilai, RENTANG["Age"])


def test_jumlah_kategori_sesuai_jurnal():
    assert {k: len(v) for k, v in KATEGORI.items()} == {
        "CreditScore": 23, "Geography": 3, "Gender": 2, "Age": 6, "Tenure": 11,
        "Balance": 6, "NumOfProducts": 4, "HasCrCard": 2, "IsActiveMember": 2,
        "EstimatedSalary": 4,
    }


def test_kelompokkan_data_mengubah_semua_atribut():
    assert kelompokkan_data(data()).iloc[0].to_dict() == {
        "CreditScore": "587-608", "Geography": "Germany", "Gender": "Female",
        "Age": "45-58", "Tenure": "3", "Balance": "100.001-150.000",
        "NumOfProducts": "1", "HasCrCard": "Yes",
        "IsActiveMember": "No", "EstimatedSalary": "50.001-100.000",
    }


def test_data_benar_tidak_ada_masalah():
    assert periksa_data(data()) == []


def test_kolom_kurang_disebutkan():
    assert periksa_data(data().drop(columns=["Age", "Gender"])) == [
        "Kolom tidak ditemukan: Gender, Age"
    ]


@pytest.mark.parametrize("ubah, kolom", [
    ({"Age": 101}, "Age"), ({"Age": None}, "Age"), ({"Balance": "banyak"}, "Balance"),
    ({"Geography": "Indonesia"}, "Geography"), ({"NumOfProducts": 5}, "NumOfProducts"),
    ({"HasCrCard": 2}, "HasCrCard"), ({"Tenure": 2.5}, "Tenure"),
    ({"Gender": None}, "Gender"),
])
def test_isi_salah_menyebut_baris_dan_kolom(ubah, kolom):
    masalah = periksa_data(pd.concat([data(), data(**ubah)], ignore_index=True))
    assert len(masalah) == 1
    assert masalah[0].startswith(f"Data ke-2, kolom {kolom}:")


def test_data_kosong_ditolak():
    assert periksa_data(data().iloc[:0]) == ["File tidak berisi data nasabah."]
