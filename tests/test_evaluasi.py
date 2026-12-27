"""Tes untuk evaluasi.py"""
import pandas as pd
import pytest

from evaluasi import confusion_matrix, hitung_metrik


def test_confusion_matrix():
    asli = pd.Series([1, 1, 1, 0, 0, 0, 0])
    prediksi = [1, 0, 0, 1, 0, 0, 0]
    assert confusion_matrix(asli, prediksi) == {"TP": 1, "FN": 2, "FP": 1, "TN": 3}


def test_metrik_cocok_dengan_gambar_6_jurnal():
    metrik = hitung_metrik({"TP": 352, "FP": 157, "FN": 436, "TN": 3055})
    assert metrik["Akurasi"] == pytest.approx(0.85175)  # jurnal menampilkan 85.17%
    assert round(metrik["Recall churn"] * 100, 2) == 44.67
    assert round(metrik["Recall tidak churn"] * 100, 2) == 95.11
    assert round(metrik["Precision churn"] * 100, 2) == 69.16
    assert round(metrik["Precision tidak churn"] * 100, 2) == 87.51


def test_tidak_ada_prediksi_churn_tidak_error():
    assert hitung_metrik({"TP": 0, "FP": 0, "FN": 2, "TN": 3})["Precision churn"] == 0
