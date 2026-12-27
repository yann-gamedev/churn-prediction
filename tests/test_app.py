"""Tes untuk app.py: menjalankan aplikasinya tanpa browser."""
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest


@pytest.fixture
def app():
    halaman = AppTest.from_file("../app.py", default_timeout=60).run()
    assert not halaman.exception
    return halaman


def test_tiga_tab(app):
    assert [t.label for t in app.tabs[:3]] == [
        "1. Dataset", "2. Perhitungan Probabilitas", "3. Prediksi Data Baru"]


def test_metrik_testing(app):
    nilai = {m.label: m.value for m in app.metric}
    assert nilai["Akurasi"] == "84,52%"  # tepatnya 84,525%
    assert nilai["Recall churn"] == "42,70%"
    assert nilai["Precision churn"] == "69,60%"


def test_prediksi_satu_nasabah(app):
    # Nilai awal form = contoh nasabah yang hasilnya sudah dihitung terpisah.
    app.button[0].click().run()
    assert not app.exception
    assert "CHURN" in app.error[0].value
    assert "88,49%" in app.error[0].value


def test_prediksi_file_csv(app):
    uji = pd.read_csv("data/data_testing.csv").head(5).drop(columns="Exited")
    app.file_uploader[0].upload("baru.csv", uji.to_csv(index=False).encode(), "text/csv").run()
    assert not app.exception
    assert any("5 nasabah" in s.value for s in app.success)


def test_file_csv_salah_memberi_pesan(app):
    app.file_uploader[0].upload("salah.csv", b"Nama,Umur\nBudi,20\n", "text/csv").run()
    assert not app.exception
    assert any("Kolom tidak ditemukan" in e.value for e in app.error)


@pytest.mark.parametrize("isi", [b"", b"\xff\xfe\x00\x01"])
def test_file_rusak_tidak_membuat_aplikasi_error(app, isi):
    app.file_uploader[0].upload("rusak.csv", isi, "text/csv").run()
    assert not app.exception
    assert len(app.error) == 1


def test_csv_titik_koma_dari_excel(app):
    uji = pd.read_csv("data/data_testing.csv").head(5)
    app.file_uploader[0].upload("excel.csv", uji.to_csv(index=False, sep=";").encode(), "text/csv").run()
    assert not app.exception
    assert any("5 nasabah" in s.value for s in app.success)
