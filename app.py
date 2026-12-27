"""
Aplikasi web Prediksi Churn Nasabah Bank. Jalankan dengan: python -m streamlit run app.py

File ini hanya mengatur tampilan. Rumusnya ada di naive_bayes.py, pengelompokan.py,
dan evaluasi.py.
"""
import csv
from pathlib import Path

import pandas as pd
import streamlit as st

from evaluasi import confusion_matrix, hitung_metrik
from naive_bayes import CHURN, TIDAK, NaiveBayes
from pengelompokan import ATRIBUT, KATEGORI, kelompokkan_data, periksa_data

FOLDER_DATA = Path(__file__).parent / "data"
BATAS = 0.5  # peluang churn >= 50% diprediksi churn

# Hasil Naive Bayes di Gambar 6 jurnal
CM_JURNAL = {"TP": 352, "FN": 436, "FP": 157, "TN": 3055}


@st.cache_resource  # Streamlit menjalankan ulang file ini pada setiap klik.
def siapkan():      # Dengan cache, data cukup dibaca dan model cukup dilatih sekali.
    latih = pd.read_csv(FOLDER_DATA / "data_training.csv")
    uji = pd.read_csv(FOLDER_DATA / "data_testing.csv")
    model = NaiveBayes(KATEGORI).latih(kelompokkan_data(latih), latih["Exited"])
    prediksi = (model.peluang_churn(kelompokkan_data(uji)) >= BATAS).astype(int)
    return latih, uji, model, confusion_matrix(uji["Exited"], prediksi)


def persen(angka):
    """0.8453 -> '84,53%'"""
    return f"{angka * 100:.2f}%".replace(".", ",")


def ribuan(angka):
    """6000 -> '6.000'"""
    return f"{angka:,}".replace(",", ".")


def tab_dataset(latih, uji):
    st.header("Dataset")
    st.write("Data nasabah bank dari Kaggle yang dipakai di jurnal, dibagi 6:4.")
    st.table(pd.DataFrame([
        {"Data": nama, "Jumlah": ribuan(len(df)),
         "Churn": ribuan(int((df["Exited"] == CHURN).sum())),
         "Tidak churn": ribuan(int((df["Exited"] == TIDAK).sum()))}
        for nama, df in (("Training", latih), ("Testing", uji))
    ]).set_index("Data"))

    pilihan = st.radio("Tampilkan", ["Training", "Testing"], horizontal=True)
    df = latih if pilihan == "Training" else uji
    st.subheader("Data asli")
    st.dataframe(df, height=250)
    st.subheader("Setelah dikelompokkan (Tabel 4 dan 5 jurnal)")
    st.write("Contoh: umur 39 menjadi 31-44. Data inilah yang dihitung oleh Naive Bayes.")
    kelompok = kelompokkan_data(df)
    kelompok["Exited"] = df["Exited"].map({CHURN: "Yes", TIDAK: "No"})
    st.dataframe(kelompok, height=250)


def tab_perhitungan(model, cm):
    st.header("Perhitungan Probabilitas")
    st.subheader("1. Peluang awal setiap kelas")
    n_churn, n_tidak = model.jumlah_kelas[CHURN], model.jumlah_kelas[TIDAK]
    total = n_churn + n_tidak
    st.latex(rf"P(Churn) = \frac{{{n_churn}}}{{{total}}} = {model.peluang_awal[CHURN]:.4f}"
             rf"\qquad P(Tidak) = \frac{{{n_tidak}}}{{{total}}} = {model.peluang_awal[TIDAK]:.4f}")

    st.subheader("2. Peluang setiap atribut")
    st.latex(r"P(nilai \mid kelas) = \frac{jumlah + 1}{n + k}")
    st.write("Tambahan 1 dan k adalah Laplace Correction, supaya tidak ada peluang yang nol.")
    atribut = st.selectbox("Pilih atribut", ATRIBUT, index=ATRIBUT.index("Age"))
    k, cacah, peluang = len(KATEGORI[atribut]), model.cacah[atribut], model.peluang[atribut]
    st.write(f"n churn = {n_churn}, n tidak churn = {n_tidak}, k = {k}")
    st.table(pd.DataFrame({
        "Jumlah churn": cacah[CHURN],
        "P(nilai | churn)": peluang[CHURN].map("{:.4f}".format),
        "Jumlah tidak churn": cacah[TIDAK],
        "P(nilai | tidak churn)": peluang[TIDAK].map("{:.4f}".format),
    }).rename_axis(atribut))

    st.subheader("3. Evaluasi pada data testing")
    metrik, jurnal = hitung_metrik(cm), hitung_metrik(CM_JURNAL)
    for kolom, nama in zip(st.columns(3), ["Akurasi", "Recall churn", "Precision churn"]):
        kolom.metric(nama, persen(metrik[nama]))
    st.table(pd.DataFrame(
        [[cm["TP"], cm["FP"]], [cm["FN"], cm["TN"]]],
        index=["Prediksi churn", "Prediksi tidak churn"],
        columns=["Sebenarnya churn", "Sebenarnya tidak churn"]))
    st.write("Perbandingan dengan jurnal:")
    st.table(pd.DataFrame({
        "Program ini": {nama: persen(v) for nama, v in metrik.items()},
        "Jurnal": {nama: persen(v) for nama, v in jurnal.items()}}))
    selalu_tidak = (cm["TN"] + cm["FP"]) / sum(cm.values())
    st.info(f"Menebak \"tidak churn\" untuk semua nasabah saja sudah benar "
            f"{persen(selalu_tidak)}, jadi akurasi perlu dibaca bersama recall. Model ini "
            f"melewatkan {cm['FN']} dari {cm['TP'] + cm['FN']} nasabah yang churn.")


def form_nasabah():
    """Menampilkan form. Mengembalikan data nasabah, atau None jika belum dikirim."""
    ya_tidak = {"Ya": 1, "Tidak": 0}
    with st.form("nasabah"):
        a, b = st.columns(2)
        nasabah = {
            "CreditScore": a.number_input("Skor kredit", 345, 850, 600),
            "Geography": a.selectbox("Negara", KATEGORI["Geography"], index=1),
            "Gender": a.selectbox("Jenis kelamin", KATEGORI["Gender"],
                                  format_func={"Female": "Perempuan", "Male": "Laki-laki"}.get),
            "Age": a.number_input("Umur", 17, 100, 48),
            "Tenure": a.number_input("Lama menjadi nasabah (tahun)", 0, 10, 3),
            "Balance": b.number_input("Saldo", 0.0, 300000.0, 120000.0, step=1000.0),
            "NumOfProducts": b.number_input("Jumlah produk", 1, 4, 1),
            "HasCrCard": ya_tidak[b.selectbox("Punya kartu kredit", ya_tidak)],
            "IsActiveMember": ya_tidak[b.selectbox("Nasabah aktif", ya_tidak, index=1)],
            "EstimatedSalary": b.number_input("Perkiraan gaji", 0.0, 200000.0, 80000.0,
                                              step=1000.0),
        }
        return nasabah if st.form_submit_button("Prediksi", type="primary") else None


def tampilkan_hasil(model, nasabah):
    kelompok = kelompokkan_data(pd.DataFrame([nasabah]))
    peluang = model.peluang_churn(kelompok)[0]
    if peluang >= BATAS:
        st.error(f"Prediksi: CHURN (peluang churn {persen(peluang)})")
    else:
        st.success(f"Prediksi: TIDAK CHURN (peluang churn {persen(peluang)})")

    st.subheader("Langkah hitung")
    langkah = model.langkah_hitung(kelompok.iloc[0])
    churn, tidak = langkah["Churn"].prod(), langkah["Tidak churn"].prod()
    st.table(langkah.set_index("Langkah").style.format(
        "{:.4f}", subset=["Churn", "Tidak churn"]))
    st.write("Semua angka di setiap kolom dikalikan, lalu dibagi dengan jumlah keduanya:")
    st.code(f"Skor churn       = {churn:.4e}\n"
            f"Skor tidak churn = {tidak:.4e}\n"
            f"P(churn | X)     = {churn:.4e} / ({churn:.4e} + {tidak:.4e}) = {peluang:.4f}",
            language=None)


def prediksi_file(model, contoh):
    st.write("Kolom yang diperlukan: " + ", ".join(ATRIBUT))
    st.download_button("Unduh contoh CSV", contoh.to_csv(index=False), "contoh_data_baru.csv")
    berkas = st.file_uploader("File CSV", type="csv")
    if berkas is None:
        return
    try:
        # sep=None: pemisah koma atau titik koma dikenali otomatis
        df = pd.read_csv(berkas, sep=None, engine="python", encoding="utf-8-sig")
    except (ValueError, csv.Error, pd.errors.ParserError):
        st.error("File tidak bisa dibaca. Pastikan formatnya CSV dan tidak kosong.")
        return
    masalah = periksa_data(df)
    if masalah:
        st.error("Data belum bisa diprediksi:\n\n" + "\n".join(f"- {m}" for m in masalah[:10]))
        if len(masalah) > 10:
            st.write(f"Masih ada {len(masalah) - 10} masalah lain.")
        return

    angka = df[ATRIBUT].apply(lambda k: k if k.name in ("Geography", "Gender") else pd.to_numeric(k))
    peluang = model.peluang_churn(kelompokkan_data(angka))
    hasil = df.assign(**{
        "Peluang churn": [persen(p) for p in peluang],
        "Prediksi": ["Churn" if p >= BATAS else "Tidak churn" for p in peluang]})
    st.success(f"{len(hasil)} nasabah diprediksi, {(peluang >= BATAS).sum()} di antaranya churn.")
    st.dataframe(hasil)
    st.download_button("Unduh hasil prediksi", hasil.to_csv(index=False), "hasil_prediksi.csv")


def tab_prediksi(model, contoh):
    st.header("Prediksi Data Baru")
    satu, banyak = st.tabs(["Satu nasabah", "Banyak nasabah (CSV)"])
    with satu:
        nasabah = form_nasabah()
        if nasabah:
            tampilkan_hasil(model, nasabah)
    with banyak:
        prediksi_file(model, contoh)


st.set_page_config(page_title="Prediksi Churn Nasabah Bank", layout="wide")
st.title("Prediksi Churn Nasabah Bank dengan Naive Bayes")
latih, uji, model, cm = siapkan()
tab1, tab2, tab3 = st.tabs(
    ["1. Dataset", "2. Perhitungan Probabilitas", "3. Prediksi Data Baru"])
with tab1:
    tab_dataset(latih, uji)
with tab2:
    tab_perhitungan(model, cm)
with tab3:
    tab_prediksi(model, uji[ATRIBUT].head(3))
