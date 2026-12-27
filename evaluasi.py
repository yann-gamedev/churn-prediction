"""Tahap "Assess" di jurnal: menilai hasil prediksi pada data testing."""


def confusion_matrix(asli, prediksi):
    """Mencacah prediksi benar dan salah. Kelas positif adalah churn (1)."""
    cm = {"TP": 0, "FN": 0, "FP": 0, "TN": 0}
    for a, p in zip(asli, prediksi):
        if a == 1 and p == 1:
            cm["TP"] += 1  # churn, ditebak churn
        elif a == 1:
            cm["FN"] += 1  # churn, tetapi ditebak tidak churn (terlewat)
        elif p == 1:
            cm["FP"] += 1  # tidak churn, tetapi ditebak churn (salah alarm)
        else:
            cm["TN"] += 1  # tidak churn, ditebak tidak churn
    return cm


def bagi(atas, bawah):
    """Pembagian yang aman: hasilnya 0 jika pembaginya 0."""
    return atas / bawah if bawah else 0.0


def hitung_metrik(cm):
    """Rumus (5), (6), dan (7) di jurnal."""
    tp, fn, fp, tn = cm["TP"], cm["FN"], cm["FP"], cm["TN"]
    return {
        "Akurasi": bagi(tp + tn, tp + tn + fp + fn),
        "Recall churn": bagi(tp, tp + fn),
        "Recall tidak churn": bagi(tn, tn + fp),
        "Precision churn": bagi(tp, tp + fp),
        "Precision tidak churn": bagi(tn, tn + fn),
    }
