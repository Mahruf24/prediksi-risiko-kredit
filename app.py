import os
import json
import joblib
import pandas as pd
import streamlit as st
from src.preprocessing import load_and_clean_data

st.set_page_config(
    page_title="Prediksi Risiko Kredit Nasabah",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Styling ringan agar tampilan modern dan rapi
st.markdown(
    """
    <style>
    .main-header {
        font-size: 2rem;
        font-weight: 700;
        color: #1f3a60;
        margin-bottom: 0.25rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #556677;
        margin-bottom: 1.5rem;
    }
    .pred-box {
        padding: 1.2rem;
        border-radius: 10px;
        border: 1px solid #e0e6ed;
        background-color: #f8fafc;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts():
    preprocessor = joblib.load("models/preprocessor.joblib")
    lr_model = joblib.load("models/logistic_regression.joblib")
    rf_model = joblib.load("models/random_forest.joblib")
    with open("models/evaluation_results.json", "r") as f:
        eval_results = json.load(f)
    return preprocessor, lr_model, rf_model, eval_results


@st.cache_data
def load_dataset_info():
    df_clean, stats = load_and_clean_data("dataset/credit_risk_dataset.csv")
    return df_clean, stats


# Cek ketersediaan model
if not os.path.exists("models/random_forest.joblib"):
    st.error("Model belum ditemukan. Jalankan `python src/train_models.py` dan `python src/evaluate.py` terlebih dahulu.")
    st.stop()

preprocessor, lr_model, rf_model, eval_results = load_artifacts()
df_clean, stats = load_dataset_info()

# Sidebar Navigasi
st.sidebar.title("🏦 Navigasi Aplikasi")
menu = st.sidebar.radio(
    "Pilih Halaman:",
    [
        "Dashboard Utama",
        "Informasi Dataset",
        "Visualisasi & Evaluasi",
        "Prediksi Risiko Kredit",
    ],
)
st.sidebar.markdown("---")
st.sidebar.info(
    "**Project Data Mining**\n\n"
    "Prediksi Risiko Kredit Nasabah menggunakan **Logistic Regression** dan **Random Forest**."
)

# ==============================================================================
# HALAMAN 1: DASHBOARD UTAMA
# ==============================================================================
if menu == "Dashboard Utama":
    st.markdown('<div class="main-header">Prediksi Risiko Kredit Nasabah</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Perbandingan Algoritma Logistic Regression dan Random Forest pada Lembaga Keuangan</div>',
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Data Bersih", f"{stats['final_rows']:,}")
    col2.metric("Nasabah Aman (0)", f"{stats['class_distribution'][0]:,}")
    col3.metric("Nasabah Berisiko (1)", f"{stats['class_distribution'][1]:,}")
    col4.metric("Model Terbaik (ROC-AUC)", "Random Forest", f"{eval_results['Random Forest']['ROC-AUC']:.4f}")

    st.markdown("### Ringkasan Performa Kedua Algoritma")
    comp_df = pd.DataFrame(eval_results).T[
        ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "FN", "FP"]
    ]
    comp_df = comp_df.rename(columns={"FN": "False Negative", "FP": "False Positive"})
    st.dataframe(comp_df, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.success(
            "**Keunggulan Random Forest:**\n"
            f"- Accuracy tertinggi (**{eval_results['Random Forest']['Accuracy']*100:.2f}%**) dan Precision (**{eval_results['Random Forest']['Precision']*100:.2f}%**).\n"
            f"- ROC-AUC tertinggi (**{eval_results['Random Forest']['ROC-AUC']:.4f}**), sangat baik membedakan profil nasabah aman vs berisiko."
        )
    with c2:
        st.warning(
            "**Catatan Khusus False Negative (Risiko Kredit Macet):**\n"
            f"- Logistic Regression mencatat False Negative lebih rendah (**{eval_results['Logistic Regression']['FN']}** kasus vs **{eval_results['Random Forest']['FN']}** kasus).\n"
            "- Gunakan halaman **Prediksi Risiko Kredit** untuk membandingkan hasil kedua model secara langsung."
        )

# ==============================================================================
# HALAMAN 2: INFORMASI DATASET
# ==============================================================================
elif menu == "Informasi Dataset":
    st.markdown('<div class="main-header">Informasi Dataset</div>', unsafe_allow_html=True)
    st.write(
        "Dataset yang digunakan adalah **Credit Risk Dataset** dari Kaggle (`laotse/credit-risk-dataset`), "
        "yang berisi profil finansial dan riwayat kredit nasabah."
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Baris Awal", f"{stats['initial_rows']:,}")
    c2.metric("Duplikat & Outlier Dihapus", f"{stats['duplicates_removed'] + stats['outliers_removed']:,}")
    c3.metric("Baris Siap Latih", f"{stats['final_rows']:,}")

    st.markdown("### Penjelasan Atribut")
    attr_info = pd.DataFrame([
        ("person_age", "Numerik", "Usia nasabah (tahun)"),
        ("person_income", "Numerik", "Pendapatan tahunan nasabah (USD)"),
        ("person_home_ownership", "Kategorikal", "Status kepemilikan rumah (RENT, OWN, MORTGAGE, OTHER)"),
        ("person_emp_length", "Numerik", "Lama bekerja nasabah (tahun)"),
        ("loan_intent", "Kategorikal", "Tujuan pinjaman (EDUCATION, MEDICAL, VENTURE, dll.)"),
        ("loan_grade", "Ordinal", "Peringkat kelayakan kredit (A terbaik – G terburuk)"),
        ("loan_amnt", "Numerik", "Jumlah pinjaman yang diajukan"),
        ("loan_int_rate", "Numerik", "Suku bunga pinjaman (%)"),
        ("loan_percent_income", "Numerik", "Rasio jumlah pinjaman terhadap pendapatan tahunan"),
        ("cb_person_default_on_file", "Kategorikal", "Riwayat gagal bayar/keterlambatan sebelumnya (Y/N)"),
        ("cb_person_cred_hist_length", "Numerik", "Lama riwayat kredit nasabah (tahun)"),
        ("loan_status (Target)", "Biner", "0 = Aman (Non-Default), 1 = Berisiko (Default)"),
    ], columns=["Atribut", "Tipe", "Keterangan"])
    st.table(attr_info)

    st.markdown("### Sampel Data Bersih (10 Baris Pertama)")
    st.dataframe(df_clean.head(10), use_container_width=True)

    st.markdown("### Statistik Deskriptif Fitur Numerik")
    st.dataframe(df_clean.describe().T, use_container_width=True)

# ==============================================================================
# HALAMAN 3: VISUALISASI & EVALUASI
# ==============================================================================
elif menu == "Visualisasi & Evaluasi":
    st.markdown('<div class="main-header">Visualisasi Data & Evaluasi Model</div>', unsafe_allow_html=True)

    plot_files = {
        "Distribusi Risiko Kredit": "models/plots/distribusi_risiko.png",
        "Perbandingan Accuracy": "models/plots/perbandingan_accuracy.png",
        "Confusion Matrix": "models/plots/confusion_matrix.png",
        "Perbandingan Precision, Recall, F1-Score & ROC-AUC": "models/plots/perbandingan_metrik.png",
        "Kurva ROC-AUC": "models/plots/roc_curve.png",
        "Top 10 Fitur Paling Berpengaruh (Random Forest)": "models/plots/feature_importance_rf.png",
    }

    c1, c2 = st.columns(2)
    items = list(plot_files.items())
    for idx, (title, path) in enumerate(items):
        target_col = c1 if idx % 2 == 0 else c2
        with target_col:
            st.subheader(title)
            if os.path.exists(path):
                st.image(path, use_container_width=True)
            else:
                st.warning(f"Grafik `{path}` belum tersedia.")

# ==============================================================================
# HALAMAN 4: PREDIKSI RISIKO KREDIT NASABAH
# ==============================================================================
elif menu == "Prediksi Risiko Kredit":
    st.markdown('<div class="main-header">Prediksi Risiko Kredit Nasabah</div>', unsafe_allow_html=True)
    st.write("Masukkan data karakteristik calon nasabah di bawah ini untuk memprediksi risiko kredit.")

    with st.form("form_prediksi"):
        col1, col2, col3 = st.columns(3)

        with col1:
            person_age = st.number_input("Usia Nasabah (tahun)", min_value=18, max_value=100, value=28)
            person_income = st.number_input("Pendapatan Tahunan (USD)", min_value=1000, max_value=10000000, value=50000, step=1000)
            person_emp_length = st.number_input("Lama Bekerja (tahun)", min_value=0.0, max_value=60.0, value=4.0, step=0.5)
            person_home_ownership = st.selectbox("Status Kepemilikan Rumah", ["RENT", "MORTGAGE", "OWN", "OTHER"])

        with col2:
            loan_amnt = st.number_input("Jumlah Pinjaman (USD)", min_value=500, max_value=1000000, value=10000, step=500)
            loan_int_rate = st.number_input("Suku Bunga Pinjaman (%)", min_value=1.0, max_value=35.0, value=11.0, step=0.1)
            loan_intent = st.selectbox(
                "Tujuan Pinjaman",
                ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"],
            )
            loan_grade = st.selectbox("Grade Pinjaman (A Terbaik - G Terburuk)", ["A", "B", "C", "D", "E", "F", "G"])

        with col3:
            cb_person_default_on_file = st.selectbox("Pernah Gagal Bayar / Menunggak?", ["N", "Y"], format_func=lambda x: "Tidak (N)" if x == "N" else "Ya (Y)")
            cb_person_cred_hist_length = st.number_input("Lama Riwayat Kredit (tahun)", min_value=0, max_value=50, value=5)
            loan_percent_income = round(loan_amnt / max(person_income, 1), 4)
            st.metric("Rasio Pinjaman / Pendapatan", f"{loan_percent_income:.2%}")

        submitted = st.form_submit_button("🔍 Prediksi Risiko Kredit", use_container_width=True)

    if submitted:
        input_df = pd.DataFrame([{
            "person_age": person_age,
            "person_income": person_income,
            "person_home_ownership": person_home_ownership,
            "person_emp_length": person_emp_length,
            "loan_intent": loan_intent,
            "loan_grade": loan_grade,
            "loan_amnt": loan_amnt,
            "loan_int_rate": loan_int_rate,
            "loan_percent_income": loan_percent_income,
            "cb_person_default_on_file": cb_person_default_on_file,
            "cb_person_cred_hist_length": cb_person_cred_hist_length,
        }])

        input_proc = preprocessor.transform(input_df)

        lr_pred = int(lr_model.predict(input_proc)[0])
        lr_prob = float(lr_model.predict_proba(input_proc)[0][1])

        rf_pred = int(rf_model.predict(input_proc)[0])
        rf_prob = float(rf_model.predict_proba(input_proc)[0][1])

        st.markdown("---")
        st.subheader("Hasil Prediksi & Perbandingan Algoritma")

        res_col1, res_col2 = st.columns(2)
        with res_col1:
            st.markdown("### 1. Logistic Regression")
            if lr_pred == 1:
                st.error(f"**BERISIKO (Default)** — Probabilitas Risiko: **{lr_prob*100:.2f}%**")
            else:
                st.success(f"**AMAN (Non-Default)** — Probabilitas Risiko: **{lr_prob*100:.2f}%**")
            st.progress(min(max(lr_prob, 0.0), 1.0))

        with res_col2:
            st.markdown("### 2. Random Forest")
            if rf_pred == 1:
                st.error(f"**BERISIKO (Default)** — Probabilitas Risiko: **{rf_prob*100:.2f}%**")
            else:
                st.success(f"**AMAN (Non-Default)** — Probabilitas Risiko: **{rf_prob*100:.2f}%**")
            st.progress(min(max(rf_prob, 0.0), 1.0))

        # Tabel Perbandingan Hasil
        st.markdown("#### Ringkasan Perbandingan Prediksi")
        compare_pred = pd.DataFrame([
            {
                "Algoritma": "Logistic Regression",
                "Prediksi": "Berisiko (1)" if lr_pred == 1 else "Aman (0)",
                "Probabilitas Risiko": f"{lr_prob*100:.2f}%",
                "Probabilitas Aman": f"{(1-lr_prob)*100:.2f}%",
            },
            {
                "Algoritma": "Random Forest",
                "Prediksi": "Berisiko (1)" if rf_pred == 1 else "Aman (0)",
                "Probabilitas Risiko": f"{rf_prob*100:.2f}%",
                "Probabilitas Aman": f"{(1-rf_prob)*100:.2f}%",
            },
        ])
        st.table(compare_pred)

        # Kesimpulan Prediksi
        st.markdown("#### Kesimpulan Prediksi")
        if lr_pred == 1 and rf_pred == 1:
            st.error(
                "**Kesimpulan: Nasabah Terindikasi BERISIKO TINGGI.** Kedua algoritma sepakat memprediksi adanya risiko gagal bayar. "
                "Disarankan untuk **menolak pengajuan** atau meminta **jaminan tambahan / penyesuaian plafon pinjaman**."
            )
        elif lr_pred == 0 and rf_pred == 0:
            st.success(
                "**Kesimpulan: Nasabah Terindikasi AMAN (Layak Kredit).** Kedua algoritma sepakat bahwa profil nasabah memiliki risiko gagal bayar yang rendah."
            )
        else:
            st.warning(
                "**Kesimpulan: Perlu Tinjauan Manual Lanjutan.** Kedua algoritma memberikan hasil yang berbeda. "
                "Secara umum **Random Forest** lebih akurat (ROC-AUC 0,9358), namun **Logistic Regression** lebih sensitif mendeteksi nasabah berisiko (Recall 78,21%). "
                "Analis kredit disarankan memverifikasi ulang dokumen penghasilan dan riwayat pembayaran nasabah."
            )