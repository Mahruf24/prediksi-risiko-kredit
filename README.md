# Prediksi Risiko Kredit Nasabah (Logistic Regression vs Random Forest)

Project Data Mining S1 Informatika untuk memprediksi risiko gagal bayar (*default*) nasabah lembaga keuangan menggunakan algoritma **Logistic Regression** dan **Random Forest**, dilengkapi aplikasi web interaktif berbasis **Streamlit**.

## Dataset
- Sumber: [Credit Risk Dataset — Kaggle (Lao Tse)](https://www.kaggle.com/datasets/laotse/credit-risk-dataset)
- Total data awal: 32.581 baris, 12 atribut.
- Data bersih setelah preprocessing: 32.409 baris (78,13% Aman, 21,87% Berisiko).

## Struktur Folder
- `dataset/` : File dataset `credit_risk_dataset.csv`
- `src/` : Kode `preprocessing.py`, `train_models.py`, dan `evaluate.py`
- `models/` : Model terlatih (`.joblib`), hasil evaluasi (`.json`), dan grafik (`.png`)
- `app.py` : Aplikasi web Streamlit

## Cara Menjalankan
1. Aktifkan *virtual environment*:
   `.\venv\Scripts\Activate.ps1`
2. Install library:
   `pip install -r requirements.txt`
3. Jalankan pipeline training & evaluasi:
   `python src/train_models.py`
   `python src/evaluate.py`
4. Jalankan aplikasi Streamlit:
   `streamlit run app.py`