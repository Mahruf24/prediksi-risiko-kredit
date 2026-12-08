import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, OneHotEncoder

NUMERIC_FEATURES = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
]

ORDINAL_FEATURES = ["loan_grade", "cb_person_default_on_file"]
NOMINAL_FEATURES = ["person_home_ownership", "loan_intent"]
TARGET_COL = "loan_status"


def load_and_clean_data(filepath: str = "dataset/credit_risk_dataset.csv") -> tuple[pd.DataFrame, dict]:
    """Membaca dataset, merapikan nama kolom, menghapus duplikat dan outlier ekstrem."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset tidak ditemukan di: {filepath}")

    df = pd.read_csv(filepath)
    stats = {
        "initial_rows": len(df),
        "initial_cols": df.shape[1],
        "missing_before": df.isnull().sum().to_dict(),
    }

    # Perbaiki typo nama kolom tanpa mengubah makna data
    if "cb_preson_cred_hist_length" in df.columns:
        df = df.rename(columns={"cb_preson_cred_hist_length": "cb_person_cred_hist_length"})

    # Hapus data duplikat
    duplicates_count = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    stats["duplicates_removed"] = duplicates_count

    # Hapus outlier tidak masuk akal (usia > 100 atau lama bekerja > 60 tahun)
    before_outlier = len(df)
    df = df[(df["person_age"] <= 100) & (df["person_emp_length"].isna() | (df["person_emp_length"] <= 60))]
    df = df.reset_index(drop=True)
    stats["outliers_removed"] = before_outlier - len(df)
    stats["final_rows"] = len(df)
    stats["class_distribution"] = df[TARGET_COL].value_counts().to_dict()

    return df, stats


def split_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """Memisahkan fitur (X) dan target (y) menjadi data training dan testing secara stratified."""
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    return train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )


def build_preprocessor() -> ColumnTransformer:
    """Membangun pipeline preprocessing untuk mencegah data leakage."""
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    ordinal_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(
            categories=[
                ["A", "B", "C", "D", "E", "F", "G"],
                ["N", "Y"],
            ],
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )),
    ])

    nominal_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("ord", ordinal_transformer, ORDINAL_FEATURES),
            ("nom", nominal_transformer, NOMINAL_FEATURES),
        ],
        remainder="drop",
    )
    return preprocessor


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Mengambil nama fitur hasil transformasi ColumnTransformer."""
    num_names = NUMERIC_FEATURES
    ord_names = ORDINAL_FEATURES
    nom_encoder = preprocessor.named_transformers_["nom"].named_steps["encoder"]
    nom_names = list(nom_encoder.get_feature_names_out(NOMINAL_FEATURES))
    return num_names + ord_names + nom_names


if __name__ == "__main__":
    df, stats = load_and_clean_data()
    print("=== LAPORAN EKSPLORASI & PREPROCESSING DATA ===")
    print(f"Jumlah baris awal       : {stats['initial_rows']}")
    print(f"Jumlah kolom            : {stats['initial_cols']}")
    print(f"Duplikat dihapus        : {stats['duplicates_removed']}")
    print(f"Outlier ekstrem dihapus : {stats['outliers_removed']}")
    print(f"Jumlah baris bersih     : {stats['final_rows']}")
    print("\nMissing values awal per kolom:")
    for col, val in stats["missing_before"].items():
        if val > 0:
            print(f"  - {col}: {val}")

    print("\nDistribusi Target (loan_status):")
    for k, v in stats["class_distribution"].items():
        label = "Aman (0)" if k == 0 else "Berisiko (1)"
        pct = (v / stats["final_rows"]) * 100
        print(f"  - {label}: {v} ({pct:.2f}%)")

    X_train, X_test, y_train, y_test = split_data(df)
    preprocessor = build_preprocessor()
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)

    print(f"\nUkuran X_train setelah preprocessing : {X_train_proc.shape}")
    print(f"Ukuran X_test setelah preprocessing  : {X_test_proc.shape}")
    print("Missing values setelah preprocessing :", np.isnan(X_train_proc).sum())