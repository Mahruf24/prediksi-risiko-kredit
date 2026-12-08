import os
import sys
from pathlib import Path
import joblib
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.preprocessing import (
    load_and_clean_data,
    split_data,
    build_preprocessor,
    get_feature_names,
)


def train_and_save_models(
    data_path: str = "dataset/credit_risk_dataset.csv",
    model_dir: str = "models",
):
    os.makedirs(model_dir, exist_ok=True)

    # 1. Load & bersihkan data
    df, stats = load_and_clean_data(data_path)

    # 2. Split data SEBELUM preprocessing untuk mencegah data leakage
    X_train, X_test, y_train, y_test = split_data(df, test_size=0.2, random_state=42)

    # 3. Fit preprocessor hanya pada X_train
    preprocessor = build_preprocessor()
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)
    feature_names = get_feature_names(preprocessor)

    # 4. Tangani ketidakseimbangan kelas dengan SMOTE HANYA pada data training
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train_proc, y_train)

    print("=== PROSES PELATIHAN MODEL ===")
    print(f"Data training sebelum SMOTE : {X_train_proc.shape[0]} baris "
          f"(Aman={(y_train == 0).sum()}, Berisiko={(y_train == 1).sum()})")
    print(f"Data training sesudah SMOTE : {X_train_res.shape[0]} baris "
          f"(Aman={(y_train_res == 0).sum()}, Berisiko={(y_train_res == 1).sum()})")

    # 5. Latih Logistic Regression
    print("\nMelatih Logistic Regression...")
    lr_model = LogisticRegression(max_iter=1000, random_state=42)
    lr_model.fit(X_train_res, y_train_res)

    # 6. Latih Random Forest
    print("Melatih Random Forest...")
    rf_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1,
    )
    rf_model.fit(X_train_res, y_train_res)

    # 7. Simpan model, preprocessor, dan data test untuk evaluasi
    joblib.dump(preprocessor, os.path.join(model_dir, "preprocessor.joblib"))
    joblib.dump(lr_model, os.path.join(model_dir, "logistic_regression.joblib"))
    joblib.dump(rf_model, os.path.join(model_dir, "random_forest.joblib"))
    joblib.dump(feature_names, os.path.join(model_dir, "feature_names.joblib"))
    joblib.dump(
        {"X_test_proc": X_test_proc, "y_test": y_test, "stats": stats},
        os.path.join(model_dir, "test_bundle.joblib"),
    )

    print(f"\nSemua model dan artefak berhasil disimpan di folder '{model_dir}/'.")


if __name__ == "__main__":
    train_and_save_models()