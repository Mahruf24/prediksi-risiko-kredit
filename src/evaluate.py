import os
import json
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
)

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.preprocessing import load_and_clean_data


def evaluate_models(model_dir: str = "models", plot_dir: str = "models/plots"):
    os.makedirs(plot_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")

    lr_model = joblib.load(os.path.join(model_dir, "logistic_regression.joblib"))
    rf_model = joblib.load(os.path.join(model_dir, "random_forest.joblib"))
    feature_names = joblib.load(os.path.join(model_dir, "feature_names.joblib"))
    test_bundle = joblib.load(os.path.join(model_dir, "test_bundle.joblib"))

    X_test = test_bundle["X_test_proc"]
    y_test = test_bundle["y_test"]

    models = {
        "Logistic Regression": lr_model,
        "Random Forest": rf_model,
    }

    results = {}
    cms = {}
    roc_data = {}

    for name, model in models.items():
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()

        results[name] = {
            "Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "Precision": round(float(precision_score(y_test, y_pred)), 4),
            "Recall": round(float(recall_score(y_test, y_pred)), 4),
            "F1-Score": round(float(f1_score(y_test, y_pred)), 4),
            "ROC-AUC": round(float(roc_auc_score(y_test, y_prob)), 4),
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
        }
        cms[name] = cm
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_data[name] = (fpr, tpr, results[name]["ROC-AUC"])

    # Simpan hasil evaluasi ke JSON untuk Streamlit & laporan
    with open(os.path.join(model_dir, "evaluation_results.json"), "w") as f:
        json.dump(results, f, indent=4)

    # Cetak tabel perbandingan di terminal
    df_res = pd.DataFrame(results).T
    print("=== HASIL PENGUJIAN & EVALUASI MODEL (DATA TESTING: 6.482 BARIS) ===")
    print(df_res[["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]].to_string())
    print("\n=== DETAIL CONFUSION MATRIX (FOKUS ANALISIS FALSE NEGATIVE) ===")
    for name, r in results.items():
        print(
            f"{name:20s} | TN (Aman tepat)={r['TN']:4d} | FP (Salah tolak)={r['FP']:4d} "
            f"| FN (Berisiko lolos!)={r['FN']:4d} | TP (Berisiko tepat)={r['TP']:4d}"
        )

    # 1. Grafik Distribusi Risiko Kredit
    df_clean, _ = load_and_clean_data()
    plt.figure(figsize=(6, 4))
    ax = sns.countplot(x="loan_status", data=df_clean, palette=["#2ecc71", "#e74c3c"])
    ax.set_xticklabels(["Aman (0)", "Berisiko (1)"])
    plt.title("Distribusi Risiko Kredit Nasabah")
    plt.xlabel("Status Kredit")
    plt.ylabel("Jumlah Nasabah")
    for p in ax.patches:
        ax.annotate(f"{int(p.get_height()):,}", (p.get_x() + p.get_width() / 2.0, p.get_height()),
                    ha="center", va="bottom", fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "distribusi_risiko.png"), dpi=150)
    plt.close()

    # 2. Grafik Perbandingan Accuracy
    plt.figure(figsize=(6, 4))
    acc_df = pd.DataFrame({
        "Algoritma": list(results.keys()),
        "Accuracy": [results[m]["Accuracy"] * 100 for m in results],
    })
    ax = sns.barplot(x="Algoritma", y="Accuracy", data=acc_df, palette=["#3498db", "#9b59b6"])
    plt.ylim(0, 105)
    plt.title("Perbandingan Accuracy (%)")
    plt.ylabel("Accuracy (%)")
    for p in ax.patches:
        ax.annotate(f"{p.get_height():.2f}%", (p.get_x() + p.get_width() / 2.0, p.get_height()),
                    ha="center", va="bottom", fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "perbandingan_accuracy.png"), dpi=150)
    plt.close()

    # 3. Confusion Matrix Kedua Model
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for idx, (name, cm) in enumerate(cms.items()):
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", ax=axes[idx],
            xticklabels=["Pred: Aman (0)", "Pred: Berisiko (1)"],
            yticklabels=["Aktual: Aman (0)", "Aktual: Berisiko (1)"],
        )
        axes[idx].set_title(f"Confusion Matrix - {name}")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "confusion_matrix.png"), dpi=150)
    plt.close()

    # 4. Grafik Precision, Recall, F1-Score, ROC-AUC
    metrics_list = []
    for name, r in results.items():
        for m in ["Precision", "Recall", "F1-Score", "ROC-AUC"]:
            metrics_list.append({"Algoritma": name, "Metrik": m, "Skor": r[m] * 100})
    plt.figure(figsize=(8, 4.5))
    ax = sns.barplot(x="Metrik", y="Skor", hue="Algoritma", data=pd.DataFrame(metrics_list), palette=["#3498db", "#9b59b6"])
    plt.ylim(0, 108)
    plt.title("Perbandingan Precision, Recall, F1-Score, dan ROC-AUC (%)")
    plt.ylabel("Skor (%)")
    for p in ax.patches:
        if p.get_height() > 0:
            ax.annotate(f"{p.get_height():.1f}%", (p.get_x() + p.get_width() / 2.0, p.get_height()),
                        ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "perbandingan_metrik.png"), dpi=150)
    plt.close()

    # 5. Kurva ROC
    plt.figure(figsize=(6.5, 5))
    for name, (fpr, tpr, auc_val) in roc_data.items():
        plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc_val:.4f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate (Recall)")
    plt.title("Kurva ROC-AUC")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "roc_curve.png"), dpi=150)
    plt.close()

    # 6. Feature Importance (Random Forest & Logistic Regression)
    rf_imp = pd.DataFrame({
        "Fitur": feature_names,
        "Importance": rf_model.feature_importances_,
    }).sort_values("Importance", ascending=False).head(10)

    plt.figure(figsize=(8, 5))
    sns.barplot(x="Importance", y="Fitur", data=rf_imp, palette="viridis")
    plt.title("Top 10 Fitur Paling Berpengaruh (Random Forest)")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "feature_importance_rf.png"), dpi=150)
    plt.close()

    lr_imp = pd.DataFrame({
        "Fitur": feature_names,
        "Abs_Coef": np.abs(lr_model.coef_[0]),
        "Coef": lr_model.coef_[0],
    }).sort_values("Abs_Coef", ascending=False).head(10)
    lr_imp.to_csv(os.path.join(model_dir, "lr_feature_importance.csv"), index=False)
    rf_imp.to_csv(os.path.join(model_dir, "rf_feature_importance.csv"), index=False)

    print(f"\nSeluruh grafik evaluasi berhasil disimpan di '{plot_dir}/'.")


if __name__ == "__main__":
    evaluate_models()