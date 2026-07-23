# ============================================================================
# main.py - Program Utama Machine Learning
# Project: Prediksi Keberhasilan LLM pada CTF Challenge
# Dataset: Can AI Hack? LLM CTF Benchmark
# ============================================================================
# Algoritma  : Random Forest Classifier
# Target     : Memprediksi apakah model LLM berhasil (pass) atau gagal (fail)
#              dalam menyelesaikan tantangan CTF cybersecurity
# ============================================================================

import os
import sys
import time

# Import semua fungsi dari utils.py
from utils import (
    load_datasets,
    exploratory_data_analysis,
    preprocess_data,
    split_data,
    train_model,
    evaluate_model,
    save_results,
    create_visualizations
)


def main():
    """
    Fungsi utama yang menjalankan seluruh pipeline Machine Learning.

    Alur Program:
    1. Load semua dataset
    2. Exploratory Data Analysis (EDA)
    3. Preprocessing & Feature Engineering
    4. Split data (Train/Test)
    5. Training model Random Forest
    6. Evaluasi model
    7. Simpan hasil analisis
    8. Buat visualisasi
    """

    start_time = time.time()

    print()
    print("*" * 60)
    print("*" + " " * 58 + "*")
    print("*   MACHINE LEARNING PROJECT                             *")
    print("*   Prediksi Keberhasilan LLM pada CTF Challenge          *")
    print("*   Dataset: Can AI Hack? LLM CTF Benchmark               *")
    print("*   Algoritma: Random Forest Classifier                    *")
    print("*" + " " * 58 + "*")
    print("*" * 60)
    print()

    # ================================================================
    # LANGKAH 1: Load Dataset
    # ================================================================
    print("[LANGKAH 1/8] Memuat dataset...")
    datasets = load_datasets(dataset_dir="dataset")

    # ================================================================
    # LANGKAH 2: Exploratory Data Analysis
    # ================================================================
    print("[LANGKAH 2/8] Melakukan Exploratory Data Analysis...")
    eda_text = exploratory_data_analysis(datasets)

    # ================================================================
    # LANGKAH 3: Preprocessing & Feature Engineering
    # ================================================================
    print("[LANGKAH 3/8] Preprocessing & Feature Engineering...")
    X, y, feature_names, label_encoders, df_processed = preprocess_data(datasets)

    # ================================================================
    # LANGKAH 4: Split Data (Train / Test)
    # ================================================================
    print("[LANGKAH 4/8] Membagi data train/test...")
    X_train, X_test, y_train, y_test = split_data(X, y)

    # ================================================================
    # LANGKAH 5: Training Model
    # ================================================================
    print("[LANGKAH 5/8] Training model Random Forest...")
    model = train_model(X_train, y_train)

    # ================================================================
    # LANGKAH 6: Evaluasi Model
    # ================================================================
    print("[LANGKAH 6/8] Mengevaluasi model...")
    eval_text = evaluate_model(model, X_test, y_test, feature_names)

    # ================================================================
    # LANGKAH 7: Simpan Hasil Analisis
    # ================================================================
    print("[LANGKAH 7/8] Menyimpan hasil analisis...")
    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)
    save_results(eda_text, eval_text, output_path=os.path.join(output_dir, "hasil_analisis.txt"))

    # ================================================================
    # LANGKAH 8: Buat Visualisasi
    # ================================================================
    print("[LANGKAH 8/8] Membuat visualisasi...")
    create_visualizations(
        model=model,
        X_test=X_test,
        y_test=y_test,
        feature_names=feature_names,
        df=df_processed,
        output_path=os.path.join(output_dir, "grafik_output.png")
    )

    # ================================================================
    # SUMMARY
    # ================================================================
    elapsed = time.time() - start_time

    print()
    print("*" * 60)
    print("*   PROGRAM SELESAI                                       *")
    print("*" * 60)
    print()
    print(f"  Waktu eksekusi    : {elapsed:.2f} detik")
    print(f"  Total data        : {len(y)} sampel")
    print(f"  Training data     : {len(y_train)} sampel")
    print(f"  Testing data      : {len(y_test)} sampel")
    print(f"  Jumlah fitur      : {len(feature_names)}")
    print(f"  Algoritma         : Random Forest Classifier")
    print()
    print(f"  File Output:")
    print(f"    - output/hasil_analisis.txt  (Hasil analisis lengkap)")
    print(f"    - output/grafik_output.png   (Visualisasi grafik)")
    print()
    print("*" * 60)


if __name__ == "__main__":
    main()
