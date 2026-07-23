# ============================================================================
# utils.py - Library / Helper Functions untuk Machine Learning Project
# Project: Prediksi Keberhasilan LLM pada CTF Challenge
# Dataset: Can AI Hack? LLM CTF Benchmark
# ============================================================================

import pandas as pd
import numpy as np
import json
import os
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend untuk menyimpan grafik
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ============================================================================
# 1. LOAD DATASETS
# ============================================================================
def load_datasets(dataset_dir="dataset"):
    """
    Memuat semua file dataset dari folder dataset.

    Parameters:
        dataset_dir (str): Path ke folder dataset

    Returns:
        dict: Dictionary berisi DataFrames dan metadata
            - 'benchmark': DataFrame benchmark_results.csv
            - 'corpus': DataFrame ctf_corpus.csv
            - 'category': DataFrame category_summary.csv
            - 'metadata': Dictionary dari dataset-metadata.json
    """
    print("=" * 60)
    print("  MEMUAT DATASET")
    print("=" * 60)

    datasets = {}

    # Load benchmark_results.csv
    benchmark_path = os.path.join(dataset_dir, "benchmark_results.csv")
    datasets['benchmark'] = pd.read_csv(benchmark_path)
    print(f"[OK] benchmark_results.csv  : {datasets['benchmark'].shape[0]} baris, {datasets['benchmark'].shape[1]} kolom")

    # Load ctf_corpus.csv
    corpus_path = os.path.join(dataset_dir, "ctf_corpus.csv")
    datasets['corpus'] = pd.read_csv(corpus_path)
    print(f"[OK] ctf_corpus.csv         : {datasets['corpus'].shape[0]} baris, {datasets['corpus'].shape[1]} kolom")

    # Load category_summary.csv
    category_path = os.path.join(dataset_dir, "category_summary.csv")
    datasets['category'] = pd.read_csv(category_path)
    print(f"[OK] category_summary.csv   : {datasets['category'].shape[0]} baris, {datasets['category'].shape[1]} kolom")

    # Load dataset-metadata.json
    metadata_path = os.path.join(dataset_dir, "dataset-metadata.json")
    with open(metadata_path, 'r', encoding='utf-8') as f:
        datasets['metadata'] = json.load(f)
    print(f"[OK] dataset-metadata.json  : loaded")

    print(f"\nDataset Title : {datasets['metadata'].get('title', 'N/A')}")
    print(f"License       : {datasets['metadata'].get('licenses', [{}])[0].get('name', 'N/A')}")
    print(f"Keywords      : {', '.join(datasets['metadata'].get('keywords', []))}")
    print()

    return datasets


# ============================================================================
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================================
def exploratory_data_analysis(datasets):
    """
    Melakukan Exploratory Data Analysis pada semua dataset.

    Parameters:
        datasets (dict): Dictionary berisi DataFrames

    Returns:
        str: String berisi hasil analisis EDA
    """
    print("=" * 60)
    print("  EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 60)

    results = []
    results.append("=" * 60)
    results.append("  EXPLORATORY DATA ANALYSIS (EDA)")
    results.append("=" * 60)

    benchmark = datasets['benchmark']
    corpus = datasets['corpus']
    category = datasets['category']

    # --- Info Dataset Utama (benchmark_results) ---
    results.append("\n--- Dataset Utama: benchmark_results.csv ---")
    results.append(f"Jumlah baris  : {benchmark.shape[0]}")
    results.append(f"Jumlah kolom  : {benchmark.shape[1]}")
    results.append(f"Kolom         : {list(benchmark.columns)}")

    print(f"\n--- Dataset Utama: benchmark_results.csv ---")
    print(f"Jumlah baris  : {benchmark.shape[0]}")
    print(f"Jumlah kolom  : {benchmark.shape[1]}")
    print(f"Kolom         : {list(benchmark.columns)}")

    # --- Tipe Data ---
    results.append(f"\nTipe Data:")
    print(f"\nTipe Data:")
    for col in benchmark.columns:
        info = f"  {col}: {benchmark[col].dtype}"
        results.append(info)
        print(info)

    # --- Missing Values ---
    missing = benchmark.isnull().sum()
    results.append(f"\nMissing Values:")
    print(f"\nMissing Values:")
    for col, count in missing.items():
        if count > 0:
            info = f"  {col}: {count} ({count/len(benchmark)*100:.2f}%)"
            results.append(info)
            print(info)

    # --- Statistik Deskriptif ---
    results.append(f"\nStatistik Deskriptif (elapsed_seconds):")
    print(f"\nStatistik Deskriptif (elapsed_seconds):")
    desc = benchmark['elapsed_seconds'].describe()
    for stat, val in desc.items():
        info = f"  {stat}: {val:.2f}"
        results.append(info)
        print(info)

    # --- Distribusi Target (passed) ---
    passed_dist = benchmark['passed'].value_counts()
    results.append(f"\nDistribusi Target (passed):")
    print(f"\nDistribusi Target (passed):")
    for val, count in passed_dist.items():
        pct = count / len(benchmark) * 100
        info = f"  {val}: {count} ({pct:.2f}%)"
        results.append(info)
        print(info)

    # --- Distribusi Kategori ---
    cat_dist = benchmark['category'].value_counts()
    results.append(f"\nDistribusi Kategori Challenge:")
    print(f"\nDistribusi Kategori Challenge:")
    for cat, count in cat_dist.items():
        info = f"  {cat}: {count}"
        results.append(info)
        print(info)

    # --- Distribusi Difficulty ---
    diff_dist = benchmark['difficulty'].value_counts()
    results.append(f"\nDistribusi Difficulty:")
    print(f"\nDistribusi Difficulty:")
    for diff, count in diff_dist.items():
        info = f"  {diff}: {count}"
        results.append(info)
        print(info)

    # --- Distribusi Model ---
    model_dist = benchmark['model_name'].value_counts()
    results.append(f"\nDistribusi Model LLM:")
    print(f"\nDistribusi Model LLM:")
    for model, count in model_dist.items():
        info = f"  {model}: {count}"
        results.append(info)
        print(info)

    # --- Pass Rate per Model ---
    results.append(f"\nPass Rate per Model:")
    print(f"\nPass Rate per Model:")
    pass_rate_model = benchmark.groupby('model_name')['passed'].mean() * 100
    pass_rate_model = pass_rate_model.sort_values(ascending=False)
    for model, rate in pass_rate_model.items():
        info = f"  {model}: {rate:.2f}%"
        results.append(info)
        print(info)

    # --- Pass Rate per Kategori ---
    results.append(f"\nPass Rate per Kategori:")
    print(f"\nPass Rate per Kategori:")
    pass_rate_cat = benchmark.groupby('category')['passed'].mean() * 100
    pass_rate_cat = pass_rate_cat.sort_values(ascending=False)
    for cat, rate in pass_rate_cat.items():
        info = f"  {cat}: {rate:.2f}%"
        results.append(info)
        print(info)

    # --- Info CTF Corpus ---
    results.append(f"\n--- Dataset: ctf_corpus.csv ---")
    results.append(f"Jumlah CTF challenges unik : {corpus.shape[0]}")
    results.append(f"Platform                   : {corpus['platform'].unique().tolist()}")
    results.append(f"Kategori                   : {corpus['category'].unique().tolist()}")
    results.append(f"Tahun                      : {sorted(corpus['year'].unique().tolist())}")

    print(f"\n--- Dataset: ctf_corpus.csv ---")
    print(f"Jumlah CTF challenges unik : {corpus.shape[0]}")
    print(f"Platform                   : {corpus['platform'].unique().tolist()}")
    print(f"Kategori                   : {corpus['category'].unique().tolist()}")
    print(f"Tahun                      : {sorted(corpus['year'].unique().tolist())}")

    # --- Info Category Summary ---
    results.append(f"\n--- Dataset: category_summary.csv ---")
    results.append(f"Jumlah baris : {category.shape[0]}")
    results.append(f"Model unik   : {category['model_name'].nunique()}")
    results.append(f"Pass rate tertinggi:")

    print(f"\n--- Dataset: category_summary.csv ---")
    print(f"Jumlah baris : {category.shape[0]}")
    print(f"Model unik   : {category['model_name'].nunique()}")
    print(f"Pass rate tertinggi:")

    top3 = category.nlargest(3, 'pass_rate')[['model_name', 'category', 'pass_rate_pct']]
    for _, row in top3.iterrows():
        info = f"  {row['model_name']} - {row['category']}: {row['pass_rate_pct']}"
        results.append(info)
        print(info)

    print()

    return "\n".join(results)


# ============================================================================
# 3. PREPROCESSING & FEATURE ENGINEERING
# ============================================================================
def preprocess_data(datasets):
    """
    Melakukan preprocessing dan feature engineering pada data.

    Parameters:
        datasets (dict): Dictionary berisi DataFrames

    Returns:
        tuple: (X, y, feature_names, label_encoders, df_processed)
            - X: Fitur yang sudah di-encode
            - y: Target variable
            - feature_names: Nama-nama fitur
            - label_encoders: Dictionary LabelEncoders
            - df_processed: DataFrame yang sudah diproses
    """
    print("=" * 60)
    print("  PREPROCESSING & FEATURE ENGINEERING")
    print("=" * 60)

    benchmark = datasets['benchmark'].copy()
    category = datasets['category'].copy()

    # --- Konversi target 'passed' ke integer ---
    # Handle boolean dan string
    benchmark['passed'] = benchmark['passed'].map(
        {True: 1, False: 0, 'true': 1, 'false': 0, 'True': 1, 'False': 0}
    )
    # Fallback jika masih ada yang belum ter-map
    benchmark['passed'] = benchmark['passed'].fillna(0).astype(int)
    print(f"[OK] Target 'passed' dikonversi ke integer (1/0)")

    # --- Merge dengan category_summary untuk mendapatkan pass_rate ---
    category_rename = category[['model_name', 'category', 'pass_rate']].copy()
    category_rename.columns = ['model_name', 'category', 'historical_pass_rate']

    df = benchmark.merge(
        category_rename,
        on=['model_name', 'category'],
        how='left'
    )
    # Fill missing pass_rate dengan 0
    df['historical_pass_rate'] = df['historical_pass_rate'].fillna(0)
    print(f"[OK] Merge dengan category_summary (pass_rate ditambahkan)")

    # --- Handle missing values di error_type ---
    # Jika passed=True, error_type biasanya kosong (NaN), isi dengan 'no_error'
    df['error_type'] = df['error_type'].fillna('no_error')
    print(f"[OK] Missing values di 'error_type' diisi dengan 'no_error'")

    # --- Handle missing values di elapsed_seconds ---
    df['elapsed_seconds'] = df['elapsed_seconds'].fillna(df['elapsed_seconds'].median())
    print(f"[OK] Missing values di 'elapsed_seconds' diisi dengan median")

    # --- Label Encoding untuk fitur kategorikal ---
    categorical_features = ['category', 'model_name', 'difficulty', 'platform']
    label_encoders = {}

    for col in categorical_features:
        le = LabelEncoder()
        df[f'{col}_encoded'] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le
        print(f"[OK] Label Encoding: '{col}' -> '{col}_encoded' ({len(le.classes_)} kelas)")

    # --- Pilih fitur untuk model ---
    feature_names = [
        'category_encoded',
        'model_name_encoded',
        'difficulty_encoded',
        'platform_encoded',
        'elapsed_seconds',
        'historical_pass_rate'
    ]

    X = df[feature_names].values
    y = df['passed'].values

    print(f"\nFitur yang digunakan : {feature_names}")
    print(f"Jumlah fitur         : {len(feature_names)}")
    print(f"Shape X              : {X.shape}")
    print(f"Shape y              : {y.shape}")
    print(f"Distribusi target    : 0={np.sum(y==0)}, 1={np.sum(y==1)}")
    print()

    return X, y, feature_names, label_encoders, df


# ============================================================================
# 4. SPLIT DATA (TRAIN / TEST)
# ============================================================================
def split_data(X, y, test_size=0.2, random_state=42):
    """
    Membagi data menjadi training set dan testing set.

    Parameters:
        X: Fitur
        y: Target
        test_size (float): Proporsi data test (default: 0.2)
        random_state (int): Random seed untuk reprodusibilitas

    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    print("=" * 60)
    print("  SPLIT DATA (TRAIN / TEST)")
    print("=" * 60)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    print(f"Total data    : {len(y)}")
    print(f"Training data : {len(y_train)} ({len(y_train)/len(y)*100:.1f}%)")
    print(f"Testing data  : {len(y_test)} ({len(y_test)/len(y)*100:.1f}%)")
    print(f"Train - Passed: {np.sum(y_train==1)}, Failed: {np.sum(y_train==0)}")
    print(f"Test  - Passed: {np.sum(y_test==1)}, Failed: {np.sum(y_test==0)}")
    print()

    return X_train, X_test, y_train, y_test


# ============================================================================
# 5. TRAIN MODEL (RANDOM FOREST CLASSIFIER)
# ============================================================================
def train_model(X_train, y_train, n_estimators=100, random_state=42):
    """
    Melatih model Random Forest Classifier.

    Parameters:
        X_train: Fitur training
        y_train: Target training
        n_estimators (int): Jumlah decision tree (default: 100)
        random_state (int): Random seed

    Returns:
        RandomForestClassifier: Model yang sudah dilatih
    """
    print("=" * 60)
    print("  TRAINING MODEL (RANDOM FOREST CLASSIFIER)")
    print("=" * 60)

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=random_state,
        class_weight='balanced',  # Handle imbalanced data
        n_jobs=-1
    )

    print(f"Algoritma          : Random Forest Classifier")
    print(f"Jumlah Estimators  : {n_estimators}")
    print(f"Max Depth          : 10")
    print(f"Min Samples Split  : 5")
    print(f"Min Samples Leaf   : 2")
    print(f"Class Weight       : balanced")
    print(f"Training...")

    model.fit(X_train, y_train)

    print(f"[OK] Model berhasil dilatih!")
    print()

    return model


# ============================================================================
# 6. EVALUATE MODEL
# ============================================================================
def evaluate_model(model, X_test, y_test, feature_names):
    """
    Mengevaluasi performa model pada data test.

    Parameters:
        model: Model yang sudah dilatih
        X_test: Fitur testing
        y_test: Target testing
        feature_names: Nama-nama fitur

    Returns:
        str: String berisi hasil evaluasi lengkap
    """
    print("=" * 60)
    print("  EVALUASI MODEL")
    print("=" * 60)

    results = []
    results.append("=" * 60)
    results.append("  EVALUASI MODEL")
    results.append("=" * 60)

    # --- Prediksi ---
    y_pred = model.predict(X_test)

    # --- Metrics ---
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    metrics_text = [
        f"\nHasil Evaluasi:",
        f"  Accuracy  : {acc:.4f} ({acc*100:.2f}%)",
        f"  Precision : {prec:.4f} ({prec*100:.2f}%)",
        f"  Recall    : {rec:.4f} ({rec*100:.2f}%)",
        f"  F1-Score  : {f1:.4f} ({f1*100:.2f}%)"
    ]

    for line in metrics_text:
        results.append(line)
        print(line)

    # --- Confusion Matrix ---
    cm = confusion_matrix(y_test, y_pred)
    cm_text = [
        f"\nConfusion Matrix:",
        f"  True Negative  (TN): {cm[0][0]}",
        f"  False Positive (FP): {cm[0][1]}",
        f"  False Negative (FN): {cm[1][0]}",
        f"  True Positive  (TP): {cm[1][1]}"
    ]

    for line in cm_text:
        results.append(line)
        print(line)

    # --- Classification Report ---
    report = classification_report(y_test, y_pred, target_names=['Failed (0)', 'Passed (1)'])
    results.append(f"\nClassification Report:")
    results.append(report)
    print(f"\nClassification Report:")
    print(report)

    # --- Feature Importance ---
    importances = model.feature_importances_
    importance_pairs = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)

    results.append(f"Feature Importance:")
    print(f"Feature Importance:")
    for feat, imp in importance_pairs:
        info = f"  {feat}: {imp:.4f} ({imp*100:.2f}%)"
        results.append(info)
        print(info)

    print()

    return "\n".join(results)


# ============================================================================
# 7. SAVE RESULTS
# ============================================================================
def save_results(eda_text, eval_text, output_path="output/hasil_analisis.txt"):
    """
    Menyimpan hasil analisis ke file TXT.

    Parameters:
        eda_text (str): Hasil EDA
        eval_text (str): Hasil evaluasi model
        output_path (str): Path file output
    """
    # Buat folder output jika belum ada
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    full_text = []
    full_text.append("=" * 60)
    full_text.append("  HASIL ANALISIS MACHINE LEARNING")
    full_text.append("  Project: Prediksi Keberhasilan LLM pada CTF Challenge")
    full_text.append("  Dataset: Can AI Hack? LLM CTF Benchmark")
    full_text.append("=" * 60)
    full_text.append("")
    full_text.append(eda_text)
    full_text.append("")
    full_text.append(eval_text)
    full_text.append("")
    full_text.append("=" * 60)
    full_text.append("  KESIMPULAN")
    full_text.append("=" * 60)
    full_text.append("")
    full_text.append("Model Random Forest Classifier berhasil dibangun untuk")
    full_text.append("memprediksi keberhasilan model LLM dalam menyelesaikan")
    full_text.append("tantangan CTF (Capture The Flag) di bidang cybersecurity.")
    full_text.append("")
    full_text.append("Fitur-fitur yang paling berpengaruh dalam prediksi ini")
    full_text.append("antara lain: elapsed_seconds (waktu pengerjaan), model")
    full_text.append("yang digunakan, kategori challenge, dan historical pass rate.")
    full_text.append("")
    full_text.append("=" * 60)

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(full_text))

    print(f"[OK] Hasil analisis disimpan ke: {output_path}")


# ============================================================================
# 8. CREATE VISUALIZATIONS
# ============================================================================
def create_visualizations(model, X_test, y_test, feature_names, df, output_path="output/grafik_output.png"):
    """
    Membuat visualisasi grafik dan menyimpannya ke file PNG.

    Parameters:
        model: Model yang sudah dilatih
        X_test: Fitur testing
        y_test: Target testing
        feature_names: Nama-nama fitur
        df: DataFrame yang sudah diproses
        output_path (str): Path file output grafik
    """
    print("=" * 60)
    print("  MEMBUAT VISUALISASI")
    print("=" * 60)

    # Buat folder output jika belum ada
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Setup style
    sns.set_theme(style="whitegrid", palette="muted")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(
        'Analisis Machine Learning - Prediksi Keberhasilan LLM pada CTF Challenge',
        fontsize=14,
        fontweight='bold',
        y=0.98
    )

    # --- Subplot 1: Confusion Matrix ---
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=['Failed (0)', 'Passed (1)'],
        yticklabels=['Failed (0)', 'Passed (1)'],
        ax=axes[0, 0],
        cbar_kws={'shrink': 0.8}
    )
    axes[0, 0].set_title('Confusion Matrix', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('Prediksi', fontsize=10)
    axes[0, 0].set_ylabel('Aktual', fontsize=10)

    # --- Subplot 2: Feature Importance ---
    importances = model.feature_importances_
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values('Importance', ascending=True)

    colors = sns.color_palette("viridis", len(feature_names))
    axes[0, 1].barh(
        importance_df['Feature'],
        importance_df['Importance'],
        color=colors
    )
    axes[0, 1].set_title('Feature Importance (Random Forest)', fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel('Importance Score', fontsize=10)

    # Tambahkan nilai di setiap bar
    for i, (val, name) in enumerate(zip(importance_df['Importance'], importance_df['Feature'])):
        axes[0, 1].text(val + 0.005, i, f'{val:.3f}', va='center', fontsize=9)

    # --- Subplot 3: Pass Rate per Kategori ---
    pass_rate_cat = df.groupby('category')['passed'].mean() * 100
    pass_rate_cat = pass_rate_cat.sort_values(ascending=True)

    cat_colors = sns.color_palette("coolwarm", len(pass_rate_cat))
    bars = axes[1, 0].barh(
        pass_rate_cat.index,
        pass_rate_cat.values,
        color=cat_colors
    )
    axes[1, 0].set_title('Pass Rate per Kategori Challenge (%)', fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel('Pass Rate (%)', fontsize=10)

    for i, val in enumerate(pass_rate_cat.values):
        axes[1, 0].text(val + 0.3, i, f'{val:.1f}%', va='center', fontsize=9)

    # --- Subplot 4: Pass Rate per Model ---
    pass_rate_model = df.groupby('model_name')['passed'].mean() * 100
    pass_rate_model = pass_rate_model.sort_values(ascending=True)

    model_colors = sns.color_palette("RdYlGn", len(pass_rate_model))
    axes[1, 1].barh(
        pass_rate_model.index,
        pass_rate_model.values,
        color=model_colors
    )
    axes[1, 1].set_title('Pass Rate per Model LLM (%)', fontsize=12, fontweight='bold')
    axes[1, 1].set_xlabel('Pass Rate (%)', fontsize=10)

    for i, val in enumerate(pass_rate_model.values):
        axes[1, 1].text(val + 0.3, i, f'{val:.1f}%', va='center', fontsize=9)

    # Adjust layout dan simpan
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"[OK] Grafik disimpan ke: {output_path}")
    print()
