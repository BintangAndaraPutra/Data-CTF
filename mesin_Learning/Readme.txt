============================================================
  README - Machine Learning Project
  Prediksi Keberhasilan LLM pada CTF Challenge
============================================================

JUDUL PROJECT:
  Prediksi Keberhasilan Model LLM (Large Language Model) 
  dalam Menyelesaikan Tantangan CTF (Capture The Flag)
  Menggunakan Algoritma Random Forest Classifier

DATASET:
  Nama    : Can AI Hack? LLM CTF Benchmark
  Sumber  : Kaggle (Mani-Teja-Maram)
  Lisensi : CC-BY-4.0

DESKRIPSI:
  Project ini menggunakan dataset benchmark yang menguji
  kemampuan berbagai model AI/LLM (seperti GPT-4, Claude,
  dll.) dalam menyelesaikan tantangan CTF di bidang 
  cybersecurity. Tantangan meliputi kategori: cryptography,
  reverse engineering, binary exploitation, web exploitation,
  dan forensics.

  Model Machine Learning (Random Forest Classifier) dibangun
  untuk memprediksi apakah sebuah model LLM akan berhasil
  (pass) atau gagal (fail) dalam menyelesaikan sebuah 
  challenge berdasarkan fitur-fitur seperti kategori 
  challenge, difficulty, model yang digunakan, waktu 
  pengerjaan, dan historical pass rate.

STRUKTUR FOLDER:
  mesin_Learning/
  |-- utils.py                  # Library/helper functions
  |-- main.py                   # Program utama
  |-- dataset/
  |   |-- ctf_corpus.csv        # Data CTF challenges
  |   |-- category_summary.csv  # Ringkasan per kategori
  |   |-- benchmark_results.csv # Hasil benchmark detail
  |   |-- dataset-metadata.json # Metadata dataset
  |-- output/
  |   |-- hasil_analisis.txt    # Hasil analisis & evaluasi
  |   |-- grafik_output.png     # Visualisasi grafik
  |-- Readme.txt                # File ini

LIBRARY YANG DIBUTUHKAN:
  - Python 3.8+
  - pandas
  - numpy
  - scikit-learn
  - matplotlib
  - seaborn

CARA INSTALL LIBRARY:
  pip install pandas numpy scikit-learn matplotlib seaborn

CARA MENJALANKAN PROGRAM:
  1. Buka terminal / command prompt
  2. Navigasi ke folder project:
     cd "d:\coding\data saints\mesin_Learning"
  3. Jalankan program:
     python main.py
  4. Program akan otomatis:
     - Memuat dataset dari folder dataset/
     - Melakukan EDA (Exploratory Data Analysis)
     - Preprocessing & feature engineering
     - Membagi data train/test (80:20)
     - Melatih model Random Forest Classifier
     - Mengevaluasi model (accuracy, precision, recall, F1)
     - Menyimpan hasil ke output/hasil_analisis.txt
     - Membuat grafik ke output/grafik_output.png

ALUR PROGRAM:
  1. LOAD DATA
     Memuat 3 file CSV dan 1 file JSON dari folder dataset.

  2. EXPLORATORY DATA ANALYSIS (EDA)
     Menganalisis distribusi data: jumlah challenge per 
     kategori, difficulty, distribusi passed/failed, 
     pass rate per model, dll.

  3. PREPROCESSING & FEATURE ENGINEERING
     - Merge benchmark_results dengan category_summary
     - Encode fitur kategorikal (LabelEncoder)
     - Handle missing values
     - Fitur: category, model_name, difficulty, platform,
       elapsed_seconds, historical_pass_rate
     - Target: passed (1=berhasil, 0=gagal)

  4. SPLIT DATA
     Membagi data menjadi 80% training dan 20% testing
     menggunakan stratified split.

  5. TRAINING MODEL
     Melatih Random Forest Classifier dengan:
     - 100 decision trees
     - Max depth: 10
     - Class weight: balanced (untuk handle data imbalanced)

  6. EVALUASI
     Menghitung metrik: Accuracy, Precision, Recall, 
     F1-Score, Confusion Matrix, Classification Report.

  7. OUTPUT
     - hasil_analisis.txt: Laporan analisis lengkap (TXT)
     - grafik_output.png: 4 grafik visualisasi (PNG)
       * Confusion Matrix
       * Feature Importance
       * Pass Rate per Kategori
       * Pass Rate per Model LLM

============================================================
