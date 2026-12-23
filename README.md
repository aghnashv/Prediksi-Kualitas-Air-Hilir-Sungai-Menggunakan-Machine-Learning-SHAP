# Pemodelan Prediktif Kualitas Air Hilir Sungai Berdasarkan Stasiun Pemantauan Hulu Menggunakan Machine Learning dan Explainable AI (SHAP)

Repositori ini berisi kode pemrosesan data, eksperimen pemodelan *Machine Learning* (*Random Forest* & *XGBoost*), analisis *Explainable AI* berbasis **TreeSHAP**, serta **Dashboard Web Interaktif** untuk memprediksi konsentrasi **BOD (*Biochemical Oxygen Demand*) hilir sungai** berdasarkan parameter fisikokimia stasiun pemantauan hulu dan hilir.

---

## Ringkasan Penelitian

Kualitas air di bagian hilir sungai sangat dipengaruhi oleh dinamika pencemaran dari bagian hulu. Penelitian ini menguji apakah integrasi parameter kualitas air stasiun **hulu (*Upstream*, U/S)** dapat meningkatkan akurasi prediksi **BOD stasiun hilir (*Downstream*, D/S)** dibandingkan hanya menggunakan parameter fisikokimia lokal di hilir.

### Alur Metodologi
1. **Sanitasi Data**: Standarisasi nama kolom, konversi numerik, dan filter validitas fisik perairan alami (`0 ≤ pH ≤ 14`, `0 ≤ DO ≤ 25 mg/L`, `0 ≤ BOD ≤ 500 mg/L`).
2. **Paired Station Filtering**: Identifikasi tipe stasiun (`U/S` vs `D/S`) menggunakan pencocokan pola teks lokasi, ekstraksi nama sungai (`River_Key`), dan penggabungan (*inner merge*) pasangan hulu–hilir pada sungai dan tahun yang sama.
3. **Skenario Eksperimen (Bebas *Target Leakage*)**:
   - **Skenario A (Hilir Saja — 5 fitur)**: `DO_ds`, `pH_ds`, `Conductivity_ds`, `Nitrate_ds`, `Temp_ds` (`BOD_ds` dikeluarkan sebagai target `y`).
   - **Skenario B (Integrasi Hulu — 11 fitur)**: 5 fitur hilir Skenario A + 6 parameter hulu lengkap (`DO_us`, `pH_us`, `Conductivity_us`, `BOD_us`, `Nitrate_us`, `Temp_us`).
   - **Skenario Tambahan (Hulu Murni — 6 fitur)**: Hanya 6 parameter hulu tanpa data hilir.
4. **Blocked Temporal Split**:
   - **Data Latih (2003–2011)**: 99 sampel (62,3%)
   - **Data Uji (2012–2014)**: 60 sampel (37,7%)
5. **Pemodelan & Validasi**:
   - Pipeline: `KNNImputer(k=5)` → `StandardScaler` → `Regressor` (di-*fit* hanya pada data latih).
   - Penyetelan hiperparameter menggunakan `GridSearchCV` dengan `TimeSeriesSplit(n_splits=5)`.
   - Evaluasi stabilitas stokastik pada **5 random seed** (`42–46`) untuk **Dummy Regressor**, **Random Forest**, dan **XGBoost**.
6. **Explainable AI (TreeSHAP)**: Analisis kontribusi fitur secara global (*Summary Plot*), efek non-linear fitur hulu (*Dependence Plot*), dan dekomposisi prediksi lokal (*Waterfall Plot*).

---

## Ringkasan Hasil Eksperimen (Data Uji 2012–2014, N = 60)

| Model & Skenario | R² | RMSE (mg/L) | MAE (mg/L) | ΔRMSE (%) | sMAPE (%) | Akurasi 100−sMAPE (%) | Akurasi Kelas BOD (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline Naif (Dummy Regressor) | -0.007 ± 0.000 | 10.481 ± 0.000 | 9.995 ± 0.000 | N/A | 101.53% | 0.00% | 8.33% |
| Random Forest (Skenario A – Hilir Saja) | 0.766 ± 0.005 | 5.052 ± 0.052 | 3.183 ± 0.067 | Ref. (RF) | 41.68% | 58.32% | 76.67% |
| **Random Forest (Skenario B – Integrasi Hulu)** | **0.797 ± 0.006** | **4.705 ± 0.073** | **3.051 ± 0.059** | **+6.88%** | 40.16% | 59.84% | **83.33%** |
| XGBoost (Skenario A – Hilir Saja) | 0.658 ± 0.000 | 6.107 ± 0.000 | 4.162 ± 0.000 | Ref. (XGB) | 45.34% | 54.66% | 78.33% |
| XGBoost (Skenario B – Integrasi Hulu) | 0.755 ± 0.000 | 5.172 ± 0.000 | 3.180 ± 0.000 | **+15.31%** | **39.30%** | **60.70%** | **83.33%** |
| Random Forest (Hulu Murni – 6 Fitur) | 0.607 ± 0.008 | 6.549 ± 0.070 | 4.088 ± 0.032 | — | 50.18% | 49.82% | 66.67% |

### Temuan Utama
- **Integrasi stasiun hulu menurunkan galat prediksi** pada kedua algoritma: RMSE turun **+6,88%** pada Random Forest dan **+15,31%** pada XGBoost (signifikan secara statistik pada uji Diebold-Mariano *one-sided* `p = 0.0215`, 95% *Block Bootstrap CI* `[+0.66%, +38.64%]`).
- **Akurasi Kategori BOD** (*Rendah* `< 5`, *Sedang* `5–15`, *Tinggi* `> 15 mg/L`) meningkat hingga **83,33%** pada Skenario B untuk Random Forest maupun XGBoost.
- **Interpretasi TreeSHAP** menunjukkan `Nitrate_ds` dan `DO_ds` sebagai prediktor hilir paling dominan, sedangkan **`Conductivity_us`** (peringkat 3 global) dan **`BOD_us`** menjadi sinyal pencemaran stasiun hulu yang paling berpengaruh terhadap BOD hilir.

---

## Struktur Repositori

```text
.
├── pemrosesan_data.ipynb   # Notebook utama: sanitasi, pairing, EDA, ML, uji signifikansi, akurasi & TreeSHAP
├── water_dataX.csv         # Dataset kualitas air sungai CPCB India (1.991 baris mentah)
├── dummy_data_cpcb.csv     # Contoh dataset format mentah CPCB untuk uji coba dashboard
├── dummy_data_paired.csv   # Contoh dataset format berpasangan (paired) untuk uji coba dashboard
├── index.html              # Halaman utama Dashboard Web Interaktif
├── assets/
│   ├── app.js              # Logika parsing CSV, EDA, engine ML & SHAP client-side, dan Chart.js
│   ├── style.css           # Styling tampilan dashboard & modal unggah CSV
│   ├── data.js             # Salinan data CPCB untuk tombol unduh contoh CSV
│   └── cell*.png           # Visualisasi output notebook (SHAP Summary, Dependence, Waterfall, Residual)
└── README.md               # Dokumentasi repositori
```

---

## Fitur Dashboard Interaktif (`index.html`)

Dashboard dibangun menggunakan HTML, CSS, JavaScript, dan **Chart.js** tanpa memerlukan backend server:
- **Kondisi Awal Kosong & Unggah CSV**: Klik **+ Tambah Data** untuk mengunggah file `.csv` (mendukung format mentah CPCB seperti `water_dataX.csv` maupun format berpasangan seperti `dummy_data_paired.csv`).
- **6 Halaman Analisis Lengkap**:
  1. **Ringkasan**: KPI utama (R², Akurasi Kelas BOD, RMSE, MAE, ΔRMSE), alur penelitian, perbandingan RMSE, dan temuan utama.
  2. **Data & Pemasangan Stasiun**: Klasifikasi U/S–D/S, distribusi per tahun & sungai, kelengkapan data, perbandingan hulu vs hilir, serta tabel interaktif `paired_df`.
  3. **Eksplorasi Data (EDA)**: Histogram distribusi BOD hilir, *scatter plot* interaktif per fitur, dan matriks korelasi Spearman.
  4. **Metodologi & Skenario**: Rincian fitur Skenario A & B, *blocked temporal split*, ruang hiperparameter, dan definisi metrik evaluasi.
  5. **Kinerja Model**: Tabel rekapitulasi lengkap (R², RMSE, MAE, ΔRMSE, sMAPE, Akurasi), grafik perbandingan akurasi, **Confusion Matrix** 3 kategori BOD, serta plot Aktual vs Prediksi & Residual.
  6. **Explainable AI (SHAP)**: *SHAP Summary Plot*, peringkat kepentingan fitur, *SHAP Dependence Plot*, dan *SHAP Waterfall Plot* interaktif.

---

## Cara Menjalankan

### 1. Menjalankan Dashboard Web
1. Unduh atau *clone* repositori ini.
2. Buka file `index.html` langsung di browser (Chrome / Edge / Firefox).
3. Klik **+ Tambah Data**, lalu unggah `water_dataX.csv` (atau `dummy_data_cpcb.csv` / `dummy_data_paired.csv`) dan klik **Muat CSV**.

### 2. Menjalankan Notebook Penelitian (`pemrosesan_data.ipynb`)
Pastikan Python 3.9+ dan pustaka berikut telah terpasang:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost shap scipy jupyter
```

Kemudian jalankan Jupyter Notebook / JupyterLab:

```bash
jupyter notebook pemrosesan_data.ipynb
```

---

## Sumber Data
Dataset kualitas air sungai berasal dari **Central Pollution Control Board (CPCB), India** (`water_dataX.csv`) yang mencakup parameter fisikokimia (`Temp`, `DO`, `pH`, `Conductivity`, `BOD`, `Nitrate`, `Fecal Coliform`, `Total Coliform`) pada rentang tahun 2003–2014.
