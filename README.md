# ❤️ HeartCare ML

**Implementasi Machine Learning untuk Klasifikasi Penyakit Jantung Berbasis Web Menggunakan Streamlit**

Project UAS Machine Learning — dashboard edukasi berbasis UCI Cleveland Heart Disease.

| Nama | NIM |
|---|---|
| Aditya Darmawan | 241011400824 |
| Hadid Riansyah | 241011400908 |
| Imron Hafidz | 241011400814 |

> Untuk pembelajaran, bukan diagnosis atau alat keputusan klinis. Jangan masukkan data pasien sungguhan.

## Fitur aplikasi

1. Beranda: ringkasan dan tujuan project.
2. Dataset: preview, kamus atribut, tipe data, statistik deskriptif, unduh CSV.
3. EDA: distribusi kelas, histogram, boxplot, scatter plot, kategori, dan heatmap korelasi.
4. Preprocessing: missing value, duplikat, label biner, stratified train/test split dan pipeline.
5. Modeling & Evaluasi: SVM, Decision Tree (entropy), Random Forest, Gaussian Naïve Bayes; accuracy, precision, recall, F1-score, ROC-AUC, confusion matrix, ROC curve dan classification report. Unduh metrik dan model.
6. Prediksi: form 13 atribut dengan pilihan algoritma dan hasil simulasi.
7. Tentang: identitas kelompok, referensi dan batasan.

## Dataset dan metode

Dataset resmi: [processed.cleveland.data](https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data). 303 baris, 13 fitur dan target num (tanpa header). Nilai ? dibaca sebagai NaN. Target 0 = tidak ada penyakit, 1–4 = ada penyakit (diubah menjadi 1). Duplikat persis dihapus; nilai hilang diimputasi di dalam pipeline. Fitur numerik: median dan StandardScaler; kategorikal: modus dan OneHotEncoder. num tidak ikut dilatih.

Split 80/20 secara stratified dengan seed 42. Model dipilih berdasarkan rerata F1 pada 5-fold stratified cross-validation di training set. Semua metrik test dihitung pada 20% data yang tidak ikut training. Tidak ada tuning berdasarkan test set. Decision Tree memakai entropy, bukan implementasi C4.5 persis. GaussianNB menjadi baseline sesuai Bab 7; SVM, Decision Tree dan Random Forest menjadi pembanding sesuai Bab 3–5. K-Means (Bab 6) tidak dipakai karena bukan classifier. Model dapat disimpan melalui train.py atau tombol unduh di dashboard.

Data historis kecil dan bukan representasi semua populasi. Skor klasifikasi tidak dapat diartikan sebagai risiko klinis terkalibrasi.

## Menjalankan di komputer

Gunakan Python 3.11 atau 3.12.

~~~bash
python -m venv .venv
~~~

Aktifkan virtual environment: Windows .venv/Scripts/activate, macOS/Linux source .venv/bin/activate.

~~~bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
~~~

Aplikasi akan membuka http://localhost:8501.

Secara default app membaca file UCI secara online. Untuk lebih andal, simpan file asli ke data/processed.cleveland.data. Jika UCI gagal diakses, aplikasi menyediakan pengunggah dataset di sidebar.

Opsional, untuk melatih dan menyimpan model di folder artifacts/:

~~~bash
python train.py
~~~

## Hosting gratis di Streamlit Community Cloud

1. Buka [share.streamlit.io](https://share.streamlit.io/) dan masuk dengan akun GitHub Hadid321, lalu otorisasi akses repo.
2. Pilih **Create app** → deploy app dari GitHub. Repository: **Hadid321/UAS-MACHINE-LEARNING**; Branch: **main**; Main file path: **app.py**. Pilih Python 3.12 bila tersedia. URL subdomain bebas (misalnya heartcare-ml-hadid321, jika tersedia).
3. Klik **Deploy**, periksa logs, buka URL yang benar-benar diberikan Community Cloud, lalu uji semua halaman dan form prediksi.
4. Jika ingin aplikasi dapat diakses publik, atur sharing/visibility sesuai kebutuhan dan pastikan semua anggota menyetujui publikasi NIM terlebih dahulu. Repo saat ini private.

Panduan resmi: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy

## Struktur project

~~~text
app.py
ml.py
train.py
test_ml.py
requirements.txt
README.md
.gitignore
.streamlit/config.toml
data/README.md
~~~

## Pengujian

python test_ml.py menguji loader, preprocessing, training dan prediksi menggunakan fixture sintetis, bukan untuk menghitung skor dataset Cleveland. Untuk skor asli jalankan python train.py atau buka halaman Modeling & Evaluasi setelah dataset UCI tersedia. File dataset asli tidak disertakan karena tidak berhasil diunduh ke lingkungan pembuatan; tidak ada nilai metrik yang dibuat-buat. Tampilan Streamlit dan deployment cloud harus diperiksa setelah dependensi diinstal.

## Referensi

- Tholib, Abu. (2023). *Implementasi Algoritma Machine Learning Berbasis Web dengan Framework Streamlit*. Pustaka Nurja. ISBN 978-623-6757-74-1, Bab 3–7.
- Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). *Heart Disease* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X. Lisensi CC BY 4.0.
- https://wdbc-classification.streamlit.app/
- https://telco-churn-web.streamlit.app/
- https://docs.streamlit.io/
- https://scikit-learn.org/
