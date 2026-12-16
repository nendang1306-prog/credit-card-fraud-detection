# Credit Card Fraud Detection – Streamlit

Aplikasi UAS untuk eksplorasi data dan deteksi transaksi kartu kredit mencurigakan menggunakan Random Forest.

## Isi project
- `app.py`: aplikasi Streamlit (Dashboard, EDA, evaluasi, prediksi)
- `creditcard.csv.zip`: dataset CSV terkompresi
- `requirements.txt`: pustaka Python

## Menjalankan di komputer
1. Install Python.
2. Buka terminal pada folder project.
3. Jalankan:
   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```

## Deployment
Upload seluruh isi folder ke repository GitHub, lalu pilih repository tersebut di Streamlit Community Cloud dan set Main file path ke `app.py`.

Dataset memiliki 284.807 transaksi dan target `Class` (0 = normal, 1 = fraud). Model memakai stratified train-test split dan `class_weight="balanced_subsample"` untuk menangani ketidakseimbangan kelas.

Catatan: hasil evaluasi merupakan hasil eksperimen pada dataset ini, bukan jaminan deteksi fraud untuk transaksi dunia nyata.
