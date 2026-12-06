# Credit Risk Assessment App

Aplikasi evaluasi risiko kredit berbasis Machine Learning (**CatBoost Classifier**) dengan penjelasan prediksi per pemohon (**SHAP**), persistensi **SQLite**, dan 2 pilihan antarmuka:
- **Streamlit (`streamlit_app.py`)** — siap langsung dibuka sebagai web app di **Streamlit Community Cloud**.
- **Flask + HTML (`app.py` + `credit-risk-dashboard.html`)** — versi REST API + dashboard HTML.

## Fitur Utama
- **Prediksi Risiko Kredit**: Preprocessing otomatis (mapping `loan_grade`, `cb_person_default_on_file`, perhitungan `loan_percent_income`, dan one-hot encoding `person_home_ownership` & `loan_intent`) serta batas persetujuan probabilitas default `<= 25.0%`.
- **Explainable AI (SHAP & Feature Importance)**: Menampilkan driver SHAP per pemohon pada hasil evaluasi terbaru serta toggle **Global Model** vs **Applicant SHAP**.
- **4 Grafik Dinamis**: Default rate per grade, key risk factors, loan purpose mix, dan home ownership breakdown.
- **Riwayat Persisten SQLite (`credit_risk.db`)**: Menyimpan hasil evaluasi otomatis, mendukung pencarian, inspeksi ulang pemohon dari riwayat, penghapusan, dan **Export CSV**.

## Struktur Proyek
```text
credit-risk-app/
├── streamlit_app.py              # Aplikasi utama Streamlit (untuk Streamlit Cloud)
├── risk_engine.py                # Modul bersama: preprocessing, prediksi, SHAP, SQLite
├── app.py                        # Backend Flask REST API (opsional)
├── credit-risk-dashboard.html    # Frontend HTML untuk versi Flask (opsional)
├── credit_risk_model.pkl         # Model CatBoost & daftar feature_columns
├── .streamlit/config.toml        # Tema warna Streamlit
├── requirements.txt              # Dependensi runtime / Streamlit Cloud
├── requirements-dev.txt          # Dependensi testing (pytest)
├── Procfile                      # Entrypoint deployment Flask (gunicorn)
└── tests/
    └── test_app.py               # Automated tests
```

## Menjalankan Versi Streamlit Secara Lokal
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\streamlit.exe run streamlit_app.py
```

## Deploy ke Streamlit Community Cloud (Agar Bisa Dibuka Lewat Link)
1. Push folder proyek ini ke repository **GitHub** (file `.venv/` dan `credit_risk.db` otomatis diabaikan oleh `.gitignore`).
2. Buka https://share.streamlit.io/ dan login dengan akun GitHub.
3. Klik **New app** → pilih repository GitHub kamu.
4. Isi **Main file path** dengan: `streamlit_app.py`.
5. Klik **Deploy!** — setelah selesai, kamu akan mendapatkan link publik `https://<nama-app>.streamlit.app` yang langsung membuka aplikasi normal di browser siapa saja.

## Menjalankan Versi Flask & Pengujian
```powershell
# Menjalankan server Flask
.\.venv\Scripts\python.exe app.py

# Menjalankan automated tests
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -v
```
