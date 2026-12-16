import streamlit as st
from utils import fmt, hero, jalankan_optimasi, kotak, latih_model_dasar

hero("Kesimpulan & Saran Pengembangan", "Ringkasan temuan utama dari eksperimen klasifikasi dataset UCI Heart Disease.")

_, df_metrik, _ = latih_model_dasar()
opt = jalankan_optimasi()
terbaik = df_metrik.sort_values("ROC-AUC", ascending=False).iloc[0]

kotak(
    f"<b>1. Performa Model Dasar:</b> Dari empat algoritma yang diuji, <b>{terbaik['Model']}</b> meraih skor ROC-AUC tertinggi sebesar <b>{fmt(terbaik['ROC-AUC'])}</b> dan Accuracy <b>{fmt(terbaik['Accuracy'])}</b> pada data uji.<br>"
    f"<b>2. Dampak Preprocessing & Optimasi:</b> Imputasi median menangani missing value pada atribut <code>ca</code> dan <code>thal</code> tanpa membuang sampel. Optimasi GridSearchCV pada SVC RBF memilih <b>{opt['params']['seleksi__k']} fitur terbaik</b> dengan akurasi validasi silang <b>{fmt(opt['cv_terbaik'])}</b>.<br>"
    f"<b>3. Fitur Klinis Paling Berpengaruh:</b> Atribut <code>cp</code> (tipe nyeri dada), <code>thalach</code> (detak jantung maksimal), <code>exang</code>, <code>oldpeak</code>, <code>ca</code>, dan <code>thal</code> menjadi indikator pembeda paling kuat.",
    "sesudah", "KESIMPULAN UTAMA"
)

kotak(
    "• Menggabungkan dataset Heart Disease dari lokasi UCI lainnya (Hungarian, Switzerland, VA Long Beach) untuk memperbesar ukuran sampel latih.<br>"
    "• Menambahkan teknik interpretabilitas model seperti <b>SHAP (SHapley Additive exPlanations)</b> untuk menjelaskan kontribusi tiap parameter medis pada prediksi individu.<br>"
    "• Aplikasi ini ditujukan sebagai alat bantu skrining awal dan edukasi akademik, bukan pengganti diagnosis medis dokter.",
    "info", "SARAN PENGEMBANGAN"
)