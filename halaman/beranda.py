import streamlit as st
from utils import bagi_data, fmt, hero, jalankan_optimasi, kotak, ringkas_kualitas_data

hero(
    "Klasifikasi Penyakit Jantung (UCI Heart Disease)",
    "Optimasi, EDA, PCA, dan Modelling pada dataset Cleveland Heart Disease: Sehat (0) vs Penyakit Jantung (1)"
)

st.caption("Disusun oleh: **Widia Rohmah** (241011403039) dan **Elsa Junita Putri Yolanda Gulo** (241011402903)")

q = ringkas_kualitas_data()
_, Xte, _, _ = bagi_data()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Sampel pasien", q["baris"])
k2.metric("Fitur klinis", q["kolom"] - 1)
k3.metric("Missing value (?)", q["missing"])
k4.metric("Rasio sehat : sakit", f"{fmt(q['rasio'], 2)} : 1")

st.subheader("Tentang proyek")
st.write(
    "Website ini merangkum seluruh pengerjaan Machine Learning pada dataset UCI Cleveland Heart Disease: dari pengenalan data, "
    "pembersihan data (imputasi nilai hilang), eksplorasi data (EDA), reduksi dimensi dengan PCA, teknik optimasi (seleksi fitur dan "
    "Grid Search pada SVM), perbandingan empat algoritma (SVC RBF, Random Forest, K-NN, Decision Tree), hingga evaluasi dengan metrik yang sesuai. "
    "Semua angka pada halaman dihitung langsung dari dataset UCI Repository secara real-time, bukan sekadar disalin."
)
kotak(
    "Dalam skrining penyakit jantung, <b>pasien sakit yang terlewat terdeteksi (false negative)</b> jauh lebih berbahaya daripada "
    "pasien sehat yang terprediksi sakit. Karena itu <b>recall kelas penyakit jantung</b> menjadi metrik prioritas, "
    "bukan accuracy saja.",
    "info", "MASALAH UTAMA"
)

st.subheader("Alur website")
alur = [
    ("1. Dataset", "Profil data UCI Cleveland, struktur 13 fitur, dan data mentah"),
    ("2. EDA", "Kualitas data, distribusi kelas, korelasi, dan statistik"),
    ("3. Preprocessing", "Imputasi median, split 80/20 stratified, dan scaling"),
    ("4. PCA", "Reduksi 13 fitur menjadi komponen utama & scree plot"),
    ("5. Optimasi", "SelectKBest + Grid Search pada SVC (RBF)"),
    ("6. Modelling", "Empat algoritma, metrik, confusion matrix, dan kurva ROC"),
    ("7. Prediksi", "Coba model untuk satu pasien atau banyak pasien dari CSV"),
    ("8. Kesimpulan", "Temuan utama, keterbatasan, dan saran lanjutan"),
]
cols = st.columns(4)
for i, (j, d) in enumerate(alur):
    with cols[i % 4]:
        with st.container(border=True):
            st.markdown(f"**{j}**")
            st.caption(d)

st.subheader("Hasil utama")
o = jalankan_optimasi()
s, t = o["hasil"]["Sebelum"], o["hasil"]["Sesudah"]
a, b, c = st.columns(3)
a.metric("Accuracy SVC setelah optimasi", fmt(t["Accuracy"]), f"{(t['Accuracy']-s['Accuracy'])*100:+.2f} poin")
b.metric("Recall penyakit jantung", fmt(t["Recall"]), f"{(t['Recall']-s['Recall'])*100:+.2f} poin")
c.metric("False negative (data uji)", t["FN"], f"{t['FN']-s['FN']} kasus", delta_color="inverse")
st.caption(
    f"Pembanding: SVC dengan 13 fitur dan C=1 sebelum optimasi. Data uji berjumlah {len(Xte)} sampel, "
    "sehingga selisih ini setara beberapa prediksi saja."
)

st.warning("Proyek ini bersifat akademik dan bukan alat diagnosis klinis.", icon=":material/warning:")
