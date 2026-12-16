import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from utils import (WARNA_SAKIT, WARNA_SEHAT, fmt, hero, kotak,
                   model_prediksi, siapkan_xy, tata_letak_plotly)

hero(
    "Cek Risiko Penyakit Jantung",
    "Masukkan data kondisi kesehatan pasien di bawah ini untuk melihat perkiraan risiko penyakit jantung."
)

# Inisialisasi data contoh awal (Kondisi Sehat)
if "preset_pasien" not in st.session_state:
    st.session_state.preset_pasien = {
        "age": 41, "sex": 0, "cp": 2, "trestbps": 120, "chol": 204,
        "fbs": 0, "restecg": 0, "thalach": 172, "exang": 0,
        "oldpeak": 0.0, "slope": 1, "ca": 0, "thal": 3
    }

st.markdown("**Ingin langsung mencoba? Klik salah satu tombol contoh di bawah ini:**")
b1, b2, _ = st.columns([1.2, 1.2, 1.6])
if b1.button("🟢 Coba Data Pasien Sehat", use_container_width=True):
    st.session_state.preset_pasien = {
        "age": 41, "sex": 0, "cp": 2, "trestbps": 120, "chol": 204,
        "fbs": 0, "restecg": 0, "thalach": 172, "exang": 0,
        "oldpeak": 0.0, "slope": 1, "ca": 0, "thal": 3
    }
if b2.button("🔴 Coba Data Pasien Berisiko", use_container_width=True):
    st.session_state.preset_pasien = {
        "age": 62, "sex": 1, "cp": 4, "trestbps": 140, "chol": 268,
        "fbs": 0, "restecg": 2, "thalach": 120, "exang": 1,
        "oldpeak": 2.6, "slope": 3, "ca": 2, "thal": 7
    }

p = st.session_state.preset_pasien

daftar_model = model_prediksi()
nama_model = st.selectbox("Pilih Metode Hitung (Model AI):", list(daftar_model.keys()))
model = daftar_model[nama_model]

with st.form("form_pasien"):
    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.number_input("Usia (Tahun)", 20, 100, p["age"])
        sex = st.selectbox(
            "Jenis Kelamin", [1, 0], index=[1, 0].index(p["sex"]),
            format_func=lambda x: "Laki-laki" if x == 1 else "Perempuan"
        )
        cp = st.selectbox(
            "Keluhan Nyeri Dada", [1, 2, 3, 4], index=[1, 2, 3, 4].index(p["cp"]),
            format_func=lambda x: {
                1: "Nyeri dada khas sakit jantung",
                2: "Nyeri dada ringan / tidak khas",
                3: "Nyeri dada bukan karena jantung",
                4: "Tidak terasa nyeri dada (tanpa gejala)"
            }[x]
        )
        trestbps = st.number_input("Tekanan Darah Saat Istirahat (mmHg)", 80, 220, p["trestbps"], help="Normalnya sekitar 110 - 120 mmHg")
        chol = st.number_input("Kadar Kolesterol Total (mg/dL)", 100, 600, p["chol"], help="Batas normal di bawah 200 mg/dL")
    with c2:
        fbs = st.selectbox(
            "Gula Darah Puasa Tinggi (> 120 mg/dL)?", [0, 1], index=[0, 1].index(p["fbs"]),
            format_func=lambda x: "Ya, gula darah tinggi" if x == 1 else "Tidak, gula darah normal"
        )
        restecg = st.selectbox(
            "Hasil Rekam Jantung (EKG) Istirahat", [0, 1, 2], index=[0, 1, 2].index(p["restecg"]),
            format_func=lambda x: {
                0: "Normal",
                1: "Ada sedikit kelainan gelombang",
                2: "Penebalan otot bilik jantung"
            }[x]
        )
        thalach = st.number_input("Detak Jantung Tertinggi Saat Olahraga", 60, 220, p["thalach"], help="Detak jantung maksimal saat tes lari/sepeda")
        exang = st.selectbox(
            "Dada Terasa Nyeri Saat Olahraga?", [0, 1], index=[0, 1].index(p["exang"]),
            format_func=lambda x: "Ya, terasa nyeri" if x == 1 else "Tidak nyeri"
        )
    with c3:
        oldpeak = st.number_input(
            "Penurunan Grafik Jantung Saat Lelah (Oldpeak)", 0.0, 7.0, float(p["oldpeak"]), step=0.1,
            help="Angka 0 berarti normal; semakin tinggi angkanya menandakan jantung kelelahan"
        )
        slope = st.selectbox(
            "Arah Grafik Rekam Jantung Saat Puncak Lelah", [1, 2, 3], index=[1, 2, 3].index(p["slope"]),
            format_func=lambda x: {
                1: "Naik (Normal)",
                2: "Datar / Rata (Perlu waspada)",
                3: "Menurun (Tanda gangguan aliran darah)"
            }[x]
        )
        ca = st.selectbox(
            "Jumlah Pembuluh Darah Utama yang Tersumbat", [0, 1, 2, 3], index=[0, 1, 2, 3].index(p["ca"]),
            format_func=lambda x: f"{x} pembuluh darah" if x > 0 else "0 (Tidak ada penyumbatan)"
        )
        thal = st.selectbox(
            "Kondisi Aliran Darah (Tes Thalassemia)", [3, 6, 7], index=[3, 6, 7].index(p["thal"]),
            format_func=lambda x: {
                3: "Normal",
                6: "Aliran darah berkurang permanen",
                7: "Aliran darah terganggu saat beraktivitas"
            }[x]
        )

    submit = st.form_submit_button("Periksa Hasil Sekarang", type="primary", use_container_width=True)

if submit:
    data_input = pd.DataFrame([{
        "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
        "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
        "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal
    }])

    pred = model.predict(data_input)[0]
    prob = model.predict_proba(data_input)[0][1] if hasattr(model, "predict_proba") else None

    if pred == 1:
        teks_prob = f" dengan tingkat kemungkinan risiko sebesar <b>{fmt(prob * 100, 1)}%</b>" if prob is not None else ""
        kotak(
            f"<b>TERINDIKASI RISIKO PENYAKIT JANTUNG</b>{teks_prob}.<br>"
            "Saran: Sebaiknya segera berkonsultasi dengan dokter spesialis jantung untuk pemeriksaan medis lebih lanjut.",
            "sebelum", "HASIL PEMERIKSAAN"
        )
    else:
        teks_prob = f" (tingkat risiko hanya <b>{fmt(prob * 100, 1)}%</b>)" if prob is not None else ""
        kotak(
            f"<b>KONDISI JANTUNG DIPERKIRAKAN SEHAT</b>{teks_prob}.<br>"
            "Saran: Pertahankan pola makan sehat, rutin berolahraga, dan lakukan cek kesehatan berkala.",
            "sesudah", "HASIL PEMERIKSAAN"
        )

    col_kiri, col_kanan = st.columns([1, 1.2])

    with col_kiri:
        st.subheader("Perbandingan 5 Metode AI")
        baris_voting = []
        jumlah_sakit = 0
        for nm, mod in daftar_model.items():
            p_m = int(mod.predict(data_input)[0])
            pr_m = f"{fmt(mod.predict_proba(data_input)[0][1] * 100, 1)}%" if hasattr(mod, "predict_proba") else "-"
            if p_m == 1:
                jumlah_sakit += 1
            baris_voting.append({
                "Metode AI": nm,
                "Hasil": "🔴 Berisiko" if p_m == 1 else "🟢 Sehat",
                "Persentase Risiko": pr_m
            })
        st.dataframe(pd.DataFrame(baris_voting), use_container_width=True, hide_index=True)
        st.caption(f"Kesimpulan gabungan: **{jumlah_sakit} dari {len(daftar_model)} metode** menyatakan pasien ini berisiko.")

    with col_kanan:
        st.subheader("Perbandingan dengan Orang Sehat")
        X_all, y_all = siapkan_xy()
        rata_sehat = X_all[y_all == 0].mean()

        fitur_banding = ["age", "trestbps", "chol", "thalach"]
        label_banding = ["Usia (thn)", "Tekanan Darah", "Kolesterol", "Detak Jantung Maks"]
        nilai_pasien = [age, trestbps, chol, thalach]
        nilai_normal = [round(rata_sehat[f], 1) for f in fitur_banding]

        fig_banding = go.Figure()
        fig_banding.add_trace(go.Bar(
            name="Angka Pasien Ini", x=label_banding, y=nilai_pasien,
            marker_color=WARNA_SAKIT if pred == 1 else WARNA_SEHAT,
            text=nilai_pasien, textposition="auto"
        ))
        fig_banding.add_trace(go.Bar(
            name="Rata-rata Orang Sehat", x=label_banding, y=nilai_normal,
            marker_color="#6c757d",
            text=nilai_normal, textposition="auto"
        ))
        fig_banding.update_layout(barmode="group", yaxis_title="Nilai Pengukuran")
        st.plotly_chart(tata_letak_plotly(fig_banding, 330), use_container_width=True)