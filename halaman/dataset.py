import pandas as pd
import plotly.express as px
import streamlit as st
from utils import (DESKRIPSI_FITUR, WARNA_SAKIT, WARNA_SEHAT, fmt, kotak,
                   muat_data_mentah, ringkas_kualitas_data, tata_letak_plotly)

st.title("Tentang Dataset")
st.caption("Cleveland Heart Disease Dataset — UCI Machine Learning Repository")

df = muat_data_mentah()
q = ringkas_kualitas_data()

t1, t2, t3, t4 = st.tabs(["Latar belakang", "Struktur fitur", "Data mentah", "Distribusi diagnosis"])

with t1:
    c1, c2, c3 = st.columns(3)
    with c1:
        kotak(
            "Dataset berisi catatan pemeriksaan medis dan uji latih jantung pasien dari Cleveland Clinic Foundation. "
            "Parameter klinis seperti tekanan darah, kolesterol, tipe nyeri dada, dan hasil EKG membedakan pasien sehat dan terindikasi penyakit jantung.",
            "info", "LATAR BELAKANG"
        )
    with c2:
        kotak(
            "Menentukan apakah pasien sehat (0) atau terindikasi penyakit jantung (1) dari 13 atribut klinis. "
            "Kesalahan tidak setara: pasien penyakit jantung yang terprediksi sehat (false negative) jauh lebih berisiko daripada sebaliknya.",
            "info", "MASALAH"
        )
    with c3:
        kotak(
            "Membandingkan algoritma klasifikasi pada data yang sudah dibersihkan, lalu memilih yang terbaik dengan "
            "metrik yang sesuai: recall kelas penyakit jantung, F1-Score, dan ROC-AUC.",
            "info", "TUJUAN"
        )
    st.markdown("**Pertanyaan utama:** algoritma mana yang paling andal mendeteksi pasien dengan indikasi penyakit jantung pada data yang sudah dibersihkan?")

with t2:
    st.write(
        "Dataset terdiri dari **13 fitur klinis** (kombinasi atribut demografis, gejala nyeri dada, hasil lab darah, "
        "dan pengukuran elektrokardiogram/fluoroskopi) serta **1 variabel target** diagnosis."
    )
    tabel_fitur = pd.DataFrame([
        {
            "Kode Kolom": k,
            "Nama Parameter": v[0],
            "Keterangan & Skala": v[1],
            "Missing (?)": int(df[k].isna().sum()),
        }
        for k, v in DESKRIPSI_FITUR.items()
    ])
    st.dataframe(tabel_fitur, use_container_width=True, hide_index=True)
    st.caption("Kolom target asli `target`: 0 = Sehat (tidak ada penyempitan pembuluh darah), 1–4 = Terindikasi Penyakit Jantung (dikonversi menjadi kelas biner 1).")

with t3:
    a, b, c = st.columns(3)
    a.metric("Baris (sampel)", q["baris"])
    b.metric("Kolom", q["kolom"])
    c.metric("Sel nilai fitur", f"{q['baris'] * 13:,}".replace(",", "."))
    st.markdown("**Kolom:** 13 fitur klinis (`age` sampai `thal`) dan 1 kolom `target` (nilai asli 0–4).")

    pilih = st.radio("Tampilkan", ["Semua", "Sehat (0)", "Penyakit Jantung (1–4)"], horizontal=True)
    n = st.slider("Jumlah baris", 5, 50, 5)
    if pilih == "Semua":
        tampil = df
    elif "Sehat" in pilih:
        tampil = df[df["target"] == 0]
    else:
        tampil = df[df["target"] > 0]

    st.dataframe(tampil.head(n), use_container_width=True, hide_index=True)
    st.caption(f"Tipe data: 13 fitur numerik (setelah simbol '?' dikonversi menjadi NaN; total {q['missing']} sel kosong pada `ca` dan `thal`) serta 1 integer (`target`).")

    with st.expander("Tipe data tiap kolom"):
        st.dataframe(df.dtypes.astype(str).rename("Tipe").to_frame(), use_container_width=True)
    with st.expander("Statistik deskriptif"):
        st.dataframe(df.describe().T, use_container_width=True)

with t4:
    cA, cB = st.columns([1, 1])
    dist = pd.DataFrame({
        "Diagnosis": [f"Sehat (0): {q['sehat']}", f"Penyakit Jantung (1): {q['sakit']}"],
        "Jumlah": [q["sehat"], q["sakit"]],
    })
    fig = px.pie(
        dist, names="Diagnosis", values="Jumlah", hole=0.5,
        color="Diagnosis", color_discrete_sequence=[WARNA_SEHAT, WARNA_SAKIT]
    )
    cA.plotly_chart(tata_letak_plotly(fig, 340), use_container_width=True)

    with cB:
        st.metric("Sehat (0)", f"{q['sehat']} ({q['sehat'] / q['baris'] * 100:.1f}%)".replace(".", ","))
        st.metric("Penyakit Jantung (1)", f"{q['sakit']} ({q['sakit'] / q['baris'] * 100:.1f}%)".replace(".", ","))
        st.metric("Rasio sehat : sakit", f"{fmt(q['rasio'], 2)} : 1")
    st.caption("Distribusi kelas cukup seimbang (54,1% sehat vs 45,9% penyakit jantung) dan tetap dijaga proporsinya menggunakan stratified split 80:20.")