import plotly.express as px
import streamlit as st
from utils import (WARNA_SAKIT, WARNA_SEHAT, hero, kotak, muat_data_mentah,
                   ringkas_kualitas_data, siapkan_xy, tata_letak_plotly)

hero("Exploratory Data Analysis (EDA)", "Audit kualitas data, distribusi kelas target, korelasi antar fitur, dan pola klinis.")

df = muat_data_mentah()
X, y = siapkan_xy()
q = ringkas_kualitas_data()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Missing Values (?)", f"{q['missing']} sel")
c2.metric("Data Duplikat", f"{q['duplikat']} baris")
c3.metric("Sel Outlier (IQR)", f"{q['outlier_sel']} sel")
c4.metric("Rasio Sehat : Sakit", f"{q['rasio']:.2f} : 1")

tab1, tab2, tab3 = st.tabs(["Distribusi Target & Fitur", "Korelasi Heatmap", "Statistik Deskriptif"])

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        df_target = y.map({0: "Sehat (0)", 1: "Penyakit Jantung (1)"}).value_counts().reset_index()
        df_target.columns = ["Status", "Jumlah"]
        fig = px.pie(df_target, names="Status", values="Jumlah", hole=0.45,
                     color="Status",
                     color_discrete_map={"Sehat (0)": WARNA_SEHAT, "Penyakit Jantung (1)": WARNA_SAKIT},
                     title="Proporsi Kelas Target")
        st.plotly_chart(tata_letak_plotly(fig, 360), use_container_width=True)

    with col2:
        fitur_pilih = st.selectbox("Pilih Fitur untuk Distribusi:", X.columns, index=0)
        df_plot = X.copy()
        df_plot["Diagnosis"] = y.map({0: "Sehat", 1: "Penyakit Jantung"})
        fig2 = px.histogram(df_plot, x=fitur_pilih, color="Diagnosis", barmode="overlay",
                            color_discrete_map={"Sehat": WARNA_SEHAT, "Penyakit Jantung": WARNA_SAKIT},
                            title=f"Distribusi {fitur_pilih} Berdasarkan Diagnosis")
        st.plotly_chart(tata_letak_plotly(fig2, 360), use_container_width=True)

with tab2:
    df_corr = X.copy()
    df_corr["target"] = y
    corr = df_corr.corr(numeric_only=True)
    fig_corr = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                         title="Matriks Korelasi Pearson Antar Atribut")
    st.plotly_chart(tata_letak_plotly(fig_corr, 560), use_container_width=True)
    kotak("Fitur <b>thalach</b> berkorelasi negatif cukup kuat dengan penyakit jantung (detak jantung maksimal lebih rendah pada pasien sakit), sedangkan <b>cp, exang, oldpeak, ca,</b> dan <b>thal</b> berkorelasi positif.", "info", "INSIGHT KORELASI")

with tab3:
    st.dataframe(df.describe().T.round(3), use_container_width=True)