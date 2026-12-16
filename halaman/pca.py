import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from utils import (WARNA_AKSEN, WARNA_SAKIT, WARNA_SEHAT, fmt, hero, kotak,
                   pca_pipeline, siapkan_xy, tata_letak_plotly)

hero(
    "Reduksi Dimensi (PCA)",
    "Analisis komponen utama (Principal Component Analysis) untuk merangkum varians 13 fitur klinis."
)

X, y = siapkan_xy()

# Hitung PCA penuh (13 komponen) untuk melihat scree plot & varians kumulatif
pca_full = pca_pipeline(X.shape[1])
komponen_full = pca_full.fit_transform(X)
var_ratio = pca_full.named_steps["pca"].explained_variance_ratio_
var_kumulatif = np.cumsum(var_ratio)

n_80 = int(np.argmax(var_kumulatif >= 0.80) + 1)
n_90 = int(np.argmax(var_kumulatif >= 0.90) + 1)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Varians PC1", f"{fmt(var_ratio[0] * 100, 2)}%")
c2.metric("Varians PC1 + PC2", f"{fmt(var_kumulatif[1] * 100, 2)}%")
c3.metric("Komponen >= 80% Varians", f"{n_80} komponen")
c4.metric("Komponen >= 90% Varians", f"{n_90} komponen")

kotak(
    f"Dari <b>13 fitur asli</b>, dibutuhkan <b>{n_80} komponen utama</b> untuk mempertahankan minimal 80% informasi (varians), "
    f"dan <b>{n_90} komponen utama</b> untuk mempertahankan minimal 90% informasi.",
    "info", "RINGKASAN VARIANS PCA"
)

col1, col2 = st.columns(2)
with col1:
    st.subheader("Scree Plot & Varians Kumulatif")
    komponen_label = [f"PC{i+1}" for i in range(len(var_ratio))]
    fig_scree = go.Figure()
    fig_scree.add_trace(go.Bar(
        x=komponen_label, y=var_ratio * 100,
        name="Varians Individual (%)", marker_color=WARNA_AKSEN
    ))
    fig_scree.add_trace(go.Scatter(
        x=komponen_label, y=var_kumulatif * 100,
        mode="lines+markers", name="Varians Kumulatif (%)",
        line=dict(color=WARNA_SEHAT, width=3)
    ))
    fig_scree.update_layout(yaxis_title="Persentase Varians (%)", xaxis_title="Komponen Utama")
    st.plotly_chart(tata_letak_plotly(fig_scree, 380), use_container_width=True)

with col2:
    st.subheader("Sebaran Pasien pada 2 Komponen Utama (PC1 vs PC2)")
    df_pca2 = pd.DataFrame({
        "PC1": komponen_full[:, 0],
        "PC2": komponen_full[:, 1],
        "Diagnosis": y.map({0: "Sehat", 1: "Penyakit Jantung"})
    })
    fig_2d = px.scatter(
        df_pca2, x="PC1", y="PC2", color="Diagnosis",
        color_discrete_map={"Sehat": WARNA_SEHAT, "Penyakit Jantung": WARNA_SAKIT},
        title="Proyeksi 2D PCA"
    )
    st.plotly_chart(tata_letak_plotly(fig_2d, 380), use_container_width=True)

st.subheader("Kontribusi (Loading) Tiap Fitur terhadap PC1 – PC4")
loadings = pd.DataFrame(
    pca_full.named_steps["pca"].components_[:4].T,
    index=X.columns,
    columns=["PC1", "PC2", "PC3", "PC4"]
).round(4)
st.dataframe(loadings, use_container_width=True)