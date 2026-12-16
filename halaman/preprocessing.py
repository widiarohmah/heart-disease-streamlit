import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from utils import bagi_data, hero, kotak, pca_pipeline, ringkas_kualitas_data, siapkan_xy, tata_letak_plotly

hero("Preprocessing & Reduksi Dimensi", "Penanganan missing values, feature scaling, pembagian data, dan visualisasi PCA.")

q = ringkas_kualitas_data()
X, y = siapkan_xy()
Xtr, Xte, ytr, yte = bagi_data()

c1, c2 = st.columns(2)
with c1:
    kotak(
        f"Ditemukan <b>{q['missing']} nilai hilang (?)</b> pada kolom <code>ca</code> (4 baris) dan <code>thal</code> (2 baris), "
        f"serta rentang skala fitur yang sangat berbeda (misal <code>oldpeak</code> 0–6,2 vs <code>chol</code> 126–564 mg/dl).",
        "sebelum", "SEBELUM PREPROCESSING"
    )
with c2:
    kotak(
        f"1. <b>Imputasi Median</b> (SimpleImputer) agar tahan terhadap outlier.<br>"
        f"2. <b>StandardScaler</b> (mean=0, std=1) untuk algoritma berbasis jarak (SVM & K-NN).<br>"
        f"3. <b>Stratified Split 80:20</b> ({len(Xtr)} data latih, {len(Xte)} data uji).",
        "sesudah", "SESUDAH PREPROCESSING"
    )

st.subheader("Perbandingan Skala Sebelum vs Sesudah StandardScaler")
imp = SimpleImputer(strategy="median")
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(imp.fit_transform(X)), columns=X.columns)

tab_a, tab_b = st.tabs(["Sebelum Scaling (Mentah)", "Sesudah StandardScaler"])
with tab_a:
    fig1 = px.box(X[["age", "trestbps", "chol", "thalach", "oldpeak"]], title="Rentang Nilai Fitur Mentah")
    st.plotly_chart(tata_letak_plotly(fig1, 360), use_container_width=True)
with tab_b:
    fig2 = px.box(X_scaled[["age", "trestbps", "chol", "thalach", "oldpeak"]], title="Rentang Nilai Setelah StandardScaler")
    st.plotly_chart(tata_letak_plotly(fig2, 360), use_container_width=True)

st.subheader("Proyeksi 2D Principal Component Analysis (PCA)")
pca = pca_pipeline(2)
komponen = pca.fit_transform(X)
var_ratio = pca.named_steps["pca"].explained_variance_ratio_
df_pca = pd.DataFrame({
    "PC1": komponen[:, 0],
    "PC2": komponen[:, 1],
    "Diagnosis": y.map({0: "Sehat", 1: "Penyakit Jantung"})
})
fig_pca = px.scatter(
    df_pca, x="PC1", y="PC2", color="Diagnosis",
    color_discrete_map={"Sehat": "#2a9d8f", "Penyakit Jantung": "#e63946"},
    title=f"Visualisasi PCA 2 Komponen (Total Varians Dijelaskan: {(var_ratio.sum()*100):.2f}%)"
)
st.plotly_chart(tata_letak_plotly(fig_pca, 420), use_container_width=True)