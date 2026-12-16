import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import roc_curve
from utils import (KONFIGURASI, bagi_data, fmt, hero, latih_model_dasar, tata_letak_plotly)

hero("Modelling & Evaluasi Metrik", "Perbandingan performa 4 algoritma klasifikasi pada data uji (20% stratified split).")

with st.expander("📖 Panduan Singkat Arti Istilah Evaluasi (Untuk Orang Awam)", expanded=True):
    st.markdown(
        """
        - **Accuracy (Akurasi):** Persentase tebakan model yang benar secara keseluruhan (baik sehat maupun sakit).
        - **Recall (Sensitivitas / Daya Tangkap):** Seberapa jeli model menangkap pasien yang **benar-benar sakit**. Di dunia medis, angka ini **paling penting** agar jangan sampai orang sakit dianggap sehat.
        - **Precision (Ketepatan):** Dari semua pasien yang ditebak sakit oleh model, berapa persen yang memang benar-benar sakit.
        - **F1-Score:** Nilai gabungan penyeimbang antara *Precision* dan *Recall*.
        - **ROC-AUC:** Skor kemampuan model membedakan orang sehat dan sakit (semakin mendekati **1,00** semakin pintar).
        """
    )

_, Xte, _, yte = bagi_data()
models, df_metrik, prediksi = latih_model_dasar()

st.subheader("Konfigurasi Empat Algoritma")
st.dataframe(KONFIGURASI, use_container_width=True, hide_index=True)

st.subheader("Tabel Perbandingan Metrik Evaluasi (Data Uji)")
kolom_tampil = ["Model", "Accuracy", "Precision", "Recall", "F1", "F1 makro", "ROC-AUC", "F1 makro CV"]
df_tampil = df_metrik[kolom_tampil].sort_values("ROC-AUC", ascending=False).copy()
for k in kolom_tampil[1:]:
    df_tampil[k] = df_tampil[k].apply(lambda v: fmt(v))
st.dataframe(df_tampil, use_container_width=True, hide_index=True)

col1, col2 = st.columns(2)
with col1:
    st.subheader("Kurva ROC (Receiver Operating Characteristic)")
    fig_roc = go.Figure()
    for nama, (_, skor) in prediksi.items():
        fpr, tpr, _ = roc_curve(yte, skor)
        auc_val = df_metrik.loc[df_metrik["Model"] == nama, "ROC-AUC"].values[0]
        fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{nama} (AUC={auc_val:.3f})"))
    fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="gray"), name="Random (0.500)"))
    fig_roc.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
    st.plotly_chart(tata_letak_plotly(fig_roc, 400), use_container_width=True)

with col2:
    st.subheader("Confusion Matrix per Model")
    pilih_m = st.selectbox("Pilih Model:", list(models.keys()))
    row = df_metrik[df_metrik["Model"] == pilih_m].iloc[0]
    cm = [[row["TN"], row["FP"]], [row["FN"], row["TP"]]]
    fig_cm = px.imshow(
        cm, text_auto=True,
        x=["Prediksi Sehat (0)", "Prediksi Sakit (1)"],
        y=["Aktual Sehat (0)", "Aktual Sakit (1)"],
        color_continuous_scale="Reds",
        title=f"Confusion Matrix - {pilih_m}"
    )
    st.plotly_chart(tata_letak_plotly(fig_cm, 350), use_container_width=True)