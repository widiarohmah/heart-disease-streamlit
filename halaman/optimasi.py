import pandas as pd
import streamlit as st
from utils import fmt, hero, jalankan_optimasi, kotak

hero("Teknik Optimasi Model (SVM + SelectKBest)", "Seleksi fitur ANOVA F-value dan pencarian hyperparameter terbaik dengan GridSearchCV 5-Fold.")

opt = jalankan_optimasi()
bp = opt["params"]
seb = opt["hasil"]["Sebelum"]
ses = opt["hasil"]["Sesudah"]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Fitur Terpilih (k)", f"{bp['seleksi__k']} dari 13")
c2.metric("Parameter C Terbaik", str(bp["model__C"]))
c3.metric("Gamma Terbaik", str(bp["model__gamma"]))
c4.metric("Akurasi CV Terbaik", fmt(opt["cv_terbaik"]))

col1, col2 = st.columns(2)
with col1:
    kotak(
        f"Model default (13 fitur, C=1, gamma='scale'):<br>"
        f"• Accuracy Uji: <b>{fmt(seb['Accuracy'])}</b><br>"
        f"• F1-Score Uji: <b>{fmt(seb['F1'])}</b><br>"
        f"• ROC-AUC Uji: <b>{fmt(seb['ROC-AUC'])}</b>",
        "sebelum", "SEBELUM OPTIMASI"
    )
with col2:
    kotak(
        f"Model optimal ({bp['seleksi__k']} fitur, C={bp['model__C']}, gamma={bp['model__gamma']}):<br>"
        f"• Accuracy Uji: <b>{fmt(ses['Accuracy'])}</b><br>"
        f"• F1-Score Uji: <b>{fmt(ses['F1'])}</b><br>"
        f"• ROC-AUC Uji: <b>{fmt(ses['ROC-AUC'])}</b>",
        "sesudah", "SESUDAH OPTIMASI"
    )

st.subheader("Fitur Terpilih oleh SelectKBest")
st.write(", ".join([f"`{f}`" for f in opt["fitur_terpilih"]]))

st.subheader("10 Kombinasi Hyperparameter Teratas (GridSearchCV)")
top10 = (
    opt["tabel"]
    .sort_values("rank_test_score")
    [["rank_test_score", "param_seleksi__k", "param_model__C", "param_model__gamma", "mean_test_score", "std_test_score"]]
    .head(10)
)
top10.columns = ["Rank", "Jumlah Fitur (k)", "C", "Gamma", "Mean CV Accuracy", "Std CV"]
st.dataframe(top10, use_container_width=True, hide_index=True)