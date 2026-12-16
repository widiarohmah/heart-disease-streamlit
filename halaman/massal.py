import pandas as pd
import streamlit as st
from utils import daftar_fitur, hero, kotak, model_prediksi, siapkan_xy

hero("Prediksi Massal (Unggah CSV)", "Unggah file CSV berisi data beberapa pasien untuk mendapatkan hasil prediksi sekaligus.")

fitur_wajib = daftar_fitur()
X_contoh, _ = siapkan_xy()

kotak(
    f"File CSV harus memiliki 13 kolom berikut: <code>{', '.join(fitur_wajib)}</code>. "
    "Anda dapat mengunduh contoh template CSV di bawah ini untuk uji coba.",
    "info", "FORMAT FILE CSV"
)

st.download_button(
    "Unduh Template CSV (10 Sampel Pasien)",
    data=X_contoh.head(10).to_csv(index=False).encode("utf-8"),
    file_name="template_pasien_jantung.csv",
    mime="text/csv",
)

daftar_model = model_prediksi()
nama_model = st.selectbox("Pilih Model Prediksi Massal:", list(daftar_model.keys()))
file_csv = st.file_uploader("Unggah file CSV pasien", type=["csv"])

if file_csv is not None:
    df_up = pd.read_csv(file_csv)
    kurang = [c for c in fitur_wajib if c not in df_up.columns]
    if kurang:
        st.error(f"Kolom berikut tidak ditemukan di file CSV Anda: {kurang}")
    else:
        m = daftar_model[nama_model]
        X_in = df_up[fitur_wajib]
        pred = m.predict(X_in)
        df_hasil = df_up.copy()
        df_hasil["Prediksi_Kelas"] = pred
        df_hasil["Diagnosis"] = pd.Series(pred).map({0: "Sehat", 1: "Penyakit Jantung"})
        if hasattr(m, "predict_proba"):
            df_hasil["Probabilitas_Risiko (%)"] = (m.predict_proba(X_in)[:, 1] * 100).round(2)

        st.success(f"Berhasil memprediksi {len(df_hasil)} data pasien menggunakan {nama_model}.")
        st.dataframe(df_hasil, use_container_width=True)
        st.download_button(
            "Unduh Hasil Prediksi (CSV)",
            data=df_hasil.to_csv(index=False).encode("utf-8"),
            file_name="hasil_prediksi_jantung.csv",
            mime="text/csv",
            type="primary"
        )