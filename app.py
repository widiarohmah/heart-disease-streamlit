"""
Website Klasifikasi Penyakit Jantung (UCI Heart Disease) - Streamlit.
Jalankan lokal: streamlit run app.py
"""
import streamlit as st

st.set_page_config(
    page_title="Klasifikasi Penyakit Jantung - UCI",
    page_icon=":anatomical_heart:",
    layout="wide",
)

from utils import pasang_tema  # noqa: E402

pasang_tema()

halaman = {
    "Pengantar": [
        st.Page("halaman/beranda.py", title="Beranda", icon=":material/home:", default=True),
        st.Page("halaman/dataset.py", title="Tentang Dataset", icon=":material/database:"),
        st.Page("halaman/eda.py", title="Eksplorasi Data (EDA)", icon=":material/bar_chart:"),
    ],
    "Pengolahan & Model": [
        st.Page("halaman/preprocessing.py", title="Preprocessing", icon=":material/tune:"),
        st.Page("halaman/pca.py", title="Reduksi Dimensi (PCA)", icon=":material/scatter_plot:"),
        st.Page("halaman/optimasi.py", title="Teknik Optimasi (SVM)", icon=":material/auto_fix_high:"),
        st.Page("halaman/modelling.py", title="Modelling & Evaluasi", icon=":material/model_training:"),
    ],
    "Penerapan": [
        st.Page("halaman/prediksi.py", title="Prediksi Satu Pasien", icon=":material/person_search:"),
        st.Page("halaman/massal.py", title="Prediksi Massal (CSV)", icon=":material/upload_file:"),
        st.Page("halaman/kesimpulan.py", title="Kesimpulan & Saran", icon=":material/task_alt:"),
    ],
}

nav = st.navigation(halaman)

with st.sidebar:
    st.markdown(
        """
        <div style="text-align:center; padding: 0.6rem 0 0.8rem 0; border-bottom: 1px solid rgba(128,128,128,0.2); margin-bottom: 0.8rem;">
            <svg width="46" height="46" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
                <path d="M32 56C32 56 8 41.5 8 22.5C8 14.5 14.2 8.5 21.8 8.5C26.4 8.5 30.3 10.8 32 14.2C33.7 10.8 37.6 8.5 42.2 8.5C49.8 8.5 56 14.5 56 22.5C56 41.5 32 56 32 56Z"
                      fill="#c1121f" fill-opacity="0.22" stroke="#c1121f" stroke-width="3"/>
                <polyline points="12,32 23,32 27,22 31,42 36,18 40,35 44,32 52,32"
                          stroke="#c1121f" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
            </svg>
            <div style="font-weight:700; font-size:0.95rem; margin-top:4px;">CardioML Analytics</div>
            <div style="font-size:0.75rem; opacity:0.75;">UCI Heart Disease Classifier</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(" Machine Learning \nKlasifikasi Penyakit Jantung - Dataset UCI Cleveland")
    
    st.markdown(
        "**Disusun oleh Kelompok 7 :**  \n"
        "1. Widia Rohmah (241011403039)  \n"
        "2. Elsa Junita Putri Yolanda Gulo (241011402903)  \n"
        "\n"
        "**Dosen Pengampu : Farizi Ilham S.Kom., M.Kom.**  \n"
    )

nav.run()