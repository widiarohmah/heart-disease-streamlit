"""
Fungsi bersama untuk website Klasifikasi Penyakit Jantung (UCI Heart Disease).
"""
import time
import warnings
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_validate, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

RANDOM_STATE = 42

WARNA_SEHAT = "#2a9d8f"
WARNA_SAKIT = "#e63946"
WARNA_AKSEN = "#c1121f"
WARNA_NETRAL = "#6c757d"

URL_UCI = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"

KOLOM_UCI = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"
]

DESKRIPSI_FITUR = {
    "age": ("Usia Pasien", "Umur pasien dalam satuan tahun"),
    "sex": ("Jenis Kelamin", "1 = Laki-laki, 0 = Perempuan"),
    "cp": ("Jenis Nyeri Dada", "1: Nyeri khas jantung, 2: Nyeri tidak khas, 3: Nyeri non-jantung, 4: Tanpa nyeri"),
    "trestbps": ("Tekanan Darah Istirahat", "Tekanan darah atas (sistolik) dalam mmHg saat masuk RS"),
    "chol": ("Kadar Kolesterol", "Total kolesterol dalam darah (mg/dL)"),
    "fbs": ("Gula Darah Puasa Tinggi", "1 = Gula darah > 120 mg/dL (tinggi), 0 = Normal"),
    "restecg": ("Hasil Rekam Jantung (EKG)", "0: Normal, 1: Kelainan ringan, 2: Penebalan otot jantung"),
    "thalach": ("Detak Jantung Maksimum", "Detak jantung tertinggi yang dicapai saat tes olahraga"),
    "exang": ("Nyeri Dada Saat Olahraga", "1 = Ya (terasa nyeri), 0 = Tidak nyeri"),
    "oldpeak": ("Penurunan Grafik Jantung", "Tingkat kelelahan jantung pada grafik EKG setelah olahraga"),
    "slope": ("Arah Grafik Jantung", "1: Naik (normal), 2: Datar, 3: Menurun (gangguan aliran darah)"),
    "ca": ("Pembuluh Darah Tersumbat", "Jumlah pembuluh darah utama jantung yang menyempit (0 sampai 3)"),
    "thal": ("Tes Aliran Darah (Thalassemia)", "3 = Normal, 6 = Cacat permanen, 7 = Gangguan aliran saat aktivitas"),
}


# --------------------------------------------------------------------------- #
# Tema & Komponen UI (Tema Kardiologi / Jantung Animasi)
# --------------------------------------------------------------------------- #
def pasang_tema():
    st.markdown(
        f"""
        <style>
        .block-container {{ padding-top: 2rem; padding-bottom: 3rem; max-width: 1200px; }}
        h1 {{ letter-spacing: -0.5px; }}
        [data-testid="stMetric"] {{
            background: linear-gradient(180deg, rgba(193,18,31,0.06) 0%, rgba(128,128,128,0.05) 100%);
            border: 1px solid rgba(193,18,31,0.22);
            border-left: 5px solid {WARNA_AKSEN};
            padding: 0.8rem 1rem; border-radius: 12px;
        }}
        .kotak {{
            border-radius: 12px; padding: 0.9rem 1.1rem; margin: 0.5rem 0 1rem 0;
            border: 1px solid rgba(128,128,128,0.22); background: rgba(128,128,128,0.06);
        }}
        .kotak.sebelum {{ border-left: 5px solid {WARNA_SAKIT}; }}
        .kotak.sesudah {{ border-left: 5px solid {WARNA_SEHAT}; }}
        .kotak.info    {{ border-left: 5px solid {WARNA_AKSEN}; }}
        .kotak b.tag   {{ font-size: 0.75rem; letter-spacing: 1px; }}

        /* Animasi Detak Jantung */
        @keyframes detakJantung {{
            0%   {{ transform: scale(1); }}
            14%  {{ transform: scale(1.14); }}
            28%  {{ transform: scale(1); }}
            42%  {{ transform: scale(1.10); }}
            70%  {{ transform: scale(1); }}
        }}
        @keyframes garisEcg {{
            0%   {{ stroke-dashoffset: 320; }}
            100% {{ stroke-dashoffset: 0; }}
        }}

        .hero-cardio {{
            display: flex; align-items: center; justify-content: space-between; gap: 1.5rem;
            padding: 1.8rem 2.2rem; border-radius: 18px; margin-bottom: 1.2rem;
            background: radial-gradient(circle at 88% 50%, #a4161a 0%, #660708 55%, #161a1d 100%);
            color: white; box-shadow: 0 10px 25px rgba(164, 22, 26, 0.25);
            position: relative; overflow: hidden;
        }}
        .hero-cardio h1 {{ color: white; margin: 0 0 .4rem 0; font-size: 2rem; }}
        .hero-cardio p  {{ color: rgba(255,255,255,.90); margin: 0; font-size: 1.02rem; }}
        .ikon-jantung {{
            flex-shrink: 0; width: 92px; height: 92px;
            background: rgba(255,255,255,0.10); border: 1px solid rgba(255,255,255,0.22);
            border-radius: 50%; display: flex; align-items: center; justify-content: center;
            animation: detakJantung 1.6s infinite ease-in-out;
        }}
        .ecg-line {{
            stroke-dasharray: 320;
            animation: garisEcg 2.5s linear infinite;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def hero(judul, subjudul):
    svg_jantung = (
        '<div class="ikon-jantung">'
        '<svg width="56" height="56" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">'
        '<path d="M32 56C32 56 8 41.5 8 22.5C8 14.5 14.2 8.5 21.8 8.5C26.4 8.5 30.3 10.8 32 14.2C33.7 10.8 37.6 8.5 42.2 8.5C49.8 8.5 56 14.5 56 22.5C56 41.5 32 56 32 56Z" fill="#ff4d6d" fill-opacity="0.30" stroke="#ffccd5" stroke-width="2.5"/>'
        '<polyline class="ecg-line" points="10,32 22,32 26,21 31,43 36,16 40,36 44,32 54,32" stroke="#ffffff" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/>'
        '</svg>'
        '</div>'
    )
    html = (
        f'<div class="hero-cardio">'
        f'<div><h1>{judul}</h1><p>{subjudul}</p></div>'
        f'{svg_jantung}'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)

def kotak(isi, jenis="info", tag=None):
    label = f'<b class="tag">{tag}</b><br>' if tag else ""
    st.markdown(f'<div class="kotak {jenis}">{label}{isi}</div>', unsafe_allow_html=True)


def tata_letak_plotly(fig, tinggi=380):
    fig.update_layout(height=tinggi, margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=-0.2))
    return fig


def fmt(x, d=4):
    return f"{x:.{d}f}".replace(".", ",")


# --------------------------------------------------------------------------- #
# Data UCI Heart Disease (Cleveland)
# --------------------------------------------------------------------------- #
@st.cache_data
def muat_data_mentah():
    """Mengambil dataset Cleveland Heart Disease langsung dari UCI Machine Learning Repository."""
    df = pd.read_csv(URL_UCI, names=KOLOM_UCI, na_values="?")
    return df


@st.cache_data
def siapkan_xy():
    df = muat_data_mentah().copy()
    # Target UCI: 0 = Sehat, 1..4 = Terindikasi Penyakit Jantung -> Biner (0 vs 1)
    y = (df["target"] > 0).astype(int)
    X = df.drop(columns=["target"])
    return X, y


@st.cache_data
def bagi_data():
    X, y = siapkan_xy()
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)


def daftar_fitur():
    X, _ = siapkan_xy()
    return list(X.columns)


def ringkas_kualitas_data():
    df = muat_data_mentah()
    X, y = siapkan_xy()
    q1, q3 = X.quantile(0.25), X.quantile(0.75)
    iqr = q3 - q1
    mask = (X < q1 - 1.5 * iqr) | (X > q3 + 1.5 * iqr)
    return {
        "baris": len(df),
        "kolom": df.shape[1],
        "missing": int(df.isna().sum().sum()),
        "missing_kolom": df.isna().sum()[df.isna().sum() > 0].to_dict(),
        "duplikat": int(df.duplicated().sum()),
        "outlier_baris": int(mask.any(axis=1).sum()),
        "outlier_sel": int(mask.sum().sum()),
        "miring": int((X.skew().abs() > 1).sum()),
        "sehat": int((y == 0).sum()),
        "sakit": int((y == 1).sum()),
        "rasio": (y == 0).sum() / (y == 1).sum(),
    }


# --------------------------------------------------------------------------- #
# Model & Evaluasi
# --------------------------------------------------------------------------- #
def _pipe(model, scale=True):
    langkah = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        langkah.append(("scaler", StandardScaler()))
    langkah.append(("model", model))
    return Pipeline(langkah)


NAMA_MODEL = ["SVC RBF", "Random Forest", "K-NN", "Decision Tree"]


def model_empat():
    return {
        "SVC RBF": _pipe(SVC(C=1, gamma="scale", probability=True, random_state=RANDOM_STATE)),
        "Random Forest": _pipe(RandomForestClassifier(n_estimators=100, max_depth=6, random_state=RANDOM_STATE), False),
        "K-NN": _pipe(KNeighborsClassifier(n_neighbors=7, weights="distance")),
        "Decision Tree": _pipe(DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE), False),
    }


KONFIGURASI = pd.DataFrame(
    [
        ("Non-parametrik", "SVC kernel RBF", "C = 1, gamma = scale", "Ya (StandardScaler)"),
        ("Pohon dan ensemble", "Random Forest", "100 pohon, max_depth = 6", "Tidak perlu"),
        ("Non-parametrik", "K-NN Classifier", "k = 7, weights = distance", "Ya (StandardScaler)"),
        ("Pohon dan ensemble", "Decision Tree", "max_depth = 4", "Tidak perlu"),
    ],
    columns=["Kelompok", "Model", "Konfigurasi", "Perlu scaling"],
)


def skor_model(m, X):
    if hasattr(m, "predict_proba"):
        return m.predict_proba(X)[:, 1]
    return m.decision_function(X)


def hitung_metrik(y_true, y_pred, skor=None):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "F1 makro": f1_score(y_true, y_pred, average="macro"),
        "ROC-AUC": roc_auc_score(y_true, skor) if skor is not None else np.nan,
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


@st.cache_resource(show_spinner="Melatih 4 model klasifikasi...")
def latih_model_dasar():
    Xtr, Xte, ytr, yte = bagi_data()
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    model, baris, prediksi = {}, [], {}
    for nama, m in model_empat().items():
        t0 = time.perf_counter(); m.fit(Xtr, ytr); t_latih = time.perf_counter() - t0
        t0 = time.perf_counter(); pred = m.predict(Xte); t_pred = time.perf_counter() - t0
        skor = skor_model(m, Xte)
        met = hitung_metrik(yte, pred, skor)
        cvs = cross_validate(m, Xtr, ytr, cv=cv, scoring="f1_macro")["test_score"]
        met.update({"Model": nama, "F1 makro CV": cvs.mean(), "F1 makro CV std": cvs.std(),
                    "Waktu latih (dtk)": t_latih, "Waktu prediksi (dtk)": t_pred})
        baris.append(met); model[nama] = m; prediksi[nama] = (pred, skor)
    return model, pd.DataFrame(baris), prediksi


def model_svc_optimasi(k=10, C=1, gamma="scale", probabilitas=True):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("seleksi", SelectKBest(f_classif, k=k)),
        ("model", SVC(C=C, gamma=gamma, probability=probabilitas, random_state=RANDOM_STATE)),
    ])


@st.cache_resource(show_spinner="Menjalankan Grid Search...")
def jalankan_optimasi():
    Xtr, Xte, ytr, yte = bagi_data()
    pipa = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("seleksi", SelectKBest(f_classif)),
        ("model", SVC(random_state=RANDOM_STATE)),
    ])
    grid = {
        "seleksi__k": [8, 10, 13],
        "model__C": [0.1, 1, 10],
        "model__gamma": ["scale", 0.01, 0.1],
    }
    # n_jobs=1 wajib digunakan di Streamlit Cloud agar tidak melebihi batas RAM
    gs = GridSearchCV(pipa, grid, cv=5, scoring="accuracy", n_jobs=1).fit(Xtr, ytr)
    bp = gs.best_params_
    terbaik = model_svc_optimasi(bp["seleksi__k"], bp["model__C"], bp["model__gamma"]).fit(Xtr, ytr)
    sebelum = model_svc_optimasi(13, 1, "scale").fit(Xtr, ytr)
    hasil = {}
    for nama, m in [("Sebelum", sebelum), ("Sesudah", terbaik)]:
        pred, skor = m.predict(Xte), skor_model(m, Xte)
        hasil[nama] = hitung_metrik(yte, pred, skor)
    fitur_terpilih = list(Xtr.columns[terbaik.named_steps["seleksi"].get_support()])
    return {
        "gs": gs, "params": bp, "cv_terbaik": gs.best_score_,
        "model": terbaik, "hasil": hasil, "fitur_terpilih": fitur_terpilih,
        "tabel": pd.DataFrame(gs.cv_results_),
    }


@st.cache_resource(show_spinner="Menyiapkan model prediksi...")
def model_prediksi():
    daftar = {"SVC RBF + Optimasi (Terbaik)": jalankan_optimasi()["model"]}
    dasar, _, _ = latih_model_dasar()
    daftar.update(dasar)
    return daftar


def pca_pipeline(n):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=n, random_state=RANDOM_STATE)),
    ])
