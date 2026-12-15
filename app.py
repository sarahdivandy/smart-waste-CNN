import streamlit as st
from PIL import Image
import numpy as np
import tensorflow as tf
import pandas as pd
from datetime import datetime
import os

# =========================================================
# KONFIGURASI HALAMAN
# =========================================================
st.set_page_config(
    page_title="ECO-SCAN | Smart Waste Analyzer",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# CUSTOM CSS (Desain Infografis Hijau Modern)
# =========================================================
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(180deg, #f4faf5 0%, #eaf6ec 100%);
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0b3d2e 0%, #146c43 100%);
    }
    section[data-testid="stSidebar"] * {
        color: #ffffff !important;
    }
    section[data-testid="stSidebar"] .stRadio label {
        background: rgba(255,255,255,0.06);
        border-radius: 10px;
        padding: 8px 12px;
        margin-bottom: 4px;
        font-weight: 500;
    }

    /* Hero */
    .hero-box {
        background: linear-gradient(120deg, #e8f8ee 0%, #d1f0dc 60%, #ffffff 100%);
        border-radius: 22px;
        padding: 30px 34px;
        border: 1px solid #b9e4c9;
        box-shadow: 0 8px 24px rgba(15, 81, 50, 0.08);
        margin-bottom: 20px;
    }
    .hero-title {
        font-size: 40px;
        font-weight: 800;
        color: #0b3d2e;
        line-height: 1.1;
    }
    .hero-sub {
        font-size: 17px;
        color: #146c43;
        margin-top: 8px;
    }
    .badge-pill {
        display: inline-block;
        background: #0f5132;
        color: #fff;
        padding: 6px 16px;
        border-radius: 30px;
        font-size: 13px;
        font-weight: 600;
        margin-top: 12px;
    }

    /* Kartu statistik */
    .stat-card {
        background: #ffffff;
        border-radius: 16px;
        padding: 18px 14px;
        text-align: center;
        border: 1px solid #d7eee0;
        box-shadow: 0 4px 14px rgba(0,0,0,0.04);
        height: 100%;
    }
    .stat-num {
        font-size: 28px;
        font-weight: 800;
        color: #0f5132;
    }
    .stat-label {
        font-size: 13px;
        color: #5c7c6b;
        margin-top: 4px;
    }

    /* Kartu hasil */
    .result-card {
        background: #e9f9ef;
        border-radius: 16px;
        padding: 20px;
        border: 1px solid #b9e4c9;
    }
    .result-organik {
        font-size: 26px;
        font-weight: 800;
        color: #146c43;
    }
    .result-nonorganik {
        font-size: 26px;
        font-weight: 800;
        color: #b45309;
    }
    .conf-score {
        font-size: 32px;
        font-weight: 800;
        color: #0b3d2e;
    }

    /* Kartu info */
    .info-card {
        background: #ffffff;
        border-radius: 14px;
        padding: 16px;
        border-left: 5px solid #198754;
        margin-bottom: 10px;
        box-shadow: 0 3px 10px rgba(0,0,0,0.03);
    }
    .info-card-orange {
        border-left-color: #d97706;
    }

    /* Kartu tahun statistik */
    .year-card {
        background: #ffffff;
        border-radius: 16px;
        padding: 18px;
        border: 1px solid #d7eee0;
        text-align: center;
        box-shadow: 0 4px 12px rgba(0,0,0,0.04);
    }
    .year-title {
        font-size: 18px;
        font-weight: 800;
        color: #0b3d2e;
    }
    .year-num {
        font-size: 24px;
        font-weight: 800;
        color: #146c43;
    }

    /* Footer nama */
    .footer-name {
        text-align: center;
        font-size: 12px;
        font-weight: 600;
        color: #4f7a63;
        letter-spacing: 1.5px;
        margin-top: 30px;
        padding: 12px;
        border-top: 1px dashed #b9e4c9;
    }
</style>
""", unsafe_allow_html=True)

# =========================================================
# LOAD MODEL TFLITE
# =========================================================
@st.cache_resource
def load_tflite_model():
    interpreter = tf.lite.Interpreter(model_path="model_realwaste.tflite")
    interpreter.allocate_tensors()
    return interpreter

interpreter = load_tflite_model()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

INPUT_SHAPE = input_details[0]['shape']
IMG_HEIGHT = INPUT_SHAPE[1]
IMG_WIDTH = INPUT_SHAPE[2]

# =========================================================
# DESKRIPSI SAMPAH
# =========================================================
DESKRIPSI = {
    "Organik": {
        "emoji": "🌱",
        "judul": "Sampah Organik",
        "definisi": "Sampah yang berasal dari makhluk hidup (tumbuhan/hewan) dan mudah terurai secara alami oleh mikroorganisme.",
        "contoh": ["Sisa makanan", "Daun & ranting", "Kulit buah", "Sayuran busuk", "Kertas (terurai)", "Sisa dapur"],
        "pengolahan": ["Dijadikan kompos", "Biogas", "Pakan ternak", "Eco-enzyme"],
        "karakteristik": "Sampah organik berasal dari sisa makhluk hidup (tumbuhan, hewan, manusia) yang mudah terurai secara alami.",
        "rekomendasi": [
            "Dapat dimanfaatkan sebagai kompos",
            "Pisahkan dari sampah plastik",
            "Kumpulkan di wadah organik"
        ]
    },
    "Non-Organik": {
        "emoji": "🚫",
        "judul": "Sampah Non-Organik",
        "definisi": "Sampah yang berasal dari bahan sintetis/olahan manusia dan sulit terurai secara alami, butuh waktu puluhan hingga ratusan tahun.",
        "contoh": ["Plastik", "Kaleng & logam", "Kaca", "Styrofoam", "Baterai", "Karet"],
        "pengolahan": ["Daur ulang", "Bank sampah", "Insinerasi (terkontrol)", "Reduce & Reuse"],
        "karakteristik": "Sampah non-organik berasal dari bahan sintetis/olahan manusia yang sulit terurai secara alami.",
        "rekomendasi": [
            "Daur ulang kembali jika memungkinkan",
            "Buang ke bank sampah terdekat",
            "Hindari penggunaan sekali pakai"
        ]
    }
}

# =========================================================
# DATA STATISTIK SAMPAH INDONESIA 10 TAHUN (2017–2026)
# =========================================================
# Data simulasi/estimasi proporsi & timbulan sampah (juta ton/tahun)
# Organik & Non-Organik untuk keperluan visualisasi dashboard
STAT_TAHUNAN = {
    2017: {"organik": 18.2, "non_organik": 10.5},
    2018: {"organik": 19.1, "non_organik": 11.2},
    2019: {"organik": 20.0, "non_organik": 11.8},
    2020: {"organik": 19.5, "non_organik": 12.1},
    2021: {"organik": 20.8, "non_organik": 12.6},
    2022: {"organik": 21.4, "non_organik": 13.2},
    2023: {"organik": 22.0, "non_organik": 13.8},
    2024: {"organik": 22.6, "non_organik": 14.4},
    2025: {"organik": 23.1, "non_organik": 15.0},
    2026: {"organik": 23.8, "non_organik": 15.6},
}

def hitung_proporsi(org, non):
    total = org + non
    return (org / total * 100, non / total * 100) if total else (0, 0)

# =========================================================
# GAMBAR TEMPAT SAMPAH (HANYA BAGIAN BAWAH, BESAR)
# =========================================================
GAMBAR_TEMPAT_SAMPAH = "tempat-sampah.jpg"

def tampil_gambar_bawah():
    st.markdown("---")
    if os.path.exists(GAMBAR_TEMPAT_SAMPAH):
        st.image(GAMBAR_TEMPAT_SAMPAH, use_container_width=True, caption="Tempat Sampah")
    else:
        st.caption("Gambar tempat sampah tidak ditemukan (tempat-sampah.jpg)")

# =========================================================
# SESSION STATE
# =========================================================
if "history" not in st.session_state:
    st.session_state.history = []
if "last_image" not in st.session_state:
    st.session_state.last_image = None
if "last_result" not in st.session_state:
    st.session_state.last_result = None

# =========================================================
# SIDEBAR NAVIGASI
# =========================================================
with st.sidebar:
    st.markdown("## ♻️ ECO-SCAN")
    st.caption("Scan Your Waste, Save Your Planet")
    st.divider()

    menu = st.radio(
        "Navigasi",
        ["🏠 Home", "🔍 Detection", "📊 Statistics", "🕒 History", "📚 Education", "💡 Eco Tips", "ℹ️ About"],
        label_visibility="collapsed"
    )
    st.divider()
    st.markdown("💚 **Smart Waste Analyzer**")
    st.caption("Model: TFLite RealWaste CNN")

# =========================================================
# FUNGSI PREDIKSI TFLITE
# =========================================================
def predict_tflite(img):
    img_resized = img.resize((IMG_WIDTH, IMG_HEIGHT))
    arr = np.array(img_resized, dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0)

    interpreter.set_tensor(input_details[0]['index'], arr)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])

    pred = float(output[0][0])
    label = "Non-Organik" if pred > 0.5 else "Organik"
    conf = pred if pred > 0.5 else 1 - pred
    return label, conf

# =========================================================
# MENU: HOME
# =========================================================
if menu == "🏠 Home":
    st.markdown("""
    <div class="hero-box">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:20px;">
            <div>
                <div style="font-size:16px; font-weight:700; color:#146c43;">♻️ ECO-SCAN</div>
                <div class="hero-title">Smart Waste<br>Analyzer</div>
                <div class="hero-sub">Kenali sampahmu, mulai perubahan<br>untuk lingkungan yang lebih baik.</div>
                <div class="badge-pill">✨ Smart Analyzer</div>
            </div>
            <div style="text-align:right; font-size:14px; color:#146c43;">
                <b>Reduce • Reuse • Recycle</b><br>
                <span style="font-size:12px;">Scan Your Waste, Save Your Planet</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    total = len(st.session_state.history)
    org = sum(1 for h in st.session_state.history if h["hasil"] == "Organik")
    non = total - org
    prop = (org / total * 100) if total > 0 else 0

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="stat-card"><div class="stat-num">{total}</div><div class="stat-label">Total Analisis</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="stat-card"><div class="stat-num">{org}</div><div class="stat-label">Sampah Organik</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="stat-card"><div class="stat-num">{non}</div><div class="stat-label">Sampah Non-Organik</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="stat-card"><div class="stat-num">{prop:.1f}%</div><div class="stat-label">Proporsi Organik</div></div>', unsafe_allow_html=True)

    st.markdown("### 📊 Waste Distribution")
    if total > 0:
        df_chart = pd.DataFrame({
            "Kategori": ["Organik", "Non-Organik"],
            "Jumlah": [org, non]
        })
        st.bar_chart(df_chart.set_index("Kategori"))
    else:
        st.info("Belum ada data analisis. Mulai dari menu **Detection** 🔍")

    st.markdown("### 🌱 Mari jaga lingkungan!")
    st.write("Dengan memilah sampah, kita ikut menjaga bumi untuk masa depan.")

    # Gambar tempat sampah BESAR di bagian bawah Home
    tampil_gambar_bawah()

# =========================================================
# MENU: DETECTION
# =========================================================
elif menu == "🔍 Detection":
    st.title("🔍 Analisis Sampah")
    st.caption("Upload gambar sampah (PNG, JPG, JPEG) atau ambil dari kamera.")

    mode = st.radio("Sumber gambar:", ["📷 Kamera", "🖼️ Upload"], horizontal=True)
    img_file = None
    if mode == "📷 Kamera":
        img_file = st.camera_input("Ambil gambar sampah")
    else:
        img_file = st.file_uploader("Upload gambar", type=["jpg", "jpeg", "png"])

    col1, col2, col3 = st.columns(3)
    with col1:
        predict_btn = st.button("🔍 Prediksi", use_container_width=True, type="primary")
    with col2:
        reset_btn = st.button("🔄 Reset", use_container_width=True)
    with col3:
        clear_btn = st.button("🗑️ Hapus History", use_container_width=True)

    if reset_btn:
        st.session_state.last_image = None
        st.session_state.last_result = None
        st.rerun()

    if clear_btn:
        st.session_state.history = []
        st.rerun()

    if img_file is not None and predict_btn:
        img = Image.open(img_file).convert("RGB")
        label, conf = predict_tflite(img)

        st.session_state.last_image = img
        st.session_state.last_result = (label, conf)
        st.session_state.history.append({
            "waktu": datetime.now().strftime("%d %b %Y, %H:%M"),
            "hasil": label,
            "confidence": f"{conf*100:.1f}%"
        })

    if st.session_state.last_image is not None and st.session_state.last_result is not None:
        label, conf = st.session_state.last_result
        col_img, col_res = st.columns([1, 1])

        with col_img:
            st.image(st.session_state.last_image, caption="Gambar", use_container_width=True)

        with col_res:
            st.subheader("Hasil Analisis")
            if label == "Organik":
                st.markdown(f'<div class="result-card"><div class="result-organik">🌱 {label}</div></div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="result-card"><div class="result-nonorganik">🚫 {label}</div></div>', unsafe_allow_html=True)

            st.markdown(f'<div class="conf-score">{conf*100:.1f}%</div>', unsafe_allow_html=True)
            st.caption("Confidence Score")
            st.progress(float(conf))

            if st.button("🔁 Prediksi Lagi", use_container_width=True):
                st.session_state.last_image = None
                st.session_state.last_result = None
                st.rerun()

        d = DESKRIPSI[label]
        ck, cr = st.columns(2)
        with ck:
            st.markdown("#### 🧠 Karakteristik")
            st.markdown(f'<div class="info-card">{d["karakteristik"]}</div>', unsafe_allow_html=True)
        with cr:
            st.markdown("#### ✅ Rekomendasi Pengolahan")
            items = "<br>".join([f"✔️ {r}" for r in d["rekomendasi"]])
            st.markdown(f'<div class="info-card info-card-orange">{items}</div>', unsafe_allow_html=True)

# =========================================================
# MENU: STATISTICS (10 TAHUN KE BELAKANG + PILIH TAHUN)
# =========================================================
elif menu == "📊 Statistics":
    st.title("📊 Statistik Sampah Indonesia")
    st.caption("Data perbandingan Sampah Organik vs Non-Organik 10 Tahun Terakhir (2017–2026)")

    daftar_tahun = sorted(STAT_TAHUNAN.keys())
    pilihan_tahun = st.selectbox("📅 Pilih Tahun untuk Ditampilkan:", daftar_tahun, index=len(daftar_tahun)-1)

    data = STAT_TAHUNAN[pilihan_tahun]
    org = data["organik"]
    non = data["non_organik"]
    total = org + non
    p_org, p_non = hitung_proporsi(org, non)

    # Kartu ringkasan tahun terpilih
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="stat-card"><div class="year-title">Tahun {pilihan_tahun}</div><div class="stat-label">Periode Data</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="stat-card"><div class="stat-num">{org:.1f} jt</div><div class="stat-label">Sampah Organik ({p_org:.1f}%)</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="stat-card"><div class="stat-num">{non:.1f} jt</div><div class="stat-label">Sampah Non-Organik ({p_non:.1f}%)</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="stat-card"><div class="stat-num">{total:.1f} jt</div><div class="stat-label">Total Timbulan</div></div>', unsafe_allow_html=True)

    st.markdown("### 📈 Grafik 10 Tahun Terakhir")
    df_10 = pd.DataFrame([
        {
            "Tahun": th,
            "Organik": STAT_TAHUNAN[th]["organik"],
            "Non-Organik": STAT_TAHUNAN[th]["non_organik"],
            "Total": STAT_TAHUNAN[th]["organik"] + STAT_TAHUNAN[th]["non_organik"]
        }
        for th in daftar_tahun
    ]).set_index("Tahun")

    st.bar_chart(df_10[["Organik", "Non-Organik"]])
    st.line_chart(df_10[["Total"]])

    st.markdown("### 📋 Tabel Data 10 Tahun Terakhir")
    st.dataframe(df_10, use_container_width=True)

    # Perbandingan visual tahun terpilih (progress bar persentase)
    st.markdown(f"### ⚖️ Perbandingan Proporsi Tahun {pilihan_tahun}")
    st.write(f"**Organik: {p_org:.1f}%**")
    st.progress(p_org / 100)
    st.write(f"**Non-Organik: {p_non:.1f}%**")
    st.progress(p_non / 100)

# =========================================================
# MENU: HISTORY
# =========================================================
elif menu == "🕒 History":
    st.title("🕒 Riwayat Analisis")
    if st.session_state.history:
        df = pd.DataFrame(st.session_state.history[::-1])
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("Belum ada riwayat deteksi.")

# =========================================================
# MENU: EDUCATION
# =========================================================
elif menu == "📚 Education":
    st.title("📚 Edukasi Sampah")
    st.markdown("### Perbedaan Sampah")
    col_o, col_n = st.columns(2)

    with col_o:
        d = DESKRIPSI["Organik"]
        st.markdown(f"#### 🌱 {d['judul']}")
        st.info(d["definisi"])
        st.markdown("**Contoh:**")
        for c in d["contoh"]:
            st.markdown(f"- {c}")
        st.markdown("**Cara pengolahan:**")
        for p in d["pengolahan"]:
            st.markdown(f"- {p}")

    with col_n:
        d = DESKRIPSI["Non-Organik"]
        st.markdown(f"#### 🚫 {d['judul']}")
        st.warning(d["definisi"])
        st.markdown("**Contoh:**")
        for c in d["contoh"]:
            st.markdown(f"- {c}")
        st.markdown("**Cara pengolahan:**")
        for p in d["pengolahan"]:
            st.markdown(f"- {p}")

    st.divider()
    st.markdown("### Prinsip 3R")
    r1, r2, r3 = st.columns(3)
    with r1:
        st.markdown('<div class="info-card"><b>♻️ Reduce</b><br>Mengurangi penggunaan barang sekali pakai.</div>', unsafe_allow_html=True)
    with r2:
        st.markdown('<div class="info-card"><b>♻️ Reuse</b><br>Menggunakan kembali barang yang masih layak.</div>', unsafe_allow_html=True)
    with r3:
        st.markdown('<div class="info-card"><b>♻️ Recycle</b><br>Mendaur ulang sampah menjadi barang baru.</div>', unsafe_allow_html=True)

# =========================================================
# MENU: ECO TIPS
# =========================================================
elif menu == "💡 Eco Tips":
    st.title("💡 Tips & Data Lingkungan")

    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("### Eco Tips Harian")
        tips = [
            "Kurangi plastik sekali pakai.",
            "Pisahkan sampah di rumah.",
            "Manfaatkan sampah organik menjadi kompos.",
            "Jaga kebersihan lingkungan sekitar."
        ]
        for t in tips:
            st.markdown(f'<div class="info-card">✅ {t}</div>', unsafe_allow_html=True)

    with c2:
        st.markdown("### Data Sampah Indonesia")
        st.markdown("""
        <div class="result-card" style="text-align:center;">
            <div class="conf-score">± 33,4 Juta Ton</div>
            <div style="color:#146c43; font-weight:600;">per Tahun</div>
            <div style="font-size:12px; color:#5c7c6b; margin-top:8px;">Sumber: SIPSN KLHK, 2024</div>
        </div>
        """, unsafe_allow_html=True)

# =========================================================
# MENU: ABOUT
# =========================================================
elif menu == "ℹ️ About":
    st.title("ℹ️ Tentang ECO-SCAN")
    st.write("""
    **ECO-SCAN — Smart Waste Analyzer** adalah aplikasi berbasis kecerdasan buatan
    yang membantu pengguna mengenali jenis sampah (Organik / Non-Organik) dari gambar.

    - Model: **CNN TFLite (RealWaste)**
    - Fitur: Deteksi kamera/upload, statistik, riwayat, edukasi, eco tips
    - Tujuan: Mendukung pemilahan sampah dan gaya hidup ramah lingkungan.
    """)

# =========================================================
# GAMBAR BESAR DI BAWAH (SEMUA HALAMAN SELAIN HOME SUDAH ADA DI HOME)
# =========================================================
if menu != "🏠 Home":
    tampil_gambar_bawah()

# =========================================================
# FOOTER: NAMA KECIL DI BAWAH
# =========================================================
st.markdown('<div class="footer-name">SARAH 2606400</div>', unsafe_allow_html=True)
