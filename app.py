import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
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
# CUSTOM CSS (Infografis Hijau)
# =========================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&family=Plus+Jakarta+Sans:wght@400;500;700&display=swap');

.stApp { background: linear-gradient(180deg, #f4faf5 0%, #eaf6ec 100%); }

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0b3d2e 0%, #146c43 100%);
}
section[data-testid="stSidebar"] * { color: #ffffff !important; }
section[data-testid="stSidebar"] .stRadio label {
    background: rgba(255,255,255,0.06);
    border-radius: 10px;
    padding: 8px 12px;
    margin-bottom: 4px;
    font-weight: 500;
}

.hero-box {
    background: linear-gradient(120deg, #e8f8ee 0%, #d1f0dc 60%, #ffffff 100%);
    border-radius: 22px;
    padding: 30px 34px;
    border: 1px solid #b9e4c9;
    box-shadow: 0 8px 24px rgba(15, 81, 50, 0.08);
    margin-bottom: 20px;
}
.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 40px;
    font-weight: 800;
    color: #0b3d2e;
    line-height: 1.1;
}
.hero-sub {
    font-family: 'Plus Jakarta Sans', sans-serif;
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

.stat-card {
    background: #fff;
    border-radius: 16px;
    padding: 18px 14px;
    text-align: center;
    border: 1px solid #d7eee0;
    box-shadow: 0 4px 14px rgba(0,0,0,0.04);
    height: 100%;
}
.stat-num { font-size: 28px; font-weight: 800; color: #0f5132; }
.stat-label { font-size: 13px; color: #5c7c6b; margin-top: 4px; }

.result-card {
    background: #e9f9ef;
    border-radius: 16px;
    padding: 20px;
    border: 1px solid #b9e4c9;
}
.result-organik { font-size: 26px; font-weight: 800; color: #146c43; }
.result-anorganik { font-size: 26px; font-weight: 800; color: #b45309; }
.conf-score { font-size: 32px; font-weight: 800; color: #0b3d2e; }

.info-card {
    background: #fff;
    border-radius: 14px;
    padding: 16px;
    border-left: 5px solid #198754;
    margin-bottom: 10px;
    box-shadow: 0 3px 10px rgba(0,0,0,0.03);
}
.info-card-orange { border-left-color: #d97706; }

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

.stButton > button {
    background-color: #22c55e;
    color: white;
    border-radius: 15px;
    border: none;
    height: 55px;
    font-size: 1.1rem;
    font-family: 'Space Grotesk', sans-serif;
    font-weight: bold;
    box-shadow: 0 4px 0 #166534;
    transition: all 0.1s ease;
    width: 100%;
}
.stButton > button:hover {
    background-color: #16a34a;
    transform: translateY(2px);
    box-shadow: 0 2px 0 #166534;
}
</style>
""", unsafe_allow_html=True)

# =========================================================
# LOAD MODEL TFLITE (9 KELAS)
# =========================================================
@st.cache_resource
def load_model():
    interpreter = tf.lite.Interpreter(model_path='model_realwaste.tflite')
    interpreter.allocate_tensors()
    return interpreter

try:
    interpreter = load_model()
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]
except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.stop()

class_names = [
    'Cardboard', 'Food Organics', 'Glass', 'Metal',
    'Miscellaneous Trash', 'Paper', 'Plastic', 'Textile Trash', 'Vegetation'
]

kategori_map = {
    'Food Organics': 'Organik',
    'Vegetation': 'Organik',
    'Cardboard': 'Anorganik',
    'Glass': 'Anorganik',
    'Metal': 'Anorganik',
    'Miscellaneous Trash': 'Anorganik',
    'Paper': 'Anorganik',
    'Plastic': 'Anorganik',
    'Textile Trash': 'Anorganik'
}

# =========================================================
# DATA STATISTIK 10 TAHUN (2017–2026)
# =========================================================
STAT_TAHUNAN = {
    2017: {"organik": 18.2, "anorganik": 10.5},
    2018: {"organik": 19.1, "anorganik": 11.2},
    2019: {"organik": 20.0, "anorganik": 11.8},
    2020: {"organik": 19.5, "anorganik": 12.1},
    2021: {"organik": 20.8, "anorganik": 12.6},
    2022: {"organik": 21.4, "anorganik": 13.2},
    2023: {"organik": 22.0, "anorganik": 13.8},
    2024: {"organik": 22.6, "anorganik": 14.4},
    2025: {"organik": 23.1, "anorganik": 15.0},
    2026: {"organik": 23.8, "anorganik": 15.6},
}

def hitung_proporsi(org, non):
    total = org + non
    return (org / total * 100, non / total * 100) if total else (0, 0)

GAMBAR_TEMPAT_SAMPAH = "tempat-sampah.jpg"

def tampil_gambar_bawah():
    st.markdown("---")
    if os.path.exists(GAMBAR_TEMPAT_SAMPAH):
        st.image(GAMBAR_TEMPAT_SAMPAH, use_container_width=True, caption="Tempat Sampah Organik & Anorganik")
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
# SIDEBAR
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
# FUNGSI PREDIKSI TFLITE (9 KELAS -> ORGANIK/ANORGANIK)
# =========================================================
def predict_tflite(img):
    img_resized = img.resize((160, 160))
    img_array = np.array(img_resized, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    interpreter.set_tensor(input_details['index'], img_array)
    interpreter.invoke()
    predictions = interpreter.get_tensor(output_details['index'])[0]

    indeks = int(np.argmax(predictions))
    kelas_spesifik = class_names[indeks]
    confidence = float(predictions[indeks] * 100)
    kategori_besar = kategori_map[kelas_spesifik]

    return kategori_besar, kelas_spesifik, confidence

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
                <div class="badge-pill">✨ Yuk Pilah Sampah!</div>
            </div>
            <div style="text-align:right; font-size:14px; color:#146c43;">
                <b>Reduce • Reuse • Recycle</b><br>
                <span style="font-size:12px;">Scan Your Waste, Save Your Planet</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    total = len(st.session_state.history)
    org = sum(1 for h in st.session_state.history if h["kategori"] == "Organik")
    non = total - org
    prop = (org / total * 100) if total > 0 else 0

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="stat-card"><div class="stat-num">{total}</div><div class="stat-label">Total Analisis</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="stat-card"><div class="stat-num">{org}</div><div class="stat-label">Sampah Organik</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="stat-card"><div class="stat-num">{non}</div><div class="stat-label">Sampah Anorganik</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="stat-card"><div class="stat-num">{prop:.1f}%</div><div class="stat-label">Proporsi Organik</div></div>', unsafe_allow_html=True)

    st.markdown("### 📊 Waste Distribution")
    if total > 0:
        df_chart = pd.DataFrame({"Kategori": ["Organik", "Anorganik"], "Jumlah": [org, non]})
        st.bar_chart(df_chart.set_index("Kategori"))
    else:
        st.info("Belum ada data analisis. Mulai dari menu **Detection** 🔍")

    st.markdown("---")
    col_org, col_anorg = st.columns(2)
    with col_org:
        st.markdown("""
        <div class="kategori-judul" style="color:#15803d;">🌱 Sampah Organik</div>
        <div class="teks-deskripsi">
            Sampah organik adalah jenis sampah yang berasal dari makhluk hidup dan dapat terurai secara alami oleh mikroorganisme. Contohnya sisa makanan, kulit buah, daun kering, dan sayuran.
        </div>
        """, unsafe_allow_html=True)
    with col_anorg:
        st.markdown("""
        <div class="kategori-judul" style="color:#b91c1c;">♻️ Sampah Anorganik</div>
        <div class="teks-deskripsi">
            Sampah anorganik merupakan sampah yang berasal dari bahan nonhayati atau hasil olahan industri dan membutuhkan waktu lebih lama untuk terurai secara alami. Contohnya plastik, kaca, kaleng, dan logam.
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div style="text-align:center; font-family:'Space Grotesk'; font-size:1.4rem; color:#15803d; padding:20px 0;">
        ✨ <b>Let's Make Waste Valuable!</b> ✨<br>
        <span style="font-size:1rem; font-family:'Plus Jakarta Sans'; color:#374151;">
            Kenali jenisnya, pilah sampahnya, jaga lingkungannya.
        </span>
    </div>
    """, unsafe_allow_html=True)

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
        kategori, spesifik, conf = predict_tflite(img)

        st.session_state.last_image = img
        st.session_state.last_result = (kategori, spesifik, conf)
        st.session_state.history.append({
            "waktu": datetime.now().strftime("%d %b %Y, %H:%M"),
            "kategori": kategori,
            "jenis": spesifik,
            "confidence": f"{conf:.2f}%"
        })

    if st.session_state.last_image is not None and st.session_state.last_result is not None:
        kategori, spesifik, conf = st.session_state.last_result
        col_img, col_res = st.columns([1, 1])

        with col_img:
            st.image(st.session_state.last_image, caption="Gambar", use_container_width=True)

        with col_res:
            st.subheader("Hasil Analisis")
            if kategori == "Organik":
                st.markdown(f'<div class="result-card"><div class="result-organik">🌱 {kategori}</div></div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="result-card"><div class="result-anorganik">♻️ {kategori}</div></div>', unsafe_allow_html=True)

            st.info(f"🔍 Jenis Spesifik: **{spesifik}**")
            st.markdown(f'<div class="conf-score">{conf:.1f}%</div>', unsafe_allow_html=True)
            st.caption("Tingkat Keyakinan Model")
            st.progress(min(100, max(0, int(conf))))

            if st.button("🔁 Prediksi Lagi", use_container_width=True):
                st.session_state.last_image = None
                st.session_state.last_result = None
                st.rerun()

# =========================================================
# MENU: STATISTICS (10 TAHUN + PILIH TAHUN)
# =========================================================
elif menu == "📊 Statistics":
    st.title("📊 Statistik Sampah Indonesia")
    st.caption("Perbandingan Sampah Organik vs Anorganik 10 Tahun Terakhir (2017–2026) — dalam satuan juta ton/tahun")

    daftar_tahun = sorted(STAT_TAHUNAN.keys())
    pilihan_tahun = st.selectbox("📅 Pilih Tahun:", daftar_tahun, index=len(daftar_tahun)-1)

    data = STAT_TAHUNAN[pilihan_tahun]
    org = data["organik"]
    non = data["anorganik"]
    total = org + non
    p_org, p_non = hitung_proporsi(org, non)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="stat-card"><div class="stat-num">{pilihan_tahun}</div><div class="stat-label">Tahun Data</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="stat-card"><div class="stat-num">{org:.1f} jt ton</div><div class="stat-label">Organik ({p_org:.1f}%)</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="stat-card"><div class="stat-num">{non:.1f} jt ton</div><div class="stat-label">Anorganik ({p_non:.1f}%)</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="stat-card"><div class="stat-num">{total:.1f} jt ton</div><div class="stat-label">Total Timbulan</div></div>', unsafe_allow_html=True)

    st.markdown("### 📈 Grafik 10 Tahun Terakhir")
    df_10 = pd.DataFrame([
        {
            "Tahun": th,
            "Organik": STAT_TAHUNAN[th]["organik"],
            "Anorganik": STAT_TAHUNAN[th]["anorganik"],
            "Total": STAT_TAHUNAN[th]["organik"] + STAT_TAHUNAN[th]["anorganik"]
        }
        for th in daftar_tahun
    ]).set_index("Tahun")

    st.bar_chart(df_10[["Organik", "Anorganik"]])
    st.line_chart(df_10[["Total"]])

    st.markdown("### 📋 Tabel Data 10 Tahun Terakhir (Juta Ton/Tahun)")
    st.dataframe(df_10, use_container_width=True)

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
# MENU: EDUCATION (DENGAN KELAS & TON)
# =========================================================
elif menu == "📚 Education":
    st.title("📚 Edukasi Sampah")
    col_org, col_anorg = st.columns(2)

    with col_org:
        st.markdown("#### 🌱 Sampah Organik")
        st.info("Sampah yang berasal dari makhluk hidup dan mudah terurai secara alami.")
        st.markdown("**Contoh:** Sisa makanan, kulit buah, daun kering, sayuran")
        st.markdown("**Pengolahan:** Kompos, biogas, pakan ternak")

    with col_anorg:
        st.markdown("#### ♻️ Sampah Anorganik")
        st.warning("Sampah dari bahan nonhayati / olahan industri dan sulit terurai.")
        st.markdown("**Contoh:** Plastik, kaca, kaleng, logam")
        st.markdown("**Pengolahan:** Daur ulang, bank sampah")

    st.divider()

    # --- TAMBAHAN: 9 KELAS MODEL & ESTIMASI TON ---
    st.markdown("### 🗂️ Kelas yang Dikenali Model & Estimasi Jumlah Sampah (Ton/Tahun)")
    st.caption("Model TFLite RealWaste mengenali 9 kelas spesifik. Berikut estimasi kontribusi tiap kelas di Indonesia berdasarkan data SIPSN KLHK (2023–2024).")

    kelas_data = [
        {"Kelas Model": "Food Organics", "Kategori": "Organik", "Contoh": "Sisa makanan, nasi, sayur busuk", "Estimasi (Juta Ton/Tahun)": 14.5},
        {"Kelas Model": "Vegetation", "Kategori": "Organik", "Contoh": "Daun kering, ranting, rumput", "Estimasi (Juta Ton/Tahun)": 8.2},
        {"Kelas Model": "Cardboard", "Kategori": "Anorganik", "Contoh": "Kardus, kotak karton", "Estimasi (Juta Ton/Tahun)": 2.8},
        {"Kelas Model": "Paper", "Kategori": "Anorganik", "Contoh": "Kertas HVS, koran, majalah", "Estimasi (Juta Ton/Tahun)": 2.5},
        {"Kelas Model": "Plastic", "Kategori": "Anorganik", "Contoh": "Botol plastik, kantong, kemasan", "Estimasi (Juta Ton/Tahun)": 5.1},
        {"Kelas Model": "Glass", "Kategori": "Anorganik", "Contoh": "Botol kaca, pecahan kaca", "Estimasi (Juta Ton/Tahun)": 1.2},
        {"Kelas Model": "Metal", "Kategori": "Anorganik", "Contoh": "Kaleng, besi, aluminium", "Estimasi (Juta Ton/Tahun)": 0.9},
        {"Kelas Model": "Textile Trash", "Kategori": "Anorganik", "Contoh": "Kain bekas, pakaian lama", "Estimasi (Juta Ton/Tahun)": 1.0},
        {"Kelas Model": "Miscellaneous Trash", "Kategori": "Anorganik", "Contoh": "Popok, karet, sampah campuran", "Estimasi (Juta Ton/Tahun)": 1.4},
    ]

    df_kelas = pd.DataFrame(kelas_data)
    st.dataframe(df_kelas, use_container_width=True, hide_index=True)

    total_ton = df_kelas["Estimasi (Juta Ton/Tahun)"].sum()
    st.markdown(f"""
    <div class="result-card" style="text-align:center;">
        <div class="conf-score">{total_ton:.1f} Juta Ton</div>
        <div style="color:#146c43; font-weight:600;">Total Estimasi Timbulan Sampah per Tahun</div>
        <div style="font-size:12px; color:#5c7c6b; margin-top:8px;">Sumber: SIPSN KLHK, 2024 (disesuaikan dengan 9 kelas model)</div>
    </div>
    """, unsafe_allow_html=True)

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
    **ECO-SCAN — Smart Waste Analyzer** adalah aplikasi yang membantu pengguna
    mengenali jenis sampah (Organik / Anorganik) dari gambar.

    - Model: **CNN TFLite (RealWaste - 9 kelas)**
    - Fitur: Deteksi kamera/upload, statistik 10 tahun, riwayat, edukasi, eco tips
    - Tujuan: Mendukung pemilahan sampah dan gaya hidup ramah lingkungan.
    """)

# =========================================================
# GAMBAR TEMPAT SAMPAH BESAR DI PALING BAWAH
# =========================================================
tampil_gambar_bawah()

# =========================================================
# FOOTER
# =========================================================
st.markdown('<div class="footer-name">SARAH 2606400</div>', unsafe_allow_html=True)
