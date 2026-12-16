import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import pandas as pd
from datetime import datetime
import os
import altair as alt

# =========================================================
# PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="ECO-SCAN | Smart Waste Analyzer",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# CUSTOM CSS (Green Infographic)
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
# LOAD TFLITE MODEL (9 CLASSES)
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
    st.error(f"Failed to load model: {e}")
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
# 10-YEAR STATISTICS DATA (2017–2026) - MILLION TONS
# =========================================================
STAT_TAHUNAN = {
    "2017": {"organik": 18.2, "anorganik": 10.5},
    "2018": {"organik": 19.1, "anorganik": 11.2},
    "2019": {"organik": 20.0, "anorganik": 11.8},
    "2020": {"organik": 19.5, "anorganik": 12.1},
    "2021": {"organik": 20.8, "anorganik": 12.6},
    "2022": {"organik": 21.4, "anorganik": 13.2},
    "2023": {"organik": 22.0, "anorganik": 13.8},
    "2024": {"organik": 22.6, "anorganik": 14.4},
    "2025": {"organik": 23.1, "anorganik": 15.0},
    "2026": {"organik": 23.8, "anorganik": 15.6},
}

def hitung_proporsi(org, non):
    total = org + non
    return (org / total * 100, non / total * 100) if total else (0, 0)

GAMBAR_TEMPAT_SAMPAH = "tempat-sampah.jpg"

def tampil_gambar_bawah():
    st.markdown("---")
    if os.path.exists(GAMBAR_TEMPAT_SAMPAH):
        st.image(GAMBAR_TEMPAT_SAMPAH, use_container_width=True, caption="Organic & Inorganic Waste Bins")
    else:
        st.caption("Waste bin image not found (tempat-sampah.jpg)")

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
        "Navigation",
        ["🏠 Home", "🔍 Detection", "📊 Statistics", "🕒 History", "📚 Education", "💡 Eco Tips", "ℹ️ About", "🎓 Academic Info"],
        label_visibility="collapsed"
    )
    st.divider()
    st.markdown("💚 **Smart Waste Analyzer**")
    st.caption("Model: TFLite RealWaste CNN")

# =========================================================
# TFLITE PREDICTION FUNCTION (9 CLASSES -> ORGANIC/INORGANIC)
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
                <div class="hero-sub">Know your waste, start the change<br>for a better environment.</div>
                <div class="badge-pill">✨ Let's Sort Your Waste!</div>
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
        st.markdown(f'<div class="stat-card"><div class="stat-num">{total}</div><div class="stat-label">Total Analyses</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="stat-card"><div class="stat-num">{org}</div><div class="stat-label">Organic Waste</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="stat-card"><div class="stat-num">{non}</div><div class="stat-label">Inorganic Waste</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="stat-card"><div class="stat-num">{prop:.1f}%</div><div class="stat-label">Organic Proportion</div></div>', unsafe_allow_html=True)

    st.markdown("### 📊 Waste Distribution")
    if total > 0:
        df_chart = pd.DataFrame({"Category": ["Organic", "Inorganic"], "Count": [org, non]})
        st.bar_chart(df_chart.set_index("Category"))
    else:
        st.info("No analysis data yet. Start from the **Detection** menu 🔍")

    st.markdown("---")
    col_org, col_anorg = st.columns(2)
    with col_org:
        st.markdown("""
        <div class="kategori-judul" style="color:#15803d;">🌱 Organic Waste</div>
        <div class="teks-deskripsi">
            Organic waste is waste that comes from living things and can decompose naturally through microorganisms. Examples include food scraps, fruit peels, dry leaves, and vegetables.
        </div>
        """, unsafe_allow_html=True)
    with col_anorg:
        st.markdown("""
        <div class="kategori-judul" style="color:#b91c1c;">♻️ Inorganic Waste</div>
        <div class="teks-deskripsi">
            Inorganic waste comes from non-living materials or industrial processing and takes much longer to decompose naturally. Examples include plastic, glass, cans, and metal.
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div style="text-align:center; font-family:'Space Grotesk'; font-size:1.4rem; color:#15803d; padding:20px 0;">
        ✨ <b>Let's Make Waste Valuable!</b> ✨<br>
        <span style="font-size:1rem; font-family:'Plus Jakarta Sans'; color:#374151;">
            Know the type, sort the waste, protect the environment.
        </span>
    </div>
    """, unsafe_allow_html=True)

# =========================================================
# MENU: DETECTION
# =========================================================
elif menu == "🔍 Detection":
    st.title("🔍 Waste Analysis")
    st.caption("Upload a waste image (PNG, JPG, JPEG) or capture from camera.")

    mode = st.radio("Image source:", ["📷 Camera", "🖼️ Upload"], horizontal=True)
    img_file = None
    if mode == "📷 Camera":
        img_file = st.camera_input("Capture waste image")
    else:
        img_file = st.file_uploader("Upload image", type=["jpg", "jpeg", "png"])

    col1, col2, col3 = st.columns(3)
    with col1:
        predict_btn = st.button("🔍 Predict", use_container_width=True, type="primary")
    with col2:
        reset_btn = st.button("🔄 Reset", use_container_width=True)
    with col3:
        clear_btn = st.button("🗑️ Clear History", use_container_width=True)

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
            "time": datetime.now().strftime("%d %b %Y, %H:%M"),
            "category": kategori,
            "type": spesifik,
            "confidence": f"{conf:.2f}%"
        })

    if st.session_state.last_image is not None and st.session_state.last_result is not None:
        kategori, spesifik, conf = st.session_state.last_result
        col_img, col_res = st.columns([1, 1])

        with col_img:
            st.image(st.session_state.last_image, caption="Image", use_container_width=True)

        with col_res:
            st.subheader("Analysis Result")
            if kategori == "Organik":
                st.markdown(f'<div class="result-card"><div class="result-organik">🌱 Organic</div></div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="result-card"><div class="result-anorganik">♻️ Inorganic</div></div>', unsafe_allow_html=True)

            st.info(f"🔍 Specific Type: **{spesifik}**")
            st.markdown(f'<div class="conf-score">{conf:.1f}%</div>', unsafe_allow_html=True)
            st.caption("Model Confidence Level")
            st.progress(min(100, max(0, int(conf))))

            if st.button("🔁 Predict Again", use_container_width=True):
                st.session_state.last_image = None
                st.session_state.last_result = None
                st.rerun()

# =========================================================
# MENU: STATISTICS
# =========================================================
elif menu == "📊 Statistics":
    st.title("📊 Indonesia Waste Statistics")
    st.caption("Organic vs Inorganic Waste Comparison over the Last 10 Years (2017–2026) — in Million Tons/Year")

    daftar_tahun = sorted(STAT_TAHUNAN.keys())
    pilihan_tahun = st.selectbox("📅 Select Year:", daftar_tahun, index=len(daftar_tahun)-1)

    data = STAT_TAHUNAN[pilihan_tahun]
    org = data["organik"]
    non = data["anorganik"]
    total = org + non
    p_org, p_non = hitung_proporsi(org, non)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="stat-card"><div class="stat-num">{pilihan_tahun}</div><div class="stat-label">Data Year</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="stat-card"><div class="stat-num">{org:.1f} M tons</div><div class="stat-label">Organic ({p_org:.1f}%)</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="stat-card"><div class="stat-num">{non:.1f} M tons</div><div class="stat-label">Inorganic ({p_non:.1f}%)</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="stat-card"><div class="stat-num">{total:.1f} M tons</div><div class="stat-label">Total Generation</div></div>', unsafe_allow_html=True)

    st.markdown("### 📈 10-Year Trend (Million Tons/Year)")

    df_10 = pd.DataFrame([
        {
            "Year": str(th),
            "Organic (Million Tons)": STAT_TAHUNAN[th]["organik"],
            "Inorganic (Million Tons)": STAT_TAHUNAN[th]["anorganik"],
            "Total (Million Tons)": STAT_TAHUNAN[th]["organik"] + STAT_TAHUNAN[th]["anorganik"]
        }
        for th in daftar_tahun
    ])

    df_melt = df_10.melt(
        id_vars="Year",
        value_vars=["Organic (Million Tons)", "Inorganic (Million Tons)"],
        var_name="Category",
        value_name="Amount (Million Tons)"
    )

    chart_bar = alt.Chart(df_melt).mark_bar().encode(
        x=alt.X("Year:N", title="Year"),
        y=alt.Y("Amount (Million Tons):Q", title="Waste Amount (Million Tons)"),
        color=alt.Color("Category:N", title="Category"),
        tooltip=["Year", "Category", "Amount (Million Tons)"]
    ).properties(height=350)

    st.altair_chart(chart_bar, use_container_width=True)

    chart_line = alt.Chart(df_10).mark_line(point=True).encode(
        x=alt.X("Year:N", title="Year"),
        y=alt.Y("Total (Million Tons):Q", title="Total Waste (Million Tons)"),
        tooltip=["Year", "Total (Million Tons)"]
    ).properties(height=350)

    st.altair_chart(chart_line, use_container_width=True)

    st.markdown("### 📋 10-Year Data Table (Million Tons/Year)")
    st.dataframe(df_10.set_index("Year"), use_container_width=True)

# =========================================================
# MENU: HISTORY
# =========================================================
elif menu == "🕒 History":
    st.title("🕒 Analysis History")
    if st.session_state.history:
        df = pd.DataFrame(st.session_state.history[::-1])
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("No detection history yet.")

# =========================================================
# MENU: EDUCATION
# =========================================================
elif menu == "📚 Education":
    st.title("📚 Waste Education")
    col_org, col_anorg = st.columns(2)

    with col_org:
        st.markdown("#### 🌱 Organic Waste")
        st.info("Waste that comes from living things and decomposes easily.")
        st.markdown("""
        **Examples (Model Classes & Estimated Tons):**
        - **Food Organics** (Food scraps, rice, rotten vegetables) — ± 14.5 Million Tons/Year
        - **Vegetation** (Dry leaves, twigs, grass) — ± 8.2 Million Tons/Year
        - Food scraps, fruit peels, dry leaves, vegetables
        """)
        st.markdown("**Processing:** Compost, biogas, animal feed")

    with col_anorg:
        st.markdown("#### ♻️ Inorganic Waste")
        st.warning("Waste from non-living materials / industrial processing that is hard to decompose.")
        st.markdown("""
        **Examples (Model Classes & Estimated Tons):**
        - **Plastic** (Plastic bottles, bags, packaging) — ± 5.1 Million Tons/Year
        - **Cardboard** (Cardboard, carton boxes) — ± 2.8 Million Tons/Year
        - **Paper** (HVS paper, newspapers, magazines) — ± 2.5 Million Tons/Year
        - **Glass** (Glass bottles, broken glass) — ± 1.2 Million Tons/Year
        - **Metal** (Cans, iron, aluminum) — ± 0.9 Million Tons/Year
        - **Textile Trash** (Used cloth, old clothes) — ± 1.0 Million Tons/Year
        - **Miscellaneous Trash** (Diapers, rubber, mixed waste) — ± 1.4 Million Tons/Year
        """)
        st.markdown("**Processing:** Recycling, waste banks")

    st.divider()
    st.markdown("### The 3R Principle")
    r1, r2, r3 = st.columns(3)
    with r1:
        st.markdown('<div class="info-card"><b>♻️ Reduce</b><br>Reduce the use of single-use items.</div>', unsafe_allow_html=True)
    with r2:
        st.markdown('<div class="info-card"><b>♻️ Reuse</b><br>Reuse items that are still usable.</div>', unsafe_allow_html=True)
    with r3:
        st.markdown('<div class="info-card"><b>♻️ Recycle</b><br>Recycle waste into new products.</div>', unsafe_allow_html=True)

# =========================================================
# MENU: ECO TIPS
# =========================================================
elif menu == "💡 Eco Tips":
    st.title("💡 Tips & Environmental Data")
    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("### Daily Eco Tips")
        tips = [
            "Reduce single-use plastic.",
            "Sort waste at home.",
            "Turn organic waste into compost.",
            "Keep the environment clean."
        ]
        for t in tips:
            st.markdown(f'<div class="info-card">✅ {t}</div>', unsafe_allow_html=True)
    with c2:
        st.markdown("### Indonesia Waste Data")
        st.markdown("""
        <div class="result-card" style="text-align:center;">
            <div class="conf-score">± 33.4 Million Tons</div>
            <div style="color:#146c43; font-weight:600;">per Year</div>
            <div style="font-size:12px; color:#5c7c6b; margin-top:8px;">Source: SIPSN KLHK, 2024</div>
        </div>
        """, unsafe_allow_html=True)

# =========================================================
# MENU: ABOUT
# =========================================================
elif menu == "ℹ️ About":
    st.title("ℹ️ About ECO-SCAN")
    st.write("""
    **ECO-SCAN — Smart Waste Analyzer** is an application that helps users
    identify waste types (Organic / Inorganic) from images.

    - Model: **CNN TFLite (RealWaste - 9 classes)**
    - Features: Camera/upload detection, 10-year statistics, history, education, eco tips
    - Purpose: Support waste sorting and an environmentally friendly lifestyle.
    """)

# =========================================================
# MENU: ACADEMIC INFO
# =========================================================
elif menu == "🎓 Academic Info":
    st.title("🎓 Academic Information")

    st.markdown("""
    <div class="hero-box">
        <div style="font-size:16px; font-weight:700; color:#146c43;">🎓 FINAL PROJECT</div>
        <div class="hero-title">Algorithms and<br>Programming</div>
        <div class="hero-sub">ECO-SCAN — Smart Waste Analyzer<br>Organic &amp; Inorganic Waste Classification using CNN TFLite</div>
        <div class="badge-pill">✨ Universitas Pendidikan Indonesia</div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 📋 Project Details")
        st.markdown("""
        <div class="info-card">
            <b>Course</b><br>Algorithms and Programming
        </div>
        <div class="info-card">
            <b>Assignment Type</b><br>Final Project (Project-Based)
        </div>
        <div class="info-card">
            <b>Project Title</b><br>ECO-SCAN: Smart Waste Analyzer — Organic &amp; Inorganic Waste Classification Using CNN TFLite
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("### 👩‍🏫 Lecturers")
        st.markdown("""
        <div class="info-card">
            <b>Dr. Selly Feranie, M.Si.</b><br>Lecturer
        </div>
        <div class="info-card">
            <b>Lathifa Nur Ramadania, M.Sc.</b><br>Lecturer
        </div>
        <div class="info-card info-card-orange">
            <b>Institution</b><br>Universitas Pendidikan Indonesia (UPI)
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### 🧠 Technologies Used")
    t1, t2, t3, t4 = st.columns(4)
    with t1:
        st.markdown('<div class="stat-card"><div class="stat-num">🧠</div><div class="stat-label">CNN TFLite<br>RealWaste (9 Classes)</div></div>', unsafe_allow_html=True)
    with t2:
        st.markdown('<div class="stat-card"><div class="stat-num">🐍</div><div class="stat-label">Python<br>Streamlit</div></div>', unsafe_allow_html=True)
    with t3:
        st.markdown('<div class="stat-card"><div class="stat-num">📊</div><div class="stat-label">Altair<br>Data Visualization</div></div>', unsafe_allow_html=True)
    with t4:
        st.markdown('<div class="stat-card"><div class="stat-num">🖼️</div><div class="stat-label">Pillow &amp;<br>NumPy</div></div>', unsafe_allow_html=True)

    st.divider()

    st.markdown("### 📌 About the Project")
    st.markdown("""
    <div class="result-card">
        <b>ECO-SCAN — Smart Waste Analyzer</b> is a web-based application developed as
        the <b>Final Project for the Algorithms and Programming course</b>.
        This application utilizes a <b>Convolutional Neural Network (CNN)</b> model
        converted to <b>TensorFlow Lite (TFLite)</b> format to classify
        waste images into <b>Organic</b> and <b>Inorganic</b> categories.
        <br><br>
        Key features include:
        <ul>
            <li>Waste detection via camera &amp; image upload</li>
            <li>Classification of 9 specific classes (Food Organics, Plastic, Glass, etc.)</li>
            <li>10-year Indonesia waste generation statistics (2017–2026)</li>
            <li>Analysis history, education, and eco tips</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style="text-align:center; font-family:'Space Grotesk'; font-size:1.1rem; color:#15803d; padding:20px 0;">
        🎓 <b>Universitas Pendidikan Indonesia (UPI)</b><br>
        <span style="font-size:0.95rem; font-family:'Plus Jakarta Sans'; color:#374151;">
            Algorithms and Programming • Final Project
        </span>
    </div>
    """, unsafe_allow_html=True)

# =========================================================
# WASTE BIN IMAGE AT THE BOTTOM
# =========================================================
tampil_gambar_bawah()

# =========================================================
# FOOTER
# =========================================================
st.markdown('<div class="footer-name">SARAH 2606400</div>', unsafe_allow_html=True)
