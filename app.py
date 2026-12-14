import streamlit as st
from PIL import Image
import numpy as np
import tensorflow as tf
import pandas as pd
from datetime import datetime

st.set_page_config(page_title="Deteksi Sampah", page_icon="🗑️", layout="centered")

# ===== LOAD MODEL TFLITE =====
@st.cache_resource
def load_tflite_model():
    interpreter = tf.lite.Interpreter(model_path="model_realwaste.tflite")
    interpreter.allocate_tensors()
    return interpreter

interpreter = load_tflite_model()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Ambil ukuran input otomatis dari model (misal 224x224)
INPUT_SHAPE = input_details[0]['shape']
IMG_HEIGHT = INPUT_SHAPE[1]
IMG_WIDTH = INPUT_SHAPE[2]

# ===== DESKRIPSI SAMPAH =====
DESKRIPSI = {
    "Organik": {
        "emoji": "🌱",
        "judul": "Sampah Organik",
        "definisi": "Sampah yang berasal dari makhluk hidup (tumbuhan/hewan) dan mudah terurai secara alami oleh mikroorganisme.",
        "contoh": ["Sisa makanan", "Daun & ranting", "Kulit buah", "Sayuran busuk", "Kertas (terurai)", "Sisa dapur"],
        "pengolahan": ["Dijadikan kompos", "Biogas", "Pakan ternak", "Eco-enzyme"],
    },
    "Non-Organik": {
        "emoji": "🚫",
        "judul": "Sampah Non-Organik",
        "definisi": "Sampah yang berasal dari bahan sintetis/olahan manusia dan sulit terurai secara alami, butuh waktu puluhan hingga ratusan tahun.",
        "contoh": ["Plastik", "Kaleng & logam", "Kaca", "Styrofoam", "Baterai", "Karet"],
        "pengolahan": ["Daur ulang", "Bank sampah", "Insinerasi (terkontrol)", "Reduce & Reuse"],
    }
}

# ===== SESSION STATE =====
if "history" not in st.session_state:
    st.session_state.history = []
if "last_image" not in st.session_state:
    st.session_state.last_image = None
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "show_info" not in st.session_state:
    st.session_state.show_info = False

st.title("🗑️ Deteksi Sampah Organik / Non-Organik")

# ===== SUMBER GAMBAR =====
mode = st.radio("Sumber gambar:", ["📷 Kamera", "🖼️ Upload"], horizontal=True)

img_file = None
if mode == "📷 Kamera":
    img_file = st.camera_input("Ambil gambar sampah")
else:
    img_file = st.file_uploader("Upload gambar", type=["jpg", "jpeg", "png"])

# ===== TOMBOL AKSI =====
col1, col2, col3 = st.columns(3)
with col1:
    predict_btn = st.button("🔍 Prediksi", use_container_width=True, type="primary")
with col2:
    reset_btn = st.button("🔄 Reset", use_container_width=True)
with col3:
    clear_btn = st.button("🗑️ Hapus History", use_container_width=True)

info_btn = st.button("📖 Kenali Jenis Sampah", use_container_width=True)

if reset_btn:
    st.session_state.last_image = None
    st.session_state.last_result = None
    st.session_state.show_info = False
    st.rerun()

if clear_btn:
    st.session_state.history = []
    st.rerun()

if info_btn:
    st.session_state.show_info = not st.session_state.show_info
    st.rerun()

# ===== FUNGSI PREDIKSI TFLITE =====
def predict_tflite(img):
    img_resized = img.resize((IMG_WIDTH, IMG_HEIGHT))
    arr = np.array(img_resized, dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0)

    interpreter.set_tensor(input_details[0]['index'], arr)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])

    # Jika output bentuknya (1,1) -> sigmoid biner
    pred = float(output[0][0])
    label = "Non-Organik" if pred > 0.5 else "Organik"
    conf = pred if pred > 0.5 else 1 - pred
    return label, conf

# ===== JALANKAN PREDIKSI =====
if img_file is not None and predict_btn:
    img = Image.open(img_file).convert("RGB")
    label, conf = predict_tflite(img)

    st.session_state.last_image = img
    st.session_state.last_result = (label, conf)
    st.session_state.history.append({
        "waktu": datetime.now().strftime("%H:%M:%S"),
        "hasil": label,
        "confidence": f"{conf*100:.1f}%"
    })

# ===== TAMPILKAN HASIL =====
if st.session_state.last_image is not None and st.session_state.last_result is not None:
    label, conf = st.session_state.last_result
    col_img, col_res = st.columns([1, 1])

    with col_img:
        st.image(st.session_state.last_image, caption="Gambar", use_container_width=True)

    with col_res:
        st.subheader("Hasil Deteksi")
        if label == "Organik":
            st.success(f"### 🌱 {label}")
        else:
            st.error(f"### 🚫 {label}")
        st.metric("Confidence", f"{conf*100:.1f}%")
        st.progress(float(conf))

        if st.button("🔁 Prediksi Lagi", use_container_width=True):
            st.session_state.last_image = None
            st.session_state.last_result = None
            st.rerun()

# ===== PANEL KENALI JENIS SAMPAH =====
if st.session_state.show_info:
    st.divider()
    st.subheader("📖 Kenali Jenis Sampah")

    if st.session_state.last_result is not None:
        label_hasil = st.session_state.last_result[0]
        d = DESKRIPSI[label_hasil]
        st.markdown(f"### {d['emoji']} {d['judul']} (sesuai hasil deteksi)")
        st.write(f"**Definisi:** {d['definisi']}")
        st.write("**Contoh:**")
        for c in d["contoh"]:
            st.markdown(f"- {c}")
        st.write("**Cara pengolahan:**")
        for p in d["pengolahan"]:
            st.markdown(f"- {p}")
        st.divider()

    col_o, col_n = st.columns(2)
    with col_o:
        d = DESKRIPSI["Organik"]
        st.markdown(f"### {d['emoji']} {d['judul']}")
        st.info(d["definisi"])
        st.markdown("**Contoh:**")
        for c in d["contoh"]:
            st.markdown(f"- {c}")
        st.markdown("**Cara pengolahan:**")
        for p in d["pengolahan"]:
            st.markdown(f"- {p}")

    with col_n:
        d = DESKRIPSI["Non-Organik"]
        st.markdown(f"### {d['emoji']} {d['judul']}")
        st.warning(d["definisi"])
        st.markdown("**Contoh:**")
        for c in d["contoh"]:
            st.markdown(f"- {c}")
        st.markdown("**Cara pengolahan:**")
        for p in d["pengolahan"]:
            st.markdown(f"- {p}")

# ===== HISTORY =====
if st.session_state.history:
    st.divider()
    st.subheader("📜 Riwayat Deteksi")
    df = pd.DataFrame(st.session_state.history[::-1])
    st.dataframe(df, use_container_width=True, hide_index=True)
