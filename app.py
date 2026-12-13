import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os

# --- KONFIGURASI HALAMAN ---
st.set_page_config(page_title="SmartWaste - Yuk Pilah!", page_icon="🌍", layout="wide")

# --- 1. LOAD MODEL & KELAS (WAJIB ADA!) ---
@st.cache_resource
def load_model():
    # Pastikan nama file model sesuai dengan yang ada di GitHub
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

class_names = ['Cardboard', 'Food Organics', 'Glass', 'Metal', 'Miscellaneous Trash', 'Paper', 'Plastic', 'Textile Trash', 'Vegetation']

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

# --- 2. CSS KUSTOM (Hijau Mint & Font Baru) ---
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&family=Plus+Jakarta+Sans:wght@400;500;700&display=swap');

.stApp {
    background: linear-gradient(180deg, #D1FAE5 0%, #ECFEFF 45%, #F8FAFC 100%);
    color: #166534;
}

h1 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: #15803d !important;
    text-align: center;
    font-size: 4rem;
    font-weight: 700;
    margin-bottom: 20px;
}

.ajakan-gede {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2.2rem;
    font-weight: 600;
    color: #15803d;
    text-align: center;
    line-height: 1.3;
    margin-bottom: 20px;
}

.alasan-teks, .teks-deskripsi {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 1.1rem;
    color: #374151;
    line-height: 1.6;
}

.alasan-teks {
    text-align: center;
    margin-bottom: 30px;
}

.teks-deskripsi {
    text-align: justify;
}

.kategori-judul {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.6rem;
    font-weight: 600;
    margin-bottom: 10px;
}

.credit-teks {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 0.9rem;
    color: #6b7280;
    text-align: center;
    margin-top: 50px;
    font-style: italic;
}

.stButton > button {
    background-color: #22c55e;
    color: white;
    border-radius: 15px;
    border: none;
    height: 60px;
    font-size: 1.2rem;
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

# --- 3. TAMPILAN DEPAN ---
st.markdown("<h1>🌍 SmartWaste</h1>", unsafe_allow_html=True)

st.markdown("""
<div class="ajakan-gede">
    Yuk Buang Sampah Sesuai Kategorinya! 🗑️✨
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="alasan-teks">
    <b>Mengapa??</b> Untuk mempermudah proses daur ulang ♻️, mengurangi bau🌫, sarang penyakit 🦠, juga mencegah pencemaran berbahaya lhoo! 🌊<br>
    <b>Yuk mulai dari diri sendiri, kemudian ingatkan orang lain!</b> ❤
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# Tampilan Gambar Tempat Sampah (Dibikin lebih kecil biar rapi)
try:
    col_kiri, col_tengah, col_kanan = st.columns([1, 1, 1]) # Diperkecil porsinya
    with col_tengah:
        st.image("tempat-sampah.jpg", caption="Contoh: Tempat Sampah Organik & Anorganik", use_container_width=True)
except Exception as e:
    st.error(f"Gagal memuat gambar: {e}")

st.markdown("<br>", unsafe_allow_html=True)

# Dua Kolom Deskripsi
col_org, col_anorg = st.columns(2)

with col_org:
    st.markdown("""
    <div class="kategori-judul" style="color: #15803d;">🌱 Sampah Organik</div>
    <div class="teks-deskripsi">
        Sampah organik adalah jenis sampah yang berasal dari makhluk hidup dan dapat terurai secara alami oleh mikroorganisme. Contohnya sisa makanan, kulit buah, daun kering, dan sayuran.
    st.markdown("""
    <div class="kategori-judul" style="color: #b91c1c;">♻️ Sampah Anorganik</div>
    <div class="teks-deskripsi">
        Sampah anorganik merupakan sampah yang berasal dari bahan nonhayati atau hasil olahan industri dan membutuhkan waktu lebih lama untuk terurai secara alami. Contohnya plastik, kaca, kaleng, dan logam. 
    """, unsafe_allow_html=True)

st.markdown("<hr>", unsafe_allow_html=True)

st.markdown("""
<div style="text-align: center; font-family: 'Space Grotesk'; font-size: 1.5rem; color: #15803d; padding-bottom: 20px;">
    ✨ <b>Let's Make Waste Valuable!</b> ✨<br>
    <span style="font-size: 1rem; font-family: 'Plus Jakarta Sans'; color: #374151;">Kenali jenisnya, pilah sampahnya, jaga lingkungannya. Karena sampah yang dikelola dengan tepat bisa menjadi awal dari perubahan besar bagi bumi 🌍 </span>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# --- 4. KODE DETEKSI MODEL ---
st.subheader("📸 Mulai Deteksi Sampah")
sumber = st.radio("Sumber Gambar:", ["Upload", "Kamera"], horizontal=True)
gambar_input = st.file_uploader("Pilih gambar", type=["jpg", "png"]) if sumber == "Upload" else st.camera_input("Ambil foto")

if gambar_input is not None:
    image = Image.open(gambar_input).convert("RGB")
    st.image(image, caption="Gambar yang diupload", use_container_width=True)

    if st.button("🔍 PROSES DETEKSI", use_container_width=True):
        with st.spinner("AI sedang mendeteksi..."):
            # Preprocessing (MobileNetV2 butuh 160x160)
            img = image.resize((160, 160))
            img_array = np.array(img, dtype=np.float32) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            # Prediksi
            interpreter.set_tensor(input_details['index'], img_array)
            interpreter.invoke()
            predictions = interpreter.get_tensor(output_details['index'])[0]
            
            # Ambil hasil
            indeks = int(np.argmax(predictions))
            kelas_spesifik = class_names[indeks]
            confidence = float(predictions[indeks] * 100)
            kategori_besar = kategori_map[kelas_spesifik]

            st.markdown("---")
            st.subheader("📊 Hasil Deteksi")
            
            if kategori_besar == 'Organik':
                st.success(f"🍂 **Kategori: ORGANIK**")
            else:
                st.warning(f"♻️ **Kategori: ANORGANIK**")
            
            st.info(f"🔍 Jenis Spesifik: **{kelas_spesifik}**")
            st.progress(min(100, max(0, int(confidence))))
            st.caption(f"Tingkat Keyakinan Model: {confidence:.2f}%")

# Credit
st.markdown("""
<div class="credit-teks">
    Sarah (2606400)
</div>
""", unsafe_allow_html=True)
