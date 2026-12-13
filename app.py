import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import base64
import os

# --- KONFIGURASI HALAMAN ---
st.set_page_config(page_title="SmartWaste - Yuk Pilah!", page_icon="🌍", layout="wide")

# --- FUNGSI UNTUK BACKGROUND ---
def get_base64(bin_file):
    try:
        with open(bin_file, 'rb') as f:
            data = f.read()
        return base64.b64encode(data).decode()
    except:
        return None

# Ambil background hutan (pastikan nama file sudah hutan.jpg)
hutan_base64 = get_base64("hutan.jpg")
if hutan_base64:
    bg_style = f'background-image: linear-gradient(rgba(0, 0, 0, 0.6), rgba(0, 0, 0, 0.6)), url("data:image/jpeg;base64,{hutan_base64}");'
else:
    bg_style = 'background-color: #064e3b;'

# --- CSS KUSTOM ---
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fredoka:wght@400;600&family=Nunito:wght@400;700&display=swap');

.stApp {{
    {bg_style}
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
    color: #ffffff;
}}

/* Kartu Konten Utama */
.konten-kartu {{
    background-color: rgba(255, 255, 255, 0.95);
    padding: 40px;
    border-radius: 25px;
    color: #166534;
    box-shadow: 0 15px 35px rgba(0,0,0,0.4);
    margin-top: 30px;
    margin-bottom: 30px;
}}

/* Judul */
h1 {{
    font-family: 'Fredoka', sans-serif !important;
    color: #ffffff !important;
    text-align: center;
    font-size: 4rem;
    text-shadow: 3px 3px 6px rgba(0,0,0,0.8);
    margin-bottom: 10px;
}}

/* Teks Ajakan (Warna Hijau, Full 1 Baris) */
.ajakan-gede {{
    font-family: 'Fredoka', sans-serif;
    font-size: 2.2rem;
    font-weight: 600;
    color: #15803d; /* Warna Hijau */
    text-align: center;
    line-height: 1.2;
    margin-top: 10px;
    margin-bottom: 20px;
}}

/* Teks Paragraf */
.teks-deskripsi {{
    font-family: 'Nunito', sans-serif;
    font-size: 1.1rem;
    color: #374151;
    line-height: 1.6;
    text-align: justify;
}}

/* Judul Kategori */
.kategori-judul {{
    font-family: 'Fredoka', sans-serif;
    font-size: 1.6rem;
    font-weight: 600;
    margin-bottom: 10px;
}}

/* Credit Sarah */
.credit-teks {{
    font-family: 'Nunito', sans-serif;
    font-size: 0.9rem;
    color: #ffffff;
    text-align: center;
    margin-top: 50px;
    text-shadow: 1px 1px 3px black;
    font-weight: bold;
}}

/* Tombol */
.stButton > button {{
    background-color: #22c55e;
    color: white;
    border-radius: 15px;
    border: none;
    height: 60px;
    font-size: 1.2rem;
    font-family: 'Fredoka', sans-serif;
    font-weight: bold;
    box-shadow: 0 4px 0 #166534;
    transition: all 0.1s ease;
    width: 100%;
}}
.stButton > button:hover {{
    background-color: #16a34a;
    transform: translateY(2px);
    box-shadow: 0 2px 0 #166534;
}}
</style>
""", unsafe_allow_html=True)

# --- TAMPILAN DEPAN ---
st.markdown("<h1>🌍 SmartWaste</h1>", unsafe_allow_html=True)

st.markdown('<div class="konten-kartu">', unsafe_allow_html=True)

# Teks Ajakan (Full 1 Baris)
st.markdown("""
<div class="ajakan-gede">
    Yuk Buang Sampah Sesuai Kategorinya! 🗑️✨
</div>
""", unsafe_allow_html=True)

# Teks Alasan
st.markdown("""
<div style="text-align: center; font-family: Nunito; font-size: 1.1rem; color: #374151; margin-bottom: 30px;">
    <b>Mengapa??</b> Untuk mempermudah proses daur ulang ♻️, mengurangi bau dan sarang penyakit 🦠, juga mencegah pencemaran berbahaya lhoo! 🌊 Yuk mulai dari diri sendiri, kemudian ingatkan orang lain! 💪
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# Tampilan Gambar Tempat Sampah (Pakai pengaman try-except)
try:
    col_kiri, col_tengah, col_kanan = st.columns([1, 2, 1])
    with col_tengah:
        st.image("tempat_sampah.jpg", caption="Contoh: Tempat Sampah Organik & Anorganik", use_container_width=True)
except Exception:
    st.info("💡 (Gambar ilustrasi tempat sampah akan tampil di sini)")

st.markdown("<br>", unsafe_allow_html=True)

# Tampilan Dua Kolom Deskripsi
col_org, col_anorg = st.columns(2)

with col_org:
    st.markdown("""
    <div class="kategori-judul" style="color: #15803d;">🌱 Sampah Organik</div>
    <div class="teks-deskripsi">
        Sampah organik adalah jenis sampah yang berasal dari makhluk hidup dan dapat terurai secara alami oleh mikroorganisme. Contohnya sisa makanan, kulit buah, daun kering, dan sayuran. Dengan pengolahan yang tepat, sampah organik dapat diubah menjadi kompos yang bermanfaat bagi lingkungan.
    </div>
    """, unsafe_allow_html=True)

with col_anorg:
    st.markdown("""
    <div class="kategori-judul" style="color: #b91c1c;">♻️ Sampah Anorganik</div>
    <div class="teks-deskripsi">
        Sampah anorganik merupakan sampah yang berasal dari bahan nonhayati atau hasil olahan industri dan membutuhkan waktu lebih lama untuk terurai secara alami. Contohnya plastik, kaca, kaleng, dan logam. Namun, jangan buru-buru membuangnya! Banyak jenis sampah anorganik yang masih bisa didaur ulang menjadi produk baru yang bernilai guna.
    </div>
    """, unsafe_allow_html=True)

st.markdown("<hr>", unsafe_allow_html=True)

# Slogan Penutup
st.markdown("""
<div style="text-align: center; font-family: 'Fredoka'; font-size: 1.5rem; color: #15803d; padding-bottom: 20px;">
    ✨ <b>Let's Make Waste Valuable!</b> ✨<br>
    <span style="font-size: 1rem; font-family: 'Nunito'; color: #374151;">Kenali jenisnya, pilah sampahnya, jaga lingkungannya. Karena sampah yang dikelola dengan tepat bisa menjadi awal dari perubahan besar bagi bumi.</span>
</div>
""", unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)

st.markdown("---")

# --- KODE DETEKSI MODEL (BAGIAN BAWAH) ---
st.subheader("📸 Mulai Deteksi Sampah")
sumber = st.radio("Sumber Gambar:", ["Upload", "Kamera"], horizontal=True)
gambar_input = st.file_uploader("Pilih gambar", type=["jpg", "png"]) if sumber == "Upload" else st.camera_input("Ambil foto")

if gambar_input is not None:
    image = Image.open(gambar_input).convert("RGB")
    st.image(image, caption="Gambar", use_container_width=True)

    if st.button("🔍 PROSES DETEKSI", use_container_width=True):
        with st.spinner("AI sedang mendeteksi..."):
            img = image.resize((160, 160))
            img_array = np.array(img, dtype=np.float32) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            interpreter.set_tensor(input_details['index'], img_array)
            interpreter.invoke()
            predictions = interpreter.get_tensor(output_details['index'])[0]
            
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

# Credit Sarah
st.markdown("""
<div class="credit-teks">
    Sarah (2606400)
</div>
""", unsafe_allow_html=True)
