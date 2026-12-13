import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# --- KONFIGURASI HALAMAN ---
st.set_page_config(page_title="SmartWaste - Yuk Pilah!", page_icon="🗑️", layout="wide")

# --- CSS KUSTOM (FONT LUCU & TAMPILAN) ---
st.markdown("""
<style>
/* Import Font Lucu dari Google Fonts */
@import url('https://fonts.googleapis.com/css2?family=Fredoka:wght@400;600&family=Nunito:wght@400;700&display=swap');

/* Background Halaman */
.stApp {
    background: linear-gradient(135deg, #f0fdf4 0%, #dcfce7 100%); /* Hijau pastel soft */
    color: #166534;
}

/* Judul Utama */
h1 {
    font-family: 'Fredoka', sans-serif !important;
    color: #15803d !important;
    text-align: center;
    font-size: 3.5rem;
    text-shadow: 2px 2px 0px #bbf7d0;
}

/* Teks Ajakan (Gede & Lucu) */
.ajakan-gede {
    font-family: 'Fredoka', sans-serif;
    font-size: 2.2rem;
    font-weight: 600;
    color: #b91c1c; /* Merah biar ngegas */
    text-align: center;
    line-height: 1.2;
    margin-bottom: 20px;
    text-shadow: 1px 1px 2px rgba(0,0,0,0.1);
}

/* Teks Alasan (Kecil tapi Jelas) */
.alasan-teks {
    font-family: 'Nunito', sans-serif;
    font-size: 1.1rem;
    text-align: center;
    color: #374151;
    background-color: rgba(255, 255, 255, 0.7);
    padding: 15px;
    border-radius: 15px;
    border: 2px dashed #86efac;
    margin-bottom: 30px;
}

/* Teks Credit Sarah */
.credit-teks {
    font-family: 'Nunito', sans-serif;
    font-size: 0.9rem;
    color: #6b7280;
    text-align: center;
    margin-top: 50px;
    font-style: italic;
}

/* Tombol Upload */
.stButton > button {
    background-color: #22c55e;
    color: white;
    border-radius: 20px;
    border: none;
    height: 60px;
    font-size: 1.2rem;
    font-family: 'Fredoka', sans-serif;
    font-weight: bold;
    box-shadow: 0 4px 0 #166534; /* Efek 3D */
    transition: all 0.1s ease;
}

.stButton > button:hover {
    background-color: #16a34a;
    transform: translateY(2px);
    box-shadow: 0 2px 0 #166534;
}
</style>
""", unsafe_allow_html=True)

# --- BAGIAN TAMPILAN DEPAN ---
st.markdown("<h1>🌍 SmartWaste</h1>", unsafe_allow_html=True)

# Teks Ajakan Besar
st.markdown("""
<div class="ajakan-gede">
    Yuk Buang Sampah Sesuai Kategorinya! 🗑️✨
</div>
""", unsafe_allow_html=True)

# Teks Alasan
st.markdown("""
<div class="alasan-teks">
    <b>Mengapa??</b> 🤔<br>
    Untuk mempermudah proses daur ulang ♻️, mengurangi bau dan sarang penyakit 🦠, juga mencegah pencemaran berbahaya lhoo! 🌊<br>
    <b>Mulailah dari diri sendiri, kemudian ingatkan orang lain!</b> 💪
</div>
""", unsafe_allow_html=True)

# Garis Pemisah
st.markdown("---")

# --- KODE DETEKSI MODEL ---
sumber = st.radio("Sumber Gambar:", ["Upload", "Kamera"], horizontal=True)
gambar_input = st.file_uploader("Pilih gambar", type=["jpg", "png"]) if sumber == "Upload" else st.camera_input("Ambil foto")

if gambar_input is not None:
    image = Image.open(gambar_input).convert("RGB")
    st.image(image, caption="Gambar", use_container_width=True)

    if st.button("🔍 PROSES DETEKSI", use_container_width=True):
        with st.spinner("AI sedang mendeteksi..."):
            # Preprocessing
            img = image.resize((160, 160))
            img_array = np.array(img, dtype=np.float32) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            # Prediksi
            interpreter.set_tensor(input_details['index'], img_array)
            interpreter.invoke()
            predictions = interpreter.get_tensor(output_details['index'])[0]
            
            # Ambil hasil tertinggi
            indeks = int(np.argmax(predictions))
            kelas_spesifik = class_names[indeks]
            confidence = float(predictions[indeks] * 100)
            
            # Ambil kategori besarnya
            kategori_besar = kategori_map[kelas_spesifik]

            # Tampilkan Hasil
            st.markdown("---")
            st.subheader("📊 Hasil Deteksi")
            
            # Tampilan Kategori Besar
            if kategori_besar == 'Organik':
                st.success(f"🍂 **Kategori: ORGANIK**")
            else:
                st.warning(f"♻️ **Kategori: ANORGANIK**")
            
            # Tampilan Kelas Spesifik
            st.info(f"🔍 Jenis Spesifik: **{kelas_spesifik}**")
            st.progress(min(100, max(0, int(confidence))))
            st.caption(f"Tingkat Keyakinan Model: {confidence:.2f}%")

# Credit Sarah di paling bawah
st.markdown("""
<div class="credit-teks">
    Sarah (2606400)
</div>
""", unsafe_allow_html=True)
