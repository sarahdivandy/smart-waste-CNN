import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(page_title="SmartWaste - Deteksi Sampah", page_icon="♻️", layout="wide")

st.markdown("""
<style>
.stApp { background: linear-gradient(135deg, #064e3b 0%, #022c22 100%); color: #f8fafc; }
h1, h2, h3 { color: #4ade80 !important; }
.stButton > button { background-color: #10b981; color: white; font-weight: bold; min-height: 60px; font-size: 20px; }
</style>
""", unsafe_allow_html=True)

# Daftar 9 Kelas Spesifik
class_names = ['Cardboard', 'Food Organics', 'Glass', 'Metal', 'Miscellaneous Trash', 'Paper', 'Plastic', 'Textile Trash', 'Vegetation']

# Pemetaan Kelas Spesifik ke Kategori Besar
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

# Warna untuk tampilan
warna_kategori = {
    'Organik': 'success', # Hijau
    'Anorganik': 'warning' # Kuning
}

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

st.title("♻️ SmartWaste")
st.write("Deteksi 9 jenis sampah dan kategorinya (Organik / Anorganik) dengan AI.")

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
