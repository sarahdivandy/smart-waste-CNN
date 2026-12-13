import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(page_title="SmartWaste", page_icon="♻️", layout="wide")
st.markdown("""
<style>
.stApp { background: linear-gradient(135deg, #064e3b 0%, #022c22 100%); color: #f8fafc; }
h1, h2, h3 { color: #4ade80 !important; }
.stButton > button { background-color: #10b981; color: white; font-weight: bold; min-height: 60px; font-size: 20px; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    interpreter = tf.lite.Interpreter(model_path='model_sampah.tflite')
    interpreter.allocate_tensors()
    return interpreter

try:
    interpreter = load_model()
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]
except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.stop()

class_names = ['Organik', 'Anorganik']
deskripsi = {
    'Organik': 'Sampah organik berasal dari sisa makhluk hidup dan mudah terurai.',
    'Anorganik': 'Sampah anorganik sulit terurai (plastik, kaleng, kaca).'
}

st.title("♻️ SmartWaste")
st.write("Deteksi sampah Organik dan Anorganik dengan AI.")

sumber = st.radio("Sumber Gambar:", ["Upload", "Kamera"], horizontal=True)
gambar_input = st.file_uploader("Pilih gambar", type=["jpg", "png"]) if sumber == "Upload" else st.camera_input("Ambil foto")

if gambar_input is not None:
    image = Image.open(gambar_input).convert("RGB")
    st.image(image, caption="Gambar", use_container_width=True)

    if st.button("🔍 PROSES DETEKSI", use_container_width=True):
        with st.spinner("AI sedang mendeteksi..."):
            img = image.resize((128, 128))
            img_array = np.array(img, dtype=np.float32) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            interpreter.set_tensor(input_details['index'], img_array)
            interpreter.invoke()
            predictions = interpreter.get_tensor(output_details['index'])[0]
            
            indeks = int(np.argmax(predictions))
            kategori = class_names[indeks]
            confidence = float(predictions[indeks] * 100)

            st.markdown("---")
            st.success(f"✅ Terdeteksi: **Sampah {kategori}** ({confidence:.2f}%)")
            st.info(deskripsi[kategori])
