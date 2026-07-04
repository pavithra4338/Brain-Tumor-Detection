import os
import tensorflow as tf
import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.efficientnet import preprocess_input

# --------------------------------------------
# PAGE CONFIG
# --------------------------------------------

st.set_page_config(
    page_title="Brain Tumor Detection",
    page_icon="🧠",
    layout="wide",
)

with open("style.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    
# --------------------------------------------
# MODEL
# --------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "brain_tumor_model.keras"
)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

# --------------------------------------------
# CLASSES
# --------------------------------------------
class_names = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

display_names = {
    "glioma":"Glioma Tumor",
    "meningioma":"Meningioma Tumor",
    "notumor":"No Tumor Detected",
    "pituitary":"Pituitary Tumor"
}

colors = {
    "glioma":"#D32F2F",
    "meningioma":"#F57C00",
    "notumor":"#2E7D32",
    "pituitary":"#7B1FA2"
}

MAX_UPLOAD_MB = 10
# --------------------------------------------
# HEADER
# --------------------------------------------

st.markdown(
"""
<div class="main-title">

🧠 Brain Tumor Detection System

</div>

<div class="sub-title">

AI-assisted Brain MRI Classification using EfficientNetB0

</div>

""",
unsafe_allow_html=True
)

if model is None:
    st.error(
        "⚠️ Model could not be loaded. Make sure "
        f"`{MODEL_PATH}` exists and is a valid `.keras` file, then restart the app."
    )
    st.stop()
    
st.markdown(
"""
<h3 style="
text-align:center;
color:#123B69;
font-weight:600;
margin-bottom:15px;">
Upload MRI Scan
</h3>
""",
unsafe_allow_html=True
)

col1, col2, col3 = st.columns([1,2,1])

with col2:
    uploaded_file = st.file_uploader(
        "Choose MRI Image",
        type=["png","jpg","jpeg"]
    )

if uploaded_file is None:

    st.markdown(
        """
        <div class="card" style="padding:60px;text-align:center;">
            <h2 style="color:#0B3B60;">
            Upload a Brain MRI Image
            </h2>

            Supported formats: JPG • JPEG • PNG
        </div>
        """,
        unsafe_allow_html=True
    )

    st.stop()
    
img = Image.open(uploaded_file).convert("RGB")

img_resize = img.resize((224,224))

img_array = image.img_to_array(img_resize)

img_array = np.expand_dims(img_array,0)

img_array = preprocess_input(img_array)

with st.spinner("Analyzing MRI..."):

    prediction = model.predict(img_array,verbose=0)

predicted_index = np.argmax(prediction)

predicted_class = class_names[predicted_index]

confidence = float(prediction[0][predicted_index]*100)

st.session_state["prediction"] = prediction
st.session_state["uploaded_image"] = img
st.session_state["predicted_class"] = predicted_class
st.session_state["confidence"] = confidence
st.session_state["img_array"] = img_array

badge_color = colors[predicted_class]

left, center, right = st.columns([1,1.2,1], gap="large")

with left:
    with st.container(key="card_left"):

        st.markdown('<div class="card-title">🛡 Analyze</div>', unsafe_allow_html=True)

        st.markdown(
            """
            <div style="text-align:center;padding-top:35px;">
                <div style="font-size:70px;">🧠</div>

                        Upload an MRI scan and
                    receive an AI-assisted
                    prediction.
            </div>
            """,
            unsafe_allow_html=True
        )

        st.write("")

        if st.button("🔄 New Scan", use_container_width=True):
            st.session_state.clear()
            st.rerun()
    
with center:
    with st.container(key="card_center"):

        st.markdown('<div class="card-title">🖼 MRI Scan</div>', unsafe_allow_html=True)

        st.image(
            img,
            use_container_width=True
        )
    
with right:
    with st.container(key="card_right"):

        st.markdown('<div class="card-title">🤖 Prediction</div>', unsafe_allow_html=True)

        st.markdown(
            f"""
            <div class="badge"
            style="background:{badge_color};">

            {display_names[predicted_class]}

            </div>

           <div class="confidence">

            {confidence:.2f}%

            </div>
            """,
           unsafe_allow_html=True
        )

        st.progress(confidence/100)

        st.success("Analysis completed successfully.")

st.markdown(
"""
<div class="footer">

Brain Tumor Detection System
<br>
TensorFlow • EfficientNetB0 • Streamlit

</div>
""",
unsafe_allow_html=True
)