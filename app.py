"""Streamlit app: grade diabetic retinopathy from a fundus photograph."""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

MODEL_PATH = Path(__file__).parent / "final_dr_cnn_B.keras"
CLASS_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]
SIZE = 224


@st.cache_resource(show_spinner="Loading the model...")
def load_models():
    """The saved model is only the trainable head: it expects VGG16 block4_pool features."""
    from tensorflow import keras
    from tensorflow.keras.applications import VGG16

    base = VGG16(weights="imagenet", include_top=False, input_shape=(SIZE, SIZE, 3))
    extractor = keras.Model(base.input, base.get_layer("block4_pool").output)
    head = keras.models.load_model(MODEL_PATH, compile=False)
    return extractor, head


def predict(image):
    """Same preprocessing as the notebook."""
    from tensorflow.keras.applications.vgg16 import preprocess_input

    image.draft("RGB", (SIZE * 2, SIZE * 2))
    resized = image.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
    batch = preprocess_input(np.asarray(resized, dtype="float32")[None])
    extractor, head = load_models()
    features = extractor.predict(batch, verbose=0).astype("float16")
    return head.predict(features, verbose=0)[0]


st.set_page_config(page_title="Diabetic Retinopathy Grading", page_icon="👁️")
st.title("Diabetic Retinopathy Grading")
st.warning("Course project. Not a medical device. Do not use it for diagnosis.")

with st.sidebar:
    st.header("Model")
    st.write("VGG16 transfer learning, block 5 fine-tuned.")
    st.metric("Test accuracy", "73.6%")
    st.metric("Macro F1", "0.55")
    st.metric("Quadratic weighted kappa", "0.73")
    st.caption("Recall is very low for Mild (6%) and limited for Severe (46%).")

if not MODEL_PATH.exists():
    st.error(f"Model file not found. Put {MODEL_PATH.name} next to app.py.")
    st.stop()

uploaded = st.file_uploader("Upload a fundus photograph", type=["jpg", "jpeg", "png"])
if uploaded:
    try:
        image = Image.open(uploaded)
        image.load()
    except Exception:
        st.error("This file could not be read as an image.")
        st.stop()

    st.image(image, width=350)
    uploaded.seek(0)
    with st.spinner("Analysing..."):
        probs = predict(Image.open(uploaded))

    grade = int(np.argmax(probs))
    st.subheader(f"Prediction: grade {grade}, {CLASS_NAMES[grade]}")
    st.write(f"Model probability: {probs[grade]:.1%}")
    chart = pd.DataFrame({"Probability": probs}, index=[f"{i} {n}" for i, n in enumerate(CLASS_NAMES)])
    st.bar_chart(chart)
