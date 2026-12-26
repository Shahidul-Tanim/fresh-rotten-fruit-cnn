"""Run: streamlit run app.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))
import streamlit as st
import tensorflow as tf
from config import MODEL_PATH, decode

@st.cache_resource
def get_model():
    return tf.keras.models.load_model(MODEL_PATH)

st.title("Fresh or Rotten Fruit?")
st.caption("Works on: apple, banana, orange, grape, guava, jujube, pomegranate, strawberry. "
           "Not a food-safety test.")
if not MODEL_PATH.exists():
    st.error("No trained model found. Run src/train.py first.")
    st.stop()
file = st.file_uploader("Upload a fruit image", type=["jpg", "jpeg", "png", "webp"])
if file:
    st.image(file)
    if st.button("Classify"):
        img = decode(file.getvalue())
        if img is None:
            st.error("This image could not be read.")
        else:
            p = float(get_model().predict(img[None].astype("float32"), verbose=0)[0, 0])
            label, conf = ("Rotten", p) if p >= 0.5 else ("Fresh", 1 - p)
            st.subheader(f"Prediction: {label}")
            st.metric("Model confidence", f"{conf:.1%}")
