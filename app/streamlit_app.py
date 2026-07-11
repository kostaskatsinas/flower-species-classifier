"""Streamlit app: upload a flower photo, get top-k predictions."""

import json

import pandas as pd
import streamlit as st
from PIL import Image

from flower_classifier.data import get_class_names
from flower_classifier.model import load_checkpoint, resolve_checkpoint
from flower_classifier.predict import predict_topk

CHECKPOINT = resolve_checkpoint()

st.set_page_config(page_title="Flower Classifier", page_icon="🌸")


@st.cache_resource
def load_artifacts(checkpoint_path: str):
    model, meta = load_checkpoint(checkpoint_path)
    return model, meta, get_class_names()


st.title("🌸 Flower Classifier")
st.caption("Transfer learning on Oxford Flowers-102 — upload a photo to identify the species.")

if CHECKPOINT is None:
    st.warning("No trained model found — train one first, then refresh this page.")
    st.code("docker compose up --build", language="bash")
    st.text("or, outside Docker:")
    st.code("python -m flower_classifier.train", language="bash")
    st.stop()

model, meta, class_names = load_artifacts(str(CHECKPOINT))
METRICS = CHECKPOINT.parent / "metrics.json"

with st.sidebar:
    st.header("Model card")
    st.markdown(
        f"- **Architecture:** `{meta.get('arch', 'unknown')}`\n"
        f"- **Validation accuracy:** {meta.get('val_accuracy', float('nan')):.1%}\n"
        f"- **Epochs:** {meta.get('epochs', '?')}\n"
        f"- **Trained:** {meta.get('trained_at', 'unknown')}\n"
        f"- **PyTorch:** {meta.get('torch_version', 'unknown')}"
    )
    top_k = st.slider("Top-k predictions", min_value=1, max_value=10, value=5)
    if METRICS.exists():
        metrics = json.loads(METRICS.read_text())
        with st.expander("Training history"):
            frame = pd.DataFrame(metrics["history"]).set_index("epoch")
            st.line_chart(frame[["train_loss", "val_loss"]])
            st.line_chart(frame[["val_accuracy"]])
            if metrics.get("test_accuracy") is not None:
                st.markdown(f"**Test accuracy:** {metrics['test_accuracy']:.1%}")

uploaded = st.file_uploader("Upload a flower image", type=["jpg", "jpeg", "png"])
if uploaded is None:
    st.info("Choose a .jpg or .png image of a flower to classify.")
    st.stop()

image = Image.open(uploaded)
results = predict_topk(model, image, class_names, k=top_k)
best_name, best_prob = results[0]

left, right = st.columns(2)
with left:
    st.image(image, use_container_width=True)
with right:
    st.subheader(f"{best_name.title()} — {best_prob:.1%}")
    chart = pd.DataFrame(
        {"probability": [prob for _, prob in results]},
        index=[name for name, _ in results],
    )
    st.bar_chart(chart, horizontal=True)
