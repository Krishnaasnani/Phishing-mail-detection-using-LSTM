
import streamlit as st
import pickle
import json
import re
import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

model = load_model("phishing_lstm_model.h5")

with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

with open("config.json") as f:
    config = json.load(f)

max_len = config["max_len"]


def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", " url ", text)
    text = re.sub(r"\S+@\S+", " email ", text)
    text = re.sub(r"[^a-z\s]", "", text)
    return text

def predict_email(text):
    text = clean_text(text)

    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=max_len)

    pred = model.predict(padded)[0][0]

    return pred


st.set_page_config(page_title="Phishing Email Detector", layout="centered")

st.title("📧 PhishNet – Phishing Email Detection using LSTM")
st.write("Detect whether an email is **Phishing** or **Legitimate**")

user_input = st.text_area("✉️ Enter Email Content Here:", height=200)

if st.button("🔍 Analyze Email"):

    if user_input.strip() == "":
        st.warning("Please enter email text.")
    else:
        prob = predict_email(user_input)

        st.subheader("📊 Prediction Result")

        if prob > 0.5:
            st.error(f"⚠️ Phishing Email Detected\n\nConfidence: {prob:.2f}")
        else:
            st.success(f"✅ Legitimate Email\n\nConfidence: {1 - prob:.2f}")

        # Confidence bar
        st.progress(float(prob))

st.markdown("---")
st.caption("Built using LSTM + NLP | Streamlit Deployment")