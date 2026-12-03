import os
import re
import json
import pickle

import numpy as np
import pandas as pd
import streamlit as st

import nltk
import emoji
import contractions
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

SAVED_DIR = "saved_models"

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english")) - {"not", "no", "nor", "never"}


# same cleaning function used in the notebook (for RNN / LSTM)
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = emoji.demojize(text, delimiters=(" ", " "))
    text = contractions.fix(text)
    text = text.replace("#", "")
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in stop_words]
    return " ".join(tokens)


# same light cleaning used for BERT in the notebook
def light_clean(text):
    text = re.sub(r"http\S+|www\.\S+", "", str(text))
    text = re.sub(r"@\w+", "", text)
    return re.sub(r"\s+", " ", text).strip()


@st.cache_resource
def load_label_encoder():
    with open(os.path.join(SAVED_DIR, "label_encoder.pkl"), "rb") as f:
        return pickle.load(f)


@st.cache_resource
def load_keras_stuff(model_file):
    from tensorflow.keras.models import load_model

    model = load_model(os.path.join(SAVED_DIR, model_file))
    with open(os.path.join(SAVED_DIR, "keras_tokenizer.pkl"), "rb") as f:
        tokenizer = pickle.load(f)
    with open(os.path.join(SAVED_DIR, "sequence_config.json")) as f:
        max_len = json.load(f)["max_len"]
    return model, tokenizer, max_len


@st.cache_resource
def load_bert():
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    path = os.path.join(SAVED_DIR, "bert_sentiment_model")
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path)
    model.eval()
    return tokenizer, model


def predict_keras(text, model_file):
    from tensorflow.keras.preprocessing.sequence import pad_sequences

    model, tokenizer, max_len = load_keras_stuff(model_file)
    cleaned = clean_text(text)
    seq = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(seq, maxlen=max_len, padding="post", truncating="post")
    return model.predict(padded, verbose=0)[0]


def predict_bert(text):
    import torch

    tokenizer, model = load_bert()
    inputs = tokenizer(light_clean(text), return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        logits = model(**inputs).logits
    return torch.softmax(logits, dim=-1)[0].numpy()


# ---------------- page ----------------
st.set_page_config(page_title="COVID-19 Tweet Sentiment", page_icon="💬")
st.title("COVID-19 Tweet Sentiment Analysis")
st.write("Type a tweet, choose a model and press Predict.")

model_choice = st.selectbox("Choose a model", ["LSTM", "RNN", "DistilBERT"])
user_text = st.text_area("Enter a tweet or any text", height=130)

if st.button("Predict"):
    if not user_text.strip():
        st.warning("Please write some text first.")
    else:
        try:
            le = load_label_encoder()

            if model_choice == "LSTM":
                probs = predict_keras(user_text, "lstm_model.keras")
            elif model_choice == "RNN":
                probs = predict_keras(user_text, "rnn_model.keras")
            else:
                probs = predict_bert(user_text)

            best = int(np.argmax(probs))
            label = le.classes_[best]

            st.subheader(f"Prediction: {label}")
            st.write(f"Confidence: **{probs[best] * 100:.2f}%**")

            prob_df = pd.DataFrame({"Class": le.classes_, "Probability": probs}).set_index("Class")
            st.bar_chart(prob_df)
            st.dataframe(prob_df.style.format("{:.4f}"))

        except FileNotFoundError:
            st.error("Saved model files not found. Run the notebook first so the 'saved_models' folder is created.")
