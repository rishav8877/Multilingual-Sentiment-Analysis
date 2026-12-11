
import streamlit as st
import joblib
import pandas as pd
import torch

from transformers import AutoTokenizer, AutoModelForSequenceClassification

st.set_page_config(
    page_title="Multilingual Sentiment Analysis",
    page_icon="😊",
    layout="wide"
)

st.title("🌍 Multilingual Sentiment Analysis")
st.write("Analyze Hindi and English customer reviews using Machine Learning and mBERT.")

# Load models
@st.cache_resource
def load_svm():
    model = joblib.load("Models/svm_model.pkl")
    vectorizer = joblib.load("Models/tfidf_vectorizer.pkl")
    return model, vectorizer

@st.cache_resource
def load_mbert():
    path = "Models/mbert_sentiment"
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path)
    model.eval()
    return tokenizer, model

svm_model, vectorizer = load_svm()

# Model selection
st.sidebar.header("Model Selection")
selected_model = st.sidebar.selectbox(
    "Choose a model",
    ["SVM", "mBERT"]
)

review = st.text_area("Enter your Hindi or English review:")

def predict_svm(text):
    vector = vectorizer.transform([text])
    return svm_model.predict(vector)[0]

def predict_mbert(text):
    tokenizer, model = load_mbert()

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=64
    )

    with torch.no_grad():
        outputs = model(**inputs)
        prediction = torch.argmax(outputs.logits, dim=1).item()

    labels = ["Negative", "Neutral", "Positive"]
    return labels[prediction]

if st.button("Analyze Sentiment"):
    if review.strip():
        if selected_model == "SVM":
            result = predict_svm(review)
        else:
            result = predict_mbert(review)

        st.subheader("Sentiment Result")

        if result == "Positive":
            st.success("😊 Positive Sentiment")
        elif result == "Negative":
            st.error("😞 Negative Sentiment")
        else:
            st.info("😐 Neutral Sentiment")
    else:
        st.warning("Please enter a review.")

# Model comparison
st.divider()
st.header("📊 Model Performance Comparison")

results = pd.read_csv("Results/model_accuracy.csv")
st.dataframe(results, use_container_width=True)

st.bar_chart(
    results.set_index("Model")["Accuracy"]
)

# Confusion Matrix
st.divider()
st.header("Confusion Matrix")

st.subheader("SVM")
st.image("Results/confusion_matrix.png")

st.subheader("mBERT")
st.image("Results/mbert_confusion_matrix.png")

# Classification Reports
st.divider()
st.header("Classification Reports")

st.subheader("SVM Report")
svm_report = pd.read_csv("Results/classification_report.csv")
st.dataframe(svm_report, use_container_width=True)

st.subheader("mBERT Report")
mbert_report = pd.read_csv("Results/mbert_classification_report.csv")
st.dataframe(mbert_report, use_container_width=True)

st.success("Project Application Ready!")
