
import streamlit as st
import pandas as pd
import joblib
import os

# Project directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "Results")
MODELS_DIR = os.path.join(BASE_DIR, "Models")
DATASET_DIR = os.path.join(BASE_DIR, "Dataset")

st.set_page_config(
    page_title="Multilingual Sentiment Analysis",
    page_icon="😊",
    layout="wide"
)

# ---------- CUSTOM HEADER ----------
st.title("😊 Multilingual Sentiment Analysis")
st.caption(
    "Customer Feedback Analysis using Classical Machine Learning "
    "and Transformer-Based Models"
)

st.markdown("---")

# ---------- LOAD SVM ----------
@st.cache_resource
def load_svm():
    model = joblib.load(os.path.join(MODELS_DIR, "svm_model.pkl"))
    vectorizer = joblib.load(os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl"))
    return model, vectorizer

# ---------- LOAD CSV ----------
@st.cache_data
def load_csv(filename):
    path = os.path.join(RESULTS_DIR, filename)
    if os.path.exists(path):
        return pd.read_csv(path)
    return None

try:
    svm_model, vectorizer = load_svm()
    st.success("SVM Model Loaded Successfully")
except Exception as e:
    st.error(f"Unable to load SVM model: {e}")
    st.stop()

accuracy_df = load_csv("model_accuracy.csv")
svm_report = load_csv("classification_report.csv")
mbert_report = load_csv("mbert_classification_report.csv")

# ---------- SIDEBAR ----------
st.sidebar.title("Project Navigation")
page = st.sidebar.radio(
    "Select Section",
    [
        "Home",
        "Sentiment Prediction",
        "Model Comparison",
        "Confusion Matrices",
        "Classification Reports",
        "Dataset Analysis"
    ]
)

st.sidebar.markdown("---")
st.sidebar.info("Current prediction model: SVM")

# ---------- HOME ----------
if page == "Home":

    st.header("Project Overview")

    st.write(
        "This project analyzes multilingual customer feedback "
        "and classifies reviews into Positive, Negative and Neutral "
        "sentiments."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Models Developed", "3")
    col2.metric("Sentiment Classes", "3")
    col3.metric("Languages", "Hindi & English")

    st.subheader("Machine Learning Models")

    st.markdown("""
    - Logistic Regression
    - Support Vector Machine (SVM)
    - Multilingual BERT (mBERT)
    """)

    st.subheader("Project Objectives")

    st.markdown("""
    - Analyze Hindi and English customer reviews.
    - Classify customer feedback into three sentiments.
    - Compare classical ML and transformer-based approaches.
    - Evaluate model performance using accuracy and classification reports.
    """)

# ---------- PREDICTION ----------
elif page == "Sentiment Prediction":

    st.header("Sentiment Prediction")

    st.write("Enter a Hindi or English customer review below.")

    review = st.text_area(
        "Customer Review",
        placeholder="Example: This product is very good..."
    )

    if st.button("Analyze Sentiment", type="primary"):

        if review.strip():

            try:
                vector = vectorizer.transform([review])
                result = svm_model.predict(vector)[0]

                st.subheader("Prediction Result")

                if result == "Positive":
                    st.success("😊 Positive Sentiment")

                elif result == "Negative":
                    st.error("😞 Negative Sentiment")

                else:
                    st.info("😐 Neutral Sentiment")

            except Exception as e:
                st.error(f"Prediction error: {e}")

        else:
            st.warning("Please enter a review.")

# ---------- MODEL COMPARISON ----------
elif page == "Model Comparison":

    st.header("Model Accuracy Comparison")

    if accuracy_df is not None:

        accuracy_df["Accuracy (%)"] = (
            accuracy_df["Accuracy"] * 100
        )

        st.dataframe(
            accuracy_df[["Model", "Accuracy (%)"]]
            .style.format({"Accuracy (%)": "{:.2f}%"}),
            use_container_width=True
        )

        st.subheader("Accuracy Comparison Graph")

        chart_data = accuracy_df.set_index("Model")[
            "Accuracy (%)"
        ]

        st.bar_chart(chart_data)

        st.caption(
            "Note: The models were evaluated using different test "
            "split sizes. Interpret the comparison accordingly."
        )

    else:
        st.warning("Model accuracy file not found.")

# ---------- CONFUSION MATRICES ----------
elif page == "Confusion Matrices":

    st.header("Confusion Matrix Analysis")

    svm_image = os.path.join(
        RESULTS_DIR, "confusion_matrix.png"
    )

    mbert_image = os.path.join(
        RESULTS_DIR, "mbert_confusion_matrix.png"
    )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("SVM Confusion Matrix")

        if os.path.exists(svm_image):
            st.image(svm_image, use_container_width=True)
        else:
            st.warning("SVM confusion matrix not found.")

    with col2:
        st.subheader("mBERT Confusion Matrix")

        if os.path.exists(mbert_image):
            st.image(mbert_image, use_container_width=True)
        else:
            st.warning("mBERT confusion matrix not found.")

# ---------- CLASSIFICATION REPORTS ----------
elif page == "Classification Reports":

    st.header("Classification Reports")

    st.subheader("SVM Classification Report")

    if svm_report is not None:
        st.dataframe(svm_report, use_container_width=True)
    else:
        st.warning("SVM report not found.")

    st.markdown("---")

    st.subheader("mBERT Classification Report")

    if mbert_report is not None:
        st.dataframe(mbert_report, use_container_width=True)
    else:
        st.warning("mBERT report not found.")

# ---------- DATASET ANALYSIS ----------
elif page == "Dataset Analysis":

    st.header("Dataset Analysis")

    dataset_path = os.path.join(
        DATASET_DIR, "reviews.csv"
    )

    if os.path.exists(dataset_path):

        data = pd.read_csv(dataset_path)

        st.metric("Total Reviews", len(data))

        if "sentiment" in data.columns:

            counts = data["sentiment"].value_counts()

            st.subheader("Sentiment Distribution")

            st.bar_chart(counts)

            st.dataframe(
                counts.rename_axis("Sentiment")
                .reset_index(name="Review Count"),
                use_container_width=True
            )

        else:
            st.warning("Sentiment column not found.")

    else:
        st.warning("Dataset file not found.")

# ---------- FOOTER ----------
st.markdown("---")
st.caption(
    "Multilingual Sentiment Analysis | MCA Minor Project"
)
