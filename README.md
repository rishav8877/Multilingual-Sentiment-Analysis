# Multilingual Sentiment Analysis of Customer Feedback

## Project Overview

This project focuses on analyzing customer feedback in multiple languages and classifying it into three sentiment categories:

- Positive
- Negative
- Neutral

The project uses Classical Machine Learning algorithms and a multilingual Transformer-based model to perform sentiment classification.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- NLTK
- Matplotlib
- PyTorch
- Hugging Face Transformers
- Streamlit

## Machine Learning Models

The following models are implemented:

1. Logistic Regression
2. Support Vector Machine (SVM)
3. Multilingual BERT (mBERT)

## Model Performance

| Model | Accuracy |
|---|---:|
| Logistic Regression | 75.31% |
| SVM | 81.48% |
| mBERT | 95.38% |

*Note: Classical ML and mBERT were evaluated using different test splits. Therefore, these results are indicative and not a strictly controlled direct comparison.*

## Project Features

- Multilingual customer feedback analysis.
- Positive, Negative and Neutral sentiment classification.
- TF-IDF-based text feature extraction.
- Classical Machine Learning models.
- Fine-tuned multilingual BERT model.
- Interactive Streamlit web application.
- Model performance comparison and visualizations.

## Project Structure

```text
Multilingual_Sentiment_Analysis/
│
├── App/
│   └── app.py
│
├── Dataset/
│   ├── reviews.csv
│   ├── add_reviews.py
│   └── balance_dataset.py
│
├── Models/
│   ├── logistic_regression.pkl
│   ├── svm_model.pkl
│   └── tfidf_vectorizer.pkl
│
├── Results/
│   ├── accuracy_comparison.png
│   ├── confusion_matrix.png
│   ├── classification_report.csv
│   ├── mbert_classification_report.csv
│   ├── mbert_confusion_matrix.png
│   └── model_accuracy.csv
│
├── main.py
├── train_mbert.py
├── requirements.txt
└── README.md
```

## Dataset

The project uses a balanced dataset containing 324 customer reviews:

- Positive: 108
- Negative: 108
- Neutral: 108

The dataset includes English and Hindi customer feedback examples.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/rishav8877/Multilingual-Sentiment-Analysis.git
```

### 2. Open the project directory

```bash
cd Multilingual-Sentiment-Analysis
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment (Windows)

```powershell
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

## Run Classical Machine Learning Models

```bash
python main.py
```

## Train the mBERT Model

```bash
python train_mbert.py
```

The fine-tuned mBERT model files are not included in this GitHub repository because of their large size. Run the training script to generate the model locally.

## Run the Streamlit Application

```bash
streamlit run App/app.py
```

The application allows users to enter customer feedback and view the predicted sentiment.

## Future Improvements

- Improve dataset size and diversity.
- Evaluate all models on a common test split.
- Improve sentiment prediction for different languages.
- Explore additional multilingual Transformer models.
- Deploy the application online.

## Author

**Rishav Kumar**

MCA Student

Indian Institute of Technology (IIT) Patna

## Project Type

Minor Academic Project – MCA Semester III