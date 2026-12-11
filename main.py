
import pandas as pd
import matplotlib.pyplot as plt
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

os.makedirs("Models", exist_ok=True)
os.makedirs("Results", exist_ok=True)

# Load dataset
data = pd.read_csv("Dataset/reviews.csv")

print("Dataset Loaded Successfully!")
print(data.head())

data = data.dropna()

X = data["text"]
y = data["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Text processing
vectorizer = FeatureUnion([
    ("word_tfidf", TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        sublinear_tf=True
    )),
    ("char_tfidf", TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        sublinear_tf=True
    ))
])

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Logistic Regression
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train_tfidf, y_train)

lr_predictions = lr_model.predict(X_test_tfidf)
lr_accuracy = accuracy_score(y_test, lr_predictions)

# SVM
svm_model = LinearSVC()
svm_model.fit(X_train_tfidf, y_train)

svm_predictions = svm_model.predict(X_test_tfidf)
svm_accuracy = accuracy_score(y_test, svm_predictions)

print("\nLogistic Regression Accuracy:", lr_accuracy)
print("SVM Accuracy:", svm_accuracy)

# Classification Report
print("\nClassification Report:")
report = classification_report(
    y_test, svm_predictions, zero_division=0
)
print(report)

# Save classification report
report_dict = classification_report(
    y_test,
    svm_predictions,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report_dict).transpose().to_csv(
    "Results/classification_report.csv"
)

# Confusion Matrix
cm = confusion_matrix(
    y_test,
    svm_predictions,
    labels=svm_model.classes_
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=svm_model.classes_
)

display.plot(cmap="Blues")
plt.title("SVM Confusion Matrix")
plt.tight_layout()
plt.savefig("Results/confusion_matrix.png")
plt.close()

# Save models
joblib.dump(lr_model, "Models/logistic_regression.pkl")
joblib.dump(svm_model, "Models/svm_model.pkl")
joblib.dump(vectorizer, "Models/tfidf_vectorizer.pkl")

# Save accuracy results
results = pd.DataFrame({
    "Model": ["Logistic Regression", "SVM"],
    "Accuracy": [lr_accuracy, svm_accuracy]
})

# Preserve existing mBERT accuracy
if os.path.exists("Results/model_accuracy.csv"):
    old_results = pd.read_csv("Results/model_accuracy.csv")
    mbert_result = old_results[
        old_results["Model"] == "mBERT"
    ]

    if not mbert_result.empty:
        results = pd.concat(
            [results, mbert_result],
            ignore_index=True
        )

results.to_csv("Results/model_accuracy.csv", index=False)

# Accuracy graph
plt.figure(figsize=(8, 5))
plt.bar(results["Model"], results["Accuracy"])
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig("Results/accuracy_comparison.png")
plt.close()

print("\nConfusion Matrix saved successfully!")
print("Classification Report saved successfully!")
print("\nProject Training Completed Successfully!")
