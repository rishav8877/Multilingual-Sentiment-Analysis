
import os
import copy
import torch
import pandas as pd
import matplotlib.pyplot as plt

from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.optim import AdamW

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Configuration
MODEL_NAME = "bert-base-multilingual-cased"
MAX_LENGTH = 64
BATCH_SIZE = 8
EPOCHS = 5
LEARNING_RATE = 2e-5

os.makedirs("Models/mbert_sentiment", exist_ok=True)
os.makedirs("Results", exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Load dataset
data = pd.read_csv("Dataset/reviews.csv")
data = data.dropna(subset=["text", "sentiment"])

data["text"] = data["text"].astype(str)
data["sentiment"] = data["sentiment"].str.strip().str.title()

label_map = {
    "Negative": 0,
    "Neutral": 1,
    "Positive": 2
}

data = data[data["sentiment"].isin(label_map)]

texts = data["text"].tolist()
labels = [label_map[x] for x in data["sentiment"]]

print("Total Reviews:", len(texts))

# Train, validation and test split
X_temp, X_test, y_temp, y_test = train_test_split(
    texts,
    labels,
    test_size=0.20,
    random_state=42,
    stratify=labels
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp,
    y_temp,
    test_size=0.20,
    random_state=42,
    stratify=y_temp
)

print("Training reviews:", len(X_train))
print("Validation reviews:", len(X_val))
print("Testing reviews:", len(X_test))

# Tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

class ReviewDataset(Dataset):
    def __init__(self, texts, labels):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        item = {
            key: value[index]
            for key, value in self.encodings.items()
        }
        item["labels"] = self.labels[index]
        return item

train_dataset = ReviewDataset(X_train, y_train)
val_dataset = ReviewDataset(X_val, y_val)
test_dataset = ReviewDataset(X_test, y_test)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE
)

# Load model
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=3,
    id2label={
        0: "Negative",
        1: "Neutral",
        2: "Positive"
    },
    label2id=label_map
)

model.to(device)

optimizer = AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

best_val_accuracy = -1
best_model_state = None

# Training
print("\nStarting mBERT Training...")

for epoch in range(EPOCHS):

    model.train()
    total_loss = 0

    for batch in train_loader:

        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        optimizer.zero_grad()

        outputs = model(**batch)
        loss = outputs.loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0
        )

        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(train_loader)

    # Validation
    model.eval()
    val_predictions = []

    with torch.no_grad():
        for batch in val_loader:

            batch = {
                key: value.to(device)
                for key, value in batch.items()
                if key != "labels"
            }

            outputs = model(**batch)
            predictions = torch.argmax(
                outputs.logits, dim=1
            )

            val_predictions.extend(
                predictions.cpu().tolist()
            )

    val_accuracy = accuracy_score(
        y_val, val_predictions
    )

    print(
        f"Epoch {epoch + 1}/{EPOCHS} "
        f"- Loss: {average_loss:.4f} "
        f"- Validation Accuracy: {val_accuracy:.4f}"
    )

    if val_accuracy > best_val_accuracy:
        best_val_accuracy = val_accuracy
        best_model_state = copy.deepcopy(
            model.state_dict()
        )

# Restore best model
if best_model_state is not None:
    model.load_state_dict(best_model_state)

print("\nBest Validation Accuracy:", best_val_accuracy)

# Final test evaluation
print("\nEvaluating mBERT on unseen test data...")

model.eval()
all_predictions = []

with torch.no_grad():
    for batch in test_loader:

        batch = {
            key: value.to(device)
            for key, value in batch.items()
            if key != "labels"
        }

        outputs = model(**batch)

        predictions = torch.argmax(
            outputs.logits, dim=1
        )

        all_predictions.extend(
            predictions.cpu().tolist()
        )

accuracy = accuracy_score(
    y_test, all_predictions
)

print("\nmBERT Test Accuracy:", accuracy)

target_names = [
    "Negative",
    "Neutral",
    "Positive"
]

print("\nClassification Report:")

print(classification_report(
    y_test,
    all_predictions,
    labels=[0, 1, 2],
    target_names=target_names,
    zero_division=0
))

report = classification_report(
    y_test,
    all_predictions,
    labels=[0, 1, 2],
    target_names=target_names,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report).transpose().to_csv(
    "Results/mbert_classification_report.csv"
)

# Confusion Matrix
cm = confusion_matrix(
    y_test,
    all_predictions,
    labels=[0, 1, 2]
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=target_names
)

display.plot(cmap="Blues")
plt.title("mBERT Confusion Matrix")
plt.tight_layout()
plt.savefig("Results/mbert_confusion_matrix.png")
plt.close()

# Save best model
model.save_pretrained("Models/mbert_sentiment")
tokenizer.save_pretrained("Models/mbert_sentiment")

# Update comparison CSV
results_path = "Results/model_accuracy.csv"

if os.path.exists(results_path):
    results = pd.read_csv(results_path)
    results = results[
        results["Model"] != "mBERT"
    ]
else:
    results = pd.DataFrame(
        columns=["Model", "Accuracy"]
    )

new_result = pd.DataFrame({
    "Model": ["mBERT"],
    "Accuracy": [accuracy]
})

results = pd.concat(
    [results, new_result],
    ignore_index=True
)

results.to_csv(results_path, index=False)

# Accuracy comparison graph
plt.figure(figsize=(8, 5))
plt.bar(results["Model"], results["Accuracy"])
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig("Results/accuracy_comparison.png")
plt.close()

print("\nBest mBERT model saved successfully!")
print("All results saved successfully!")
print("\nTraining Completed!")
