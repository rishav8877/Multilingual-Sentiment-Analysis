
import pandas as pd

path = "Dataset/reviews.csv"
df = pd.read_csv(path)

new_data = [
    ("The product is extremely disappointing", "Negative"),
    ("This is an outstanding and amazing product", "Positive"),
    ("I am delighted with this wonderful product", "Positive")
]

new_df = pd.DataFrame(new_data, columns=["text", "sentiment"])

existing = set(df["text"].astype(str).str.strip().str.casefold())

new_df = new_df[
    ~new_df["text"].str.strip().str.casefold().isin(existing)
]

df = pd.concat([df, new_df], ignore_index=True)
df.to_csv(path, index=False, encoding="utf-8-sig")

print("New reviews added:", len(new_df))
print("Total reviews:", len(df))
print(df["sentiment"].value_counts())
