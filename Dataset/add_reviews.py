
import pandas as pd

path = "Dataset/reviews.csv"
df = pd.read_csv(path)

new_data = [
    # Positive
    ("This product is absolutely amazing", "Positive"),
    ("I had an amazing experience", "Positive"),
    ("The service was wonderful", "Positive"),
    ("Amazing quality and excellent performance", "Positive"),
    ("I am extremely happy with this product", "Positive"),
    ("The product works perfectly", "Positive"),
    ("This is a fantastic shopping experience", "Positive"),
    ("I really love this excellent service", "Positive"),

    # Negative
    ("This product is terrible", "Negative"),
    ("I had a horrible experience", "Negative"),
    ("The service was disappointing", "Negative"),
    ("The product quality is very poor", "Negative"),
    ("I am extremely unhappy with this purchase", "Negative"),
    ("This product works very badly", "Negative"),
    ("A completely frustrating experience", "Negative"),
    ("I really dislike this poor service", "Negative"),

    # Neutral
    ("This product is fairly average", "Neutral"),
    ("My experience was ordinary", "Neutral"),
    ("The service was neither good nor bad", "Neutral"),
    ("The product quality is acceptable", "Neutral"),
    ("I have no strong opinion about this purchase", "Neutral"),
    ("The product works as expected", "Neutral"),
    ("The shopping experience was normal", "Neutral"),
    ("This service is satisfactory", "Neutral")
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
print("\nSentiment distribution:")
print(df["sentiment"].value_counts())
