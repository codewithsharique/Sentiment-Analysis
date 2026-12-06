import re
import hashlib
import pandas as pd


def clean_text(text: str) -> str:
    """Lowercase, strip HTML/URLs/non-letters, and normalize whitespace."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def map_rating_to_sentiment(rate: float) -> str:
    """Convert 1-5 star rating into 3 sentiment classes."""
    if rate >= 4:
        return "Positive"
    elif rate == 3:
        return "Neutral"
    else:
        return "Negative"


def prepare_dataset(
    raw_path: str = "data/raw/flipkart_product.csv",
    output_path: str = "data/processed/cleaned_reviews.csv",
) -> pd.DataFrame:
    """Load Flipkart CSV, clean ratings & combined review text, deduplicate, and save."""
    df = pd.read_csv(raw_path, encoding="utf-8", encoding_errors="replace")

    # Safely parse star ratings (drops header-repeat rows or corrupt strings)
    df["Rate"] = pd.to_numeric(df["Rate"], errors="coerce")
    df = df[df["Rate"].isin([1, 2, 3, 4, 5])].copy()

    # Combine Review title + Summary body for stronger NLP signal
    df["Review"] = df["Review"].fillna("").astype(str)
    df["Summary"] = df["Summary"].fillna("").astype(str)
    df["full_review"] = (df["Review"] + " " + df["Summary"]).str.strip()

    df["clean_text"] = df["full_review"].apply(clean_text)
    df = df[df["clean_text"].str.len() > 2].copy()

    df["sentiment"] = df["Rate"].apply(map_rating_to_sentiment)

    # Deduplicate on cleaned text to prevent train-test data leakage
    df["group_id"] = df["clean_text"].apply(
        lambda x: hashlib.md5(x.encode("utf-8")).hexdigest()
    )
    df = df.drop_duplicates(subset=["group_id"]).reset_index(drop=True)

    keep_cols = ["ProductName", "Price", "Rate", "full_review", "clean_text", "sentiment", "group_id"]
    df = df[keep_cols]
    df.to_csv(output_path, index=False)

    print(f"Saved {len(df)} unique cleaned records to {output_path}")
    print("\nSentiment distribution:")
    print(df["sentiment"].value_counts())
    return df


if __name__ == "__main__":
    prepare_dataset()