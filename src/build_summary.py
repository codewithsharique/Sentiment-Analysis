import joblib
import pandas as pd

df = pd.read_csv(
    "data/processed/cleaned_reviews.csv",
    usecols=["ProductName", "Rate", "full_review", "clean_text", "sentiment"],
)
df["ProductName"] = df["ProductName"].fillna("Unknown Product").astype(str)
df["ProductName"] = df["ProductName"].str.replace(r"[^\x20-\x7E]+", " ", regex=True).str.strip()

sample_df = df.sample(n=min(5000, len(df)), random_state=42)
joblib.dump(sample_df, "models/dashboard_summary.joblib", compress=3)
print("Saved models/dashboard_summary.joblib!")