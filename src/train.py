import joblib
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from preprocessing import prepare_dataset


def train_model():
    # 1. Load & clean dataset
    df = prepare_dataset()

    X = df["clean_text"]
    y = df["sentiment"]
    groups = df["group_id"]

    # 2. Leak-free group split (80% train, 20% test)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    print(f"\nTrain samples: {len(X_train)} | Test samples: {len(X_test)}")

    # 3. TF-IDF Vectorization (fast & lightweight on 8 GB RAM)
    vectorizer = TfidfVectorizer(
        max_features=15000,
        ngram_range=(1, 2),
        stop_words="english",
        sublinear_tf=True,
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # 4. Balanced Logistic Regression (handles Neutral class imbalance cleanly)
    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(X_train_tfidf, y_train)

    # 5. Evaluate on unseen test set
    y_pred = model.predict(X_test_tfidf)
    acc = accuracy_score(y_test, y_pred)

    print(f"\nTest Accuracy: {acc:.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

    # 6. Save artifacts for Streamlit app
    joblib.dump(vectorizer, "models/tfidf_vectorizer.joblib")
    joblib.dump(model, "models/sentiment_model.joblib")
    print("\nSaved vectorizer and model to models/ folder!")


if __name__ == "__main__":
    train_model()