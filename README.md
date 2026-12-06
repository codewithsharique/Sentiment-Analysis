# E-Commerce Customer Sentiment & Review Analytics

End-to-end NLP sentiment classifier and customer experience dashboard built on **103,572 unique Flipkart product reviews** as part of my **Pinnacle Labs Data Science Internship**.

## Project Highlights
- **Leak-Free Data Pipeline (`src/preprocessing.py`):** Cleaned and merged review titles and descriptions, mapped 1–5 star ratings into `Positive`, `Neutral`, and `Negative` classes, and applied MD5 `group_id` deduplication with `GroupShuffleSplit` (`82,857` train / `20,715` test) to prevent train-test data leakage.
- **Model & Performance (`src/train.py`):** `TfidfVectorizer` (15,000 1–2 n-gram features) + class-balanced `LogisticRegression`, achieving **94.26% test accuracy** and **0.89 macro F1-score**.
- **Interactive Dashboard (`app.py`):** Streamlit web app featuring a live sentiment predictor, confidence breakdown chart, signal-word explainability pills, sample review presets, and executive customer insights.

## Run Locally
```bash
pip install -r requirements.txt
python src/train.py
streamlit run app.py