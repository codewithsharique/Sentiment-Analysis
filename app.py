import os
import joblib
import joblib
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
from src.preprocessing import clean_text

st.set_page_config(
    page_title="Flipkart Sentiment & Review Analytics",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Aesthetic Slate-Indigo & Teal Theme Styling
st.markdown(
    """
    <style>
    /* Main app canvas */
    .stApp {
        background: linear-gradient(180deg, #0b1120 0%, #0f172a 55%, #111827 100%);
        color: #f1f5f9;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #0d1526;
        border-right: 1px solid rgba(148, 163, 184, 0.14);
    }

    /* Hero banner card */
    .hero-card {
        background: linear-gradient(135deg, rgba(56, 189, 248, 0.12), rgba(129, 140, 248, 0.12));
        border: 1px solid rgba(125, 211, 252, 0.22);
        border-radius: 14px;
        padding: 18px 22px;
        margin-bottom: 18px;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0 0 4px 0;
        letter-spacing: -0.02em;
    }
    .hero-sub {
        font-size: 0.92rem;
        color: #94a3b8;
        margin: 0;
    }

    /* KPI metric cards */
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(30, 41, 59, 0.85), rgba(15, 23, 42, 0.9));
        border: 1px solid rgba(148, 163, 184, 0.18);
        padding: 15px 18px;
        border-radius: 12px;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.22);
    }
    div[data-testid="stMetric"] label {
        color: #94a3b8 !important;
        font-weight: 500;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #f8fafc !important;
        font-weight: 700;
    }

    /* Primary CTA button */
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #0ea5e9 0%, #6366f1 100%);
        color: #ffffff;
        border: none;
        border-radius: 10px;
        font-weight: 600;
        padding: 0.55rem 1rem;
        transition: transform 0.12s ease, opacity 0.12s ease;
    }
    div.stButton > button[kind="primary"]:hover {
        opacity: 0.94;
        transform: translateY(-1px);
    }

    /* Secondary buttons */
    div.stButton > button:not([kind="primary"]) {
        background-color: rgba(30, 41, 59, 0.85);
        color: #e2e8f0;
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 10px;
        font-weight: 500;
    }
    div.stButton > button:not([kind="primary"]):hover {
        border-color: #38bdf8;
        color: #ffffff;
    }

    /* Text area & tabs polish */
    textarea {
        background-color: rgba(15, 23, 42, 0.85) !important;
        color: #f8fafc !important;
        border: 1px solid rgba(148, 163, 184, 0.25) !important;
        border-radius: 10px !important;
    }
    .stTabs [data-baseweb="tab"] {
        color: #94a3b8;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        color: #38bdf8 !important;
    }

    /* Signal keyword pills */
    .kw-pill {
        display: inline-block;
        background: rgba(56, 189, 248, 0.14);
        border: 1px solid rgba(56, 189, 248, 0.35);
        color: #bae6fd;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 0.82rem;
        margin: 3px 4px 3px 0;
        font-family: monospace;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts():
    vectorizer = joblib.load("models/tfidf_vectorizer.joblib")
    model = joblib.load("models/sentiment_model.joblib")
    return vectorizer, model


@st.cache_data
def load_data():
    csv_path = "data/processed/cleaned_reviews.csv"
    if os.path.exists(csv_path):
        df = pd.read_csv(
            csv_path,
            usecols=["ProductName", "Price", "Rate", "full_review", "clean_text", "sentiment"],
        )
        df["ProductName"] = df["ProductName"].fillna("Unknown Product").astype(str)
        df["ProductName"] = df["ProductName"].str.replace(r"[^\x20-\x7E]+", " ", regex=True).str.strip()
        return df
    return joblib.load("models/dashboard_summary.joblib")


vectorizer, model = load_artifacts()
df = load_data()

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.markdown("### 🎛️ Analytics Filters")
    selected_sentiments = st.multiselect(
        "Sentiment Class",
        options=["Positive", "Neutral", "Negative"],
        default=["Positive", "Neutral", "Negative"],
    )
    selected_ratings = st.multiselect(
        "Star Rating",
        options=[5, 4, 3, 2, 1],
        default=[5, 4, 3, 2, 1],
    )

    st.divider()
    st.markdown("### 🧠 Model Scorecard")
    st.markdown(
        """
        - **Model:** Logistic Regression (`balanced`)
        - **Vectorization:** TF-IDF (15k 1–2 n-grams)
        - **Split:** Leak-free `GroupShuffleSplit`
        - **Test Accuracy:** `94.26%` (`20,715` reviews)
        - **Macro F1-Score:** `0.89`
        """
    )

filtered_df = df[
    (df["sentiment"].isin(selected_sentiments)) & (df["Rate"].isin(selected_ratings))
]

# ---------------- HERO HEADER ----------------
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">🛍️ E-Commerce Customer Sentiment & Review Analytics</div>
        <div class="hero-sub">
            Pinnacle Labs Data Science Internship • Interactive NLP Predictor & Customer Voice Insights across 103,572 Unique Flipkart Reviews
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2 = st.tabs(["🔍 Live Sentiment Predictor", "📊 Executive Sentiment Insights"])

# ================= TAB 1: LIVE PREDICTOR =================
with tab1:
    left_col, right_col = st.columns([1.15, 1], gap="large")

    sample_pool = [
        "Amazing cooling performance and super quiet fan! Totally worth the price and delivered on time.",
        "The build quality is decent for this budget, but packaging was torn and delivery took a week.",
        "Worst product ever. Stopped working after two days and customer support is completely useless.",
        "Battery backup is impressive and the display looks crisp even under bright afternoon sunlight.",
        "Average material quality for the price; works fine for light daily tasks but heats up on heavy use.",
    ]

    if "review_input" not in st.session_state:
        st.session_state["review_input"] = ""
    if "sample_idx" not in st.session_state:
        st.session_state["sample_idx"] = 0

    with left_col:
        st.subheader("Analyze a Customer Review")

        btn_col1, btn_col2, _ = st.columns([1.3, 0.85, 1.35])
        with btn_col1:
            if st.button("🎲 Sample Review", use_container_width=True):
                st.session_state["review_input"] = sample_pool[st.session_state["sample_idx"]]
                st.session_state["sample_idx"] = (st.session_state["sample_idx"] + 1) % len(sample_pool)
                st.rerun()
        with btn_col2:
            if st.button("🧹 Clear", use_container_width=True):
                st.session_state["review_input"] = ""
                st.rerun()

        user_input = st.text_area(
            "Customer review text:",
            key="review_input",
            height=150,
            placeholder="Click 'Sample Review' or paste any Flipkart product review here...",
        )
        analyze_clicked = st.button("Analyze Sentiment", type="primary", use_container_width=True)

    with right_col:
        st.subheader("Prediction & Confidence Breakdown")
        if analyze_clicked:
            cleaned = clean_text(user_input)
            if len(cleaned) < 3:
                st.warning("Please enter or load a review with at least a few words.")
            else:
                vec = vectorizer.transform([cleaned])
                pred = model.predict(vec)[0]
                probs = model.predict_proba(vec)[0]
                classes = model.classes_

                if pred == "Positive":
                    st.success(f"### Predicted Sentiment: 🟢 {pred} ({probs.max()*100:.1f}% confidence)")
                elif pred == "Neutral":
                    st.warning(f"### Predicted Sentiment: 🟡 {pred} ({probs.max()*100:.1f}% confidence)")
                else:
                    st.error(f"### Predicted Sentiment: 🔴 {pred} ({probs.max()*100:.1f}% confidence)")

                prob_df = pd.DataFrame(
                    {"Sentiment": classes, "Confidence": (probs * 100).round(2)}
                )
                color_scale = alt.Scale(
                    domain=["Positive", "Neutral", "Negative"],
                    range=["#10b981", "#f59e0b", "#f43f5e"],
                )
                chart = (
                    alt.Chart(prob_df)
                    .mark_bar(cornerRadiusEnd=8, size=34)
                    .encode(
                        x=alt.X("Confidence:Q", scale=alt.Scale(domain=[0, 100]), title="Confidence (%)"),
                        y=alt.Y("Sentiment:N", sort=["Positive", "Neutral", "Negative"], title=""),
                        color=alt.Color("Sentiment:N", scale=color_scale, legend=None),
                        tooltip=["Sentiment", "Confidence"],
                    )
                    .configure_axis(labelColor="#cbd5e1", titleColor="#94a3b8", gridColor="rgba(148,163,184,0.12)")
                    .configure_view(strokeWidth=0)
                    .properties(height=185)
                )
                st.altair_chart(chart, use_container_width=True)

                feature_names = np.array(vectorizer.get_feature_names_out())
                class_idx = list(classes).index(pred)
                nonzero_idx = vec.nonzero()[1]
                if len(nonzero_idx) > 0:
                    scores = vec.toarray()[0][nonzero_idx] * model.coef_[class_idx][nonzero_idx]
                    top_idx = nonzero_idx[np.argsort(scores)[::-1][:5]]
                    top_terms = [feature_names[i] for i in top_idx if scores[list(nonzero_idx).index(i)] > 0]
                    if top_terms:
                        st.markdown("**Key Signal Words Driving Prediction:**")
                        pills_html = "".join([f'<span class="kw-pill">{t}</span>' for t in top_terms])
                        st.markdown(pills_html, unsafe_allow_html=True)
        else:
            st.info("Click **🎲 Sample Review** or type a review on the left, then click **Analyze Sentiment**.")

# ================= TAB 2: EXECUTIVE INSIGHTS =================
with tab2:
    if filtered_df.empty:
        st.warning("No reviews match your current sidebar filters. Select at least one Sentiment and Star Rating.")
    else:
        total_filtered = len(filtered_df)
        avg_rating = filtered_df["Rate"].mean()
        pos_pct = (filtered_df["sentiment"] == "Positive").mean() * 100
        neg_pct = (filtered_df["sentiment"] == "Negative").mean() * 100

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Filtered Reviews", f"{total_filtered:,}", f"of {len(df):,} total")
        k2.metric("Average Star Rating", f"{avg_rating:.2f} ★")
        k3.metric("Positive Share", f"{pos_pct:.1f}%")
        k4.metric("Negative Share", f"{neg_pct:.1f}%")

        st.markdown("---")
        c_left, c_right = st.columns(2, gap="large")

        with c_left:
            st.subheader("Sentiment Distribution")
            sent_summary = filtered_df["sentiment"].value_counts().reset_index()
            sent_summary.columns = ["Sentiment", "Reviews"]
            color_scale = alt.Scale(
                domain=["Positive", "Neutral", "Negative"],
                range=["#10b981", "#f59e0b", "#f43f5e"],
            )
            sent_chart = (
                alt.Chart(sent_summary)
                .mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8, size=56)
                .encode(
                    x=alt.X("Sentiment:N", sort=["Positive", "Neutral", "Negative"], title=""),
                    y=alt.Y("Reviews:Q", title="Number of Reviews"),
                    color=alt.Color("Sentiment:N", scale=color_scale, legend=None),
                    tooltip=["Sentiment", "Reviews"],
                )
                .configure_axis(labelColor="#cbd5e1", titleColor="#94a3b8", gridColor="rgba(148,163,184,0.12)")
                .configure_view(strokeWidth=0)
                .properties(height=300)
            )
            st.altair_chart(sent_chart, use_container_width=True)

        with c_right:
            st.subheader("Top Recurring Keywords (Filtered Subset)")
            sample_text = " ".join(filtered_df["clean_text"].head(12000)).split()
            stop = {
                "the", "and", "is", "it", "to", "for", "of", "in", "not", "this",
                "very", "product", "good", "quality", "on", "with", "my", "but", "was",
                "flipkart", "buy", "use", "using", "also", "have", "that", "from",
            }
            words = [w for w in sample_text if len(w) > 3 and w not in stop]
            kw_df = pd.Series(words).value_counts().head(10).reset_index()
            kw_df.columns = ["Keyword", "Mentions"]

            kw_chart = (
                alt.Chart(kw_df)
                .mark_bar(cornerRadiusEnd=8, color="#38bdf8")
                .encode(
                    x=alt.X("Mentions:Q", title="Mentions (Sampled)"),
                    y=alt.Y("Keyword:N", sort="-x", title=""),
                    tooltip=["Keyword", "Mentions"],
                )
                .configure_axis(labelColor="#cbd5e1", titleColor="#94a3b8", gridColor="rgba(148,163,184,0.12)")
                .configure_view(strokeWidth=0)
                .properties(height=300)
            )
            st.altair_chart(kw_chart, use_container_width=True)

        st.markdown("---")
        b_left, b_right = st.columns([1.1, 1], gap="large")

        with b_left:
            st.subheader("Most-Reviewed Products & Average Rating")
            prod_stats = (
                filtered_df.groupby("ProductName", as_index=False)
                .agg(Reviews=("Rate", "count"), Avg_Rating=("Rate", "mean"))
                .sort_values("Reviews", ascending=False)
                .head(10)
            )
            prod_stats["Avg_Rating"] = prod_stats["Avg_Rating"].round(2)
            st.dataframe(prod_stats, use_container_width=True, hide_index=True)

        with b_right:
            st.subheader("Sample Customer Voice (Live Feed)")
            sample_feed = filtered_df[["Rate", "sentiment", "full_review"]].head(8).copy()
            sample_feed.columns = ["Stars", "Sentiment", "Customer Review"]
            st.dataframe(sample_feed, use_container_width=True, hide_index=True)