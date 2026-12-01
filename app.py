import os
import sys
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from nlp_engine import clean_text, train_nlp_pipeline

st.set_page_config(
    page_title="NLP Customer Review Analyzer", page_icon="💬", layout="wide"
)

st.title("💬 NLP Customer Review Sentiment & Keyword Analyzer")
st.markdown(
    "Real-time Natural Language Processing pipeline built with **Python**,"
    " **TF-IDF (1–2 N-grams)**, **Logistic Regression**, and **Streamlit**."
)


@st.cache_resource
def load_model():
  return train_nlp_pipeline()


model, metrics, keywords_df, sample_df = load_model()

# Métricas del modelo en barra superior
c1, c2, c3 = st.columns(3)
c1.metric("Holdout Accuracy", f"{metrics['accuracy']:.1f}%")
c2.metric("Holdout F1-Score", f"{metrics['f1_score']:.1f}%")
c3.metric("Vocabulary Features", "1,500 N-grams")

st.divider()

# Sección 1: Predicción en tiempo real
col_left, col_right = st.columns([1.2, 1])

with col_left:
  st.subheader("1. Live Review Sentiment Classifier")
  default_text = (
      "Fast delivery and super intuitive interface, works flawlessly out of"
      " the box!"
  )
  user_review = st.text_area(
      "Enter a customer review (in English) to analyze:",
      value=default_text,
      height=120,
  )

  if st.button("Analyze Sentiment", type="primary"):
    cleaned = clean_text(user_review)
    if not cleaned:
      st.warning("Please enter valid text before analyzing.")
    else:
      proba = model.predict_proba([cleaned])[0]
      pos_prob = proba[1] * 100
      neg_prob = proba[0] * 100

      if pos_prob >= 50:
        st.success(f"**Positive Sentiment** ({pos_prob:.1f}% confidence)")
      else:
        st.error(f"**Negative Sentiment** ({neg_prob:.1f}% confidence)")

      st.progress(int(pos_prob))

with col_right:
  st.subheader("2. Top Sentiment Keyword Drivers")
  fig, ax = plt.subplots(figsize=(6, 4.2), dpi=150)

  top_p = keywords_df.head(6)
  top_n = keywords_df.head(6)

  terms = list(top_p["positive_term"])[::-1] + list(top_n["negative_term"])[::-1]
  weights = (
      list(top_p["positive_weight"])[::-1]
      + list(top_n["negative_weight"])[::-1]
  )
  colors = ["#16a34a" if w > 0 else "#dc2626" for w in weights]

  ax.barh(terms, weights, color=colors)
  ax.axvline(0, color="#334155", linewidth=0.9)
  ax.set_xlabel("Logistic Regression TF-IDF Weight")
  ax.set_title("Most Influential Terms", fontsize=11, fontweight="bold")
  ax.grid(axis="x", linestyle="--", alpha=0.4)
  plt.tight_layout()
  st.pyplot(fig)

st.divider()

# Sección 2: Análisis por lotes (Batch CSV)
st.subheader("3. Batch Customer Feedback Analysis")
uploaded_file = st.file_uploader(
    "Upload a CSV file with a 'review' column (or preview sample batch below):",
    type=["csv"],
)

if uploaded_file is not None:
  batch_df = pd.read_csv(uploaded_file)
else:
  batch_df = sample_df[["review"]].head(12).copy()

if "review" in batch_df.columns:
  cleaned_batch = batch_df["review"].apply(clean_text)
  preds = model.predict(cleaned_batch)
  probs = model.predict_proba(cleaned_batch)[:, 1]

  batch_df["predicted_sentiment"] = [
      "Positive" if p == 1 else "Negative" for p in preds
  ]
  batch_df["positive_confidence_%"] = (probs * 100).round(1)
  st.dataframe(batch_df, use_container_width=True)
else:
  st.error("The uploaded CSV must contain a column named 'review'.")
