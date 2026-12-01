# NLP Customer Review Sentiment & Keyword Analyzer

An end-to-end Natural Language Processing (NLP) pipeline and interactive web application built with **Python**, **Scikit-Learn (`TfidfVectorizer` + `LogisticRegression`)**, and **Streamlit** to classify customer sentiment and extract key satisfaction drivers in real time.

🚀 **Live Demo:** [Try the Interactive NLP Analyzer Here](https://oscar-nlp-analyzer.streamlit.app/)

## Pipeline Architecture
```mermaid
flowchart LR
    A[Raw Customer Reviews<br/>Regex Text Cleaning] --> B[TF-IDF Vectorizer<br/>1–2 N-grams • Stopwords]
    B --> C[Logistic Regression<br/>Sentiment Classifier]
    C --> D[Streamlit Web App<br/>Live Inference & Batch CSV]
```

## Project Structure
* `src/nlp_engine.py` — Normalizes raw text, builds a TF-IDF (unigrams + bigrams) and Logistic Regression pipeline, evaluates holdout Accuracy/F1-Score, and extracts top positive/negative feature weights.
* `app.py` — Interactive Streamlit application supporting single-review real-time classification, keyword driver visualization, and batch CSV scoring.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **N-Gram TF-IDF Representation:** Captures both individual sentiment words and two-word contextual phrases (`ngram_range=(1, 2)`) while filtering English stopwords.
* **Model Interpretability:** Extracts linear model coefficients directly from the trained pipeline to highlight exact words driving positive or negative customer feedback.
* **Dual Inference Modes:** Supports both instant interactive text testing and bulk CSV upload scoring.

<img width="932" height="366" alt="image" src="https://github.com/user-attachments/assets/46e98b42-cbd0-4599-a860-671ea150db9a" />

