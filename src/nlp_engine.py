import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


def clean_text(text: str) -> str:
  """Normaliza el texto eliminando caracteres especiales y espacios extra."""
  text = str(text).lower()
  text = re.sub(r"[^a-z0-9\s']", " ", text)
  text = re.sub(r"\s+", " ", text).strip()
  return text


def get_sample_reviews() -> pd.DataFrame:
  """Dataset etiquetado de reseñas de clientes de e-commerce y SaaS."""
  positive_reviews = [
      "Absolutely love this product, fast delivery and great build quality!",
      "Customer support resolved my issue within minutes. Highly recommended.",
      "Exceeded my expectations! Worth every single penny and works smoothly.",
      "Very intuitive interface, easy to set up, and reliable performance.",
      "Battery life is amazing and the packaging arrived in perfect condition.",
      "Best purchase I have made all year, five stars without hesitation.",
      "Super responsive team and high quality materials. Will buy again.",
      "Works right out of the box, super fast shipping and clear instructions.",
      "Great value for money, sturdy design and seamless user experience.",
      "Fantastic service, everything arrived ahead of schedule and works great.",
      "Impressive speed and accuracy, made my daily workflow much easier.",
      "Clean design, quiet operation, and very dependable so far.",
      "Really happy with the upgrade, noticeable improvement in performance.",
      "Top notch quality and friendly customer care, completely satisfied.",
      "Smooth installation and excellent stability even under heavy use.",
      "Reliable, affordable, and well built. Exceeded all expectations.",
      "Quick refund exchange and helpful staff, great shopping experience.",
      "Love how lightweight and durable it feels, definitely recommend it.",
      "Superb performance and crystal clear display, zero complaints.",
      "Everything works flawlessly, best customer experience in a long time.",
  ] * 6

  negative_reviews = [
      "Terrible experience, the item arrived broken and support never replied.",
      "Complete waste of money, stopped working after just three days.",
      "Very disappointed with the poor quality and slow shipping times.",
      "App crashes constantly and the setup instructions make no sense.",
      "Cheap plastic feel, overheats quickly and makes a loud noise.",
      "Worst customer service ever, waited two weeks with zero resolution.",
      "Defective unit out of the box and return process is a nightmare.",
      "Not worth the price at all, battery drains in less than an hour.",
      "False advertising, missing parts and terrible build quality.",
      "Frustrating software bugs and awful performance from day one.",
      "Package arrived damaged and the product smells like burnt plastic.",
      "Totally unreliable connection, disconnects every few minutes.",
      "Do not buy this, broke easily and warranty support is useless.",
      "Slow, buggy, and overpriced compared to much better alternatives.",
      "Horrible delivery delay and wrong item sent twice in a row.",
      "Uncomfortable design and poor durability, regret buying this.",
      "Zero quality control, screen scratched and buttons feel loose.",
      "Very noisy motor and stops randomly during normal operation.",
      "Unresponsive support team and hidden fees on cancellation.",
      "Awful product quality, completely unusable after one week.",
  ] * 6

  texts = positive_reviews + negative_reviews
  labels = [1] * len(positive_reviews) + [0] * len(negative_reviews)

  df = pd.DataFrame({"review": texts, "sentiment": labels})
  return df.sample(frac=1, random_state=42).reset_index(drop=True)


def train_nlp_pipeline():
  df = get_sample_reviews()
  df["clean_review"] = df["review"].apply(clean_text)

  X_train, X_test, y_train, y_test = train_test_split(
      df["clean_review"],
      df["sentiment"],
      test_size=0.2,
      random_state=42,
      stratify=df["sentiment"],
  )

  pipeline = Pipeline([
      (
          "tfidf",
          TfidfVectorizer(
              ngram_range=(1, 2),
              stop_words="english",
              max_features=1500,
          ),
      ),
      ("clf", LogisticRegression(C=1.5, max_iter=1000, random_state=42)),
  ])

  pipeline.fit(X_train, y_train)
  preds = pipeline.predict(X_test)

  metrics = {
      "accuracy": round(accuracy_score(y_test, preds) * 100, 2),
      "f1_score": round(f1_score(y_test, preds) * 100, 2),
  }

  # Extraer palabras clave con mayor peso positivo y negativo
  vectorizer = pipeline.named_steps["tfidf"]
  classifier = pipeline.named_steps["clf"]
  feature_names = np.array(vectorizer.get_feature_names_out())
  coefs = classifier.coef_[0]

  top_pos_idx = np.argsort(coefs)[-10:][::-1]
  top_neg_idx = np.argsort(coefs)[:10]

  keywords_df = pd.DataFrame({
      "positive_term": feature_names[top_pos_idx],
      "positive_weight": np.round(coefs[top_pos_idx], 3),
      "negative_term": feature_names[top_neg_idx],
      "negative_weight": np.round(coefs[top_neg_idx], 3),
  })

  return pipeline, metrics, keywords_df, df


if __name__ == "__main__":
  model, eval_metrics, top_words, _ = train_nlp_pipeline()
  print("NLP Model Evaluation:", eval_metrics)
  print("\nTop Sentiment Drivers:\n", top_words)
