import math
import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Keywords used to weigh how closely an article ties to tech and AI
TOPIC_KEYWORDS = {
    "ai", "artificial", "intelligence", "model", "models", "data", "chip",
    "chips", "semiconductor", "security", "cybersecurity", "software", "app",
    "cloud", "platform", "tech", "technology", "compute", "gpu", "robot",
    "automation", "algorithm", "privacy", "digital", "startup", "openai",
    "google", "apple", "microsoft", "meta", "nvidia", "anthropic"
}


def split_sentences(text: str) -> list[str]:
    # Split on sentence boundaries and drop fragments that are too short
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in parts if len(s.strip().split()) >= 5]


def summarize_with_tfidf(text: str, max_sentences: int = 2) -> str:
    sentences = split_sentences(text)
    if not sentences:
        return text[:250].strip()
    if len(sentences) <= max_sentences:
        return " ".join(sentences)

    # Score sentences by summing TF-IDF weights so key sentences rise to the top
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(sentences)
    sentence_scores = np.asarray(tfidf_matrix.sum(axis=1)).ravel()

    # Keep top-scoring sentences in their original order so the summary reads naturally
    top_indices = sorted(np.argsort(sentence_scores)[-max_sentences:])
    return " ".join(sentences[i] for i in top_indices)


def compute_topic_importance_score(text: str, analyzer: SentimentIntensityAnalyzer) -> tuple[float, str]:
    words = re.findall(r"[a-zA-Z0-9_+-]+", text.lower())
    word_count = max(len(words), 1)

    # Higher tech/AI term density boosts how relevant/important the article is to the topic
    topic_hits = sum(1 for w in words if w in TOPIC_KEYWORDS)
    topic_density = topic_hits / word_count
    topic_multiplier = 0.5 + min(topic_density * 25.0, 2.0)

    # Longer articles generally carry slightly more substantive coverage
    length_factor = min(1.0 + math.log10(max(word_count, 10)) / 3.0, 2.0)

    sentiment = analyzer.polarity_scores(text)
    compound = sentiment["compound"]

    # Force a clear positive or negative direction even when VADER is nearly neutral
    if abs(compound) < 0.05:
        pos_words = sum(1 for w in words if w in {"launch", "growth", "breakthrough", "boost", "gain", "win", "improve", "safe"})
        neg_words = sum(1 for w in words if w in {"risk", "breach", "ban", "drop", "fall", "outage", "threat", "layoff", "lawsuit"})
        direction_sign = 1.0 if pos_words >= neg_words else -1.0
        base_strength = 0.15
    else:
        direction_sign = 1.0 if compound > 0 else -1.0
        base_strength = abs(compound)

    raw_score = direction_sign * base_strength * topic_multiplier * length_factor * 10.0
    score = round(float(np.clip(raw_score, -10.0, 10.0)), 3)
    direction = "positive" if score >= 0 else "negative"
    return score, direction


def run_text_analysis(input_csv: str = "scraped_articles.csv") -> pd.DataFrame:
    df = pd.read_csv(input_csv).dropna(subset=["url", "text"]).drop_duplicates(subset=["url"])
    analyzer = SentimentIntensityAnalyzer()

    summaries: list[str] = []
    scores: list[float] = []
    directions: list[str] = []

    for text in df["text"]:
        summaries.append(summarize_with_tfidf(str(text), max_sentences=2))
        sc, dr = compute_topic_importance_score(str(text), analyzer)
        scores.append(sc)
        directions.append(dr)

    df["summary"] = summaries
    df["score"] = scores
    df["direction"] = directions

    result_df = df[["url", "summary", "score", "direction"]].copy()

    print("\n=== Tabulated Text Analysis Results (First 15 Rows) ===")
    preview = result_df.head(15).copy()
    preview["summary_short"] = preview["summary"].str.slice(0, 75) + "..."
    print(preview[["url", "summary_short", "score", "direction"]].to_markdown(index=False))

    # Save required CSV and Excel deliverables with url, summary, and score
    result_df[["url", "summary", "score"]].to_csv("articles_analysis.csv", index=False)
    result_df[["url", "summary", "score"]].to_excel("articles_analysis.xlsx", index=False)
    print("\nSaved articles_analysis.csv and articles_analysis.xlsx")
    return result_df


if __name__ == "__main__":
    run_text_analysis()