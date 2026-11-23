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

    # Topic relevance weight based on tech/AI keyword share
    topic_hits = sum(1 for w in words if w in TOPIC_KEYWORDS)
    topic_density = topic_hits / word_count
    topic_weight = 0.6 + min(topic_density * 15.0, 0.9)

    # Gentle length scaling so articles don't all max out at the ceiling
    length_weight = 0.8 + min(math.log10(max(word_count, 10)) / 5.0, 0.6)

    sentiment = analyzer.polarity_scores(text)
    compound = sentiment["compound"]

    # Ensure every item has a clear positive or negative direction
    if abs(compound) < 0.05:
        pos_words = sum(1 for w in words if w in {"launch", "growth", "breakthrough", "boost", "gain", "win", "improve", "safe"})
        neg_words = sum(1 for w in words if w in {"risk", "breach", "ban", "drop", "fall", "outage", "threat", "layoff", "lawsuit"})
        direction_sign = 1.0 if pos_words >= neg_words else -1.0
        base_strength = 0.15
    else:
        direction_sign = 1.0 if compound > 0 else -1.0
        base_strength = abs(compound)

    # Keep scores on a realistic -10 to +10 scale with natural variation
    raw_score = direction_sign * base_strength * topic_weight * length_weight * 7.5
    score = round(float(np.clip(raw_score, -10.0, 10.0)), 2)
    direction = "positive" if score >= 0 else "negative"
    return score, direction


def run_text_analysis(input_csv: str = "scraped_articles.csv") -> pd.DataFrame:
    df = pd.read_csv(input_csv, encoding="utf-8").dropna(subset=["url", "text"]).drop_duplicates(subset=["url"])
    # Exclude BBC audio/radio play pages so we analyze text articles
    df = df[~df["url"].str.contains("/sounds/", na=False)].copy()

    analyzer = SentimentIntensityAnalyzer()

    summaries: list[str] = []
    scores: list[float] = []
    directions: list[str] = []

    for text in df["text"]:
        clean_text = str(text).replace("Â£", "£")
        summaries.append(summarize_with_tfidf(clean_text, max_sentences=2))
        sc, dr = compute_topic_importance_score(clean_text, analyzer)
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
    result_df[["url", "summary", "score"]].to_csv("articles_analysis.csv", index=False, encoding="utf-8-sig")
    result_df[["url", "summary", "score"]].to_excel("articles_analysis.xlsx", index=False)
    print(f"\nAnalyzed {len(result_df)} articles and saved articles_analysis.csv and articles_analysis.xlsx")
    return result_df


if __name__ == "__main__":
    run_text_analysis()