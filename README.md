# CSIS 4260 Assignment 2: Web Scraping & Text Analysis (Technology & AI)

## Overview
This project collects public technology and AI articles and applies text analysis to generate summaries and directional topic-importance scores for each page.

## Virtual Environment & Setup (PyCharm)
1. Open the project folder in **PyCharm** and select your Python virtual environment (`venv`) as the project interpreter.
2. Ensure dependencies from `requirements.txt` are installed in `venv` (and run `playwright install chromium` in the PyCharm terminal if running Playwright benchmarks).
3. **Note:** The `venv/` directory is excluded via `.gitignore` and is not included in the repository.

## How to Run
* **Run Full Pipeline:** Run `main.py` to collect articles into `scraped_articles.csv` and run text analysis to generate `articles_analysis.csv` and `articles_analysis.xlsx`.
* **Run Scraper & Benchmark Only:** Run `scraper_and_benchmark.py`.
* **Run Text Analysis Only:** Run `text_analysis.py` (requires `scraped_articles.csv`).

## Part 1: Web Scraping Comparison & Choice
* **Libraries Compared:** `requests` + `BeautifulSoup` vs. `Playwright` (headless Chromium).
* **Comparison & Reasoning:**
  * **Speed & Overhead:** `requests` + `BeautifulSoup` makes direct HTTP requests and parses HTML with low memory and startup overhead, making it much faster across dozens of pages than launching browser instances for every URL. `Playwright` is heavier and slower due to browser lifecycle overhead, though useful when pages require full JavaScript rendering.
  * **Ease of Use:** `requests` + `BeautifulSoup` is straightforward to write, debug, and maintain for article extraction from RSS feeds and HTML pages.
  * **Choice:** **`requests` + `BeautifulSoup`** was selected as the primary scraper to collect **50+ articles** (`56` articles analyzed) efficiently.

## Part 2: Text Analysis & Scoring Reasoning
Two algorithms were applied to the collected Technology & AI articles:
1. **TF-IDF (`TfidfVectorizer`):** Scores sentences by term importance to produce a concise extractive `summary` for each article, and helps weight topic relevance alongside domain keyword density.
2. **VADER (`SentimentIntensityAnalyzer`):** Evaluates sentiment polarity to determine whether an article's `score` has a **positive** or **negative** direction in the context of the topic.

## Output Files
* `articles_analysis.csv` — Contains `url`, `summary`, and `score` for each analyzed article.
* `articles_analysis.xlsx` — Excel version containing `url`, `summary`, and `score` for each analyzed article.
