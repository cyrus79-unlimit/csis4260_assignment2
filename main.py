from scraper_and_benchmark import collect_articles
from text_analysis import run_text_analysis

if __name__ == "__main__":
    # Run scraping first, then analyze the collected articles
    df_articles = collect_articles(target_count=60)
    df_articles.to_csv("scraped_articles.csv", index=False, encoding="utf-8-sig")
    run_text_analysis("scraped_articles.csv")