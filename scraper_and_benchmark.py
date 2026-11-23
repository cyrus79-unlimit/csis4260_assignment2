import re
import time
from urllib.parse import urljoin
import feedparser
import pandas as pd
import requests
from bs4 import BeautifulSoup

# Tech & AI RSS feeds to gather candidate links across multiple outlets
RSS_FEEDS = [
    "https://feeds.bbci.co.uk/news/technology/rss.xml",
    "https://www.theverge.com/rss/index.xml",
    "https://techcrunch.com/feed/",
    "https://feeds.arstechnica.com/arstechnica/index",
]

# Browser-like header so standard requests don't get blocked right away
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}


def fetch_html_requests(url: str, timeout: int = 12) -> str:
    # Fast direct HTTP fetch for static/server-rendered pages
    resp = requests.get(url, headers=HEADERS, timeout=timeout)
    resp.raise_for_status()
    return resp.text


def fetch_html_playwright(url: str, timeout_ms: int = 15000) -> str:
    # Headless browser fetch for comparison against requests + BeautifulSoup
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(user_agent=HEADERS["User-Agent"])
        page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
        html = page.content()
        browser.close()
        return html


def extract_article_text(html: str, fallback_summary: str = "") -> tuple[str, str]:
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.string.strip() if soup.title and soup.title.string else ""

    # Strip boilerplate elements so we only keep article copy
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
        tag.decompose()

    article = soup.find("article")
    container = article if article else soup
    paragraphs = [
        re.sub(r"\s+", " ", p.get_text(" ", strip=True))
        for p in container.find_all("p")
    ]
    # Filter out short caption/widget snippets
    cleaned = [p for p in paragraphs if len(p.split()) >= 8]
    body_text = " ".join(cleaned).strip()

    # Fall back to RSS summary if full article text is short or paywalled
    if len(body_text.split()) < 25 and fallback_summary:
        clean_fb = BeautifulSoup(fallback_summary, "html.parser").get_text(" ", strip=True)
        body_text = (body_text + " " + clean_fb).strip()

    return title, body_text


def benchmark_scrapers(sample_urls: list[str]) -> None:
    print("\n--- Scraping Library Benchmark (Sample Batch) ---")

    t0 = time.perf_counter()
    req_ok = 0
    for u in sample_urls:
        try:
            _ = fetch_html_requests(u)
            req_ok += 1
        except Exception:
            pass
    req_elapsed = time.perf_counter() - t0
    print(f"requests + BeautifulSoup: {req_elapsed:.2f}s for {len(sample_urls)} URLs (success={req_ok})")

    t1 = time.perf_counter()
    pw_ok = 0
    try:
        for u in sample_urls:
            try:
                _ = fetch_html_playwright(u)
                pw_ok += 1
            except Exception:
                pass
        pw_elapsed = time.perf_counter() - t1
        print(f"Playwright (Chromium):    {pw_elapsed:.2f}s for {len(sample_urls)} URLs (success={pw_ok})")
    except Exception as exc:
        print(f"Playwright benchmark skipped/failed: {exc}")


def collect_articles(target_count: int = 60) -> pd.DataFrame:
    candidate_items: list[dict] = []
    seen_urls: set[str] = set()

    # Pull initial article links from RSS feeds first
    for feed_url in RSS_FEEDS:
        parsed = feedparser.parse(feed_url)
        for entry in parsed.entries:
            link = entry.get("link", "").strip()
            if not link or link in seen_urls:
                continue
            seen_urls.add(link)
            candidate_items.append(
                {
                    "url": link,
                    "feed_title": entry.get("title", "").strip(),
                    "feed_summary": entry.get("summary", "").strip(),
                    "source_feed": feed_url,
                }
            )

    # Top up with links from section pages if RSS yields fewer than target_count
    if len(candidate_items) < target_count:
        extra_listing_pages = [
            "https://www.bbc.com/news/technology",
            "https://www.theverge.com/tech",
            "https://techcrunch.com/category/artificial-intelligence/",
        ]
        for listing_url in extra_listing_pages:
            try:
                html = fetch_html_requests(listing_url)
                soup = BeautifulSoup(html, "html.parser")
                for a in soup.find_all("a", href=True):
                    full_url = urljoin(listing_url, a["href"]).split("#")[0]
                    if full_url.startswith("http") and full_url not in seen_urls:
                        if any(k in full_url.lower() for k in ["/news/", "/2026/", "/articles/"]):
                            seen_urls.add(full_url)
                            candidate_items.append(
                                {
                                    "url": full_url,
                                    "feed_title": a.get_text(" ", strip=True),
                                    "feed_summary": "",
                                    "source_feed": listing_url,
                                }
                            )
            except Exception:
                continue

    # Run a quick side-by-side timing check on 5 URLs before scraping the full set
    sample_for_bench = [item["url"] for item in candidate_items[:5]]
    if sample_for_bench:
        benchmark_scrapers(sample_for_bench)

    collected: list[dict] = []
    for item in candidate_items:
        if len(collected) >= target_count:
            break
        try:
            html = fetch_html_requests(item["url"])
            page_title, text = extract_article_text(html, item["feed_summary"])
            if len(text.split()) >= 30:
                collected.append(
                    {
                        "url": item["url"],
                        "title": page_title or item["feed_title"],
                        "text": text,
                        "source": item["source_feed"],
                    }
                )
        except Exception:
            if len(item["feed_summary"].split()) >= 15:
                clean_sum = BeautifulSoup(item["feed_summary"], "html.parser").get_text(" ", strip=True)
                collected.append(
                    {
                        "url": item["url"],
                        "title": item["feed_title"],
                        "text": clean_sum,
                        "source": item["source_feed"],
                    }
                )
        # Small pause between requests to be polite to servers
        time.sleep(0.2)

    df = pd.DataFrame(collected)
    print(f"\nTotal articles collected: {len(df)}")
    return df


if __name__ == "__main__":
    df_articles = collect_articles(target_count=60)
    df_articles.to_csv("scraped_articles.csv", index=False)
    print("Saved raw scraped dataset to scraped_articles.csv")