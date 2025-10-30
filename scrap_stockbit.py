# scrape_stockbit_reviews.py
from google_play_scraper import reviews, Sort, app
import pandas as pd
import time
from datetime import datetime

APP_ID = "com.stockbit.android"
LANG = "id"     
COUNTRY = "id"  
BATCH = 200      
TOTAL_TO_FETCH = 20000  

def fetch_reviews(app_id, lang="id", country="id", total=500, batch=200):
    all_reviews = []
    continuation_token = None
    fetched = 0

    while fetched < total:
        count = min(batch, total - fetched)
        result, continuation_token = reviews(
            app_id,
            lang=lang,
            country=country,
            sort=Sort.NEWEST,
            count=count,
            continuation_token=continuation_token
        )
        if not result:
            break
        for r in result:
            all_reviews.append({
                "reviewId": r.get("reviewId"),
                "userName": r.get("userName"),
                "score": r.get("score"),
                "thumbsUpCount": r.get("thumbsUpCount"),
                "reviewText": r.get("content"),
                "reviewCreatedVersion": r.get("reviewCreatedVersion"),
                "at": r.get("at").isoformat() if r.get("at") else None,
                "replyText": r.get("replyContent"),
                "replyAt": r.get("repliedAt").isoformat() if r.get("repliedAt") else None,
            })
        fetched += len(result)
        print(f"[{datetime.now().isoformat()}] Fetched {fetched}/{total} reviews (last batch {len(result)})")
        time.sleep(1.0)
        if not continuation_token:
            break

    return all_reviews

def main():
    print("Mengambil metadata app...")
    info = app(APP_ID, lang=LANG, country=COUNTRY)
    print(f"Nama app: {info.get('title')}, developer: {info.get('developer')}, overallScore:{info.get('score')}")
    print("Mulai ambil review...")
    rows = fetch_reviews(APP_ID, lang=LANG, country=COUNTRY, total=TOTAL_TO_FETCH, batch=BATCH)
    df = pd.DataFrame(rows)
    now = datetime.now().strftime("%Y%m%d_%H%M%S")

    csv_file = f"stockbit_20kreviews_{now}.csv"
    json_file = f"stockbit_20kreviews_{now}.json"
    df.to_csv(csv_file, index=False)
    df.to_json(json_file, orient="records", force_ascii=False)
    print(f"Selesai. Disimpan ke {csv_file} dan {json_file}. Total reviews: {len(df)}")

if __name__ == "__main__":
    main()
