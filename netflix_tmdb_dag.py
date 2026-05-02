from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import PythonOperator
from datetime import datetime
import requests
import pandas as pd
import time
import os
from huggingface_hub import HfApi

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
TMDB_API_KEY        = "61061e11c6c50140a16e88a175f8b969"
HF_TOKEN            = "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"
HF_REPO_ID          = "ihhereanth/netflix_dataset"
NETFLIX_PROVIDER_ID = 8
REGION              = "US"
MAX_PAGES           = 10
BASE_URL            = "https://api.themoviedb.org/3"
TMDB_IMG_BASE       = "https://image.tmdb.org/t/p/w500"

# ── NEW: OMDB (สมัครฟรีได้ที่ https://www.omdbapi.com/apikey.aspx) ──
# Key ที่ถูกต้อง: ตัวอักษร+ตัวเลข 8 หลัก เช่น "d4e1f0bf"
# ❌ ผิด: "tt3896198&apikey=d4e1f0bf"  ← อย่าใส่ IMDb ID หรือ query string
# ❌ ผิด: "YOUR_OMDB_API_KEY"           ← placeholder ยังไม่ได้เปลี่ยน
# ✅ ถูก: "d4e1f0bf"
OMDB_API_KEY        = "d4e1f0bf"   # ← เปลี่ยนเป็น key 8 หลักของคุณ
OMDB_BASE_URL       = "http://www.omdbapi.com/"


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def tmdb_get(endpoint: str, params: dict = {}) -> dict:
    params["api_key"] = TMDB_API_KEY
    for attempt in range(3):
        r = requests.get(f"{BASE_URL}{endpoint}", params=params, timeout=10)
        if r.status_code == 429:
            time.sleep(int(r.headers.get("Retry-After", 10)))
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"Failed after 3 retries: {endpoint}")


# NEW: OMDB helper — ดึงข้อมูล ratings + votes ต่อ imdb_id
def omdb_get(imdb_id: str) -> dict:
    """
    ดึงข้อมูลจาก OMDB พร้อม retry + exponential backoff
    - MAX_RETRIES=3 ครั้ง, timeout เริ่มที่ 12s และเพิ่มขึ้นทุก retry
    - Timeout / ConnectionError → sleep แล้ว retry
    - 401 Unauthorized → raise ทันที (key ผิด ไม่ควร retry)
    - Response=False (title ไม่มีใน OMDB) → คืน empty dict โดยไม่นับเป็น error
    """
    empty = {
        "imdb_rating":       None,
        "imdb_votes":        None,   # ← proxy ของ viewership (คนที่เคยดูถึงจะ rate)
        "rt_score":          None,
        "metacritic_score":  None,
        "awards":            None,
        "omdb_box_office":   None,
    }
    if not imdb_id:
        return empty

    MAX_RETRIES  = 3
    BASE_TIMEOUT = 12   # วินาที — เพิ่มจาก 8 เพื่อรองรับ OMDB free tier ที่ช้า

    for attempt in range(1, MAX_RETRIES + 1):
        timeout = BASE_TIMEOUT * attempt   # 12s → 24s → 36s
        try:
            r = requests.get(
                OMDB_BASE_URL,
                params={"i": imdb_id, "apikey": OMDB_API_KEY},
                timeout=timeout,
            )

            # 401 = key ผิด ไม่มีประโยชน์ retry
            if r.status_code == 401:
                raise PermissionError(f"OMDB 401 Unauthorized — key อาจผิด: {OMDB_API_KEY!r}")

            # 429 = rate limit → sleep แล้ว retry
            if r.status_code == 429:
                wait = int(r.headers.get("Retry-After", 30))
                print(f"⏳ OMDB rate limit ({imdb_id}), sleeping {wait}s...")
                time.sleep(wait)
                continue

            r.raise_for_status()
            d = r.json()

            # Title ไม่มีใน OMDB → คืน empty (ไม่ใช่ error)
            if d.get("Response") == "False":
                return empty

            # ── Parse fields ───────────────────────────────────────────────
            imdb_rating = float(d["imdbRating"]) if d.get("imdbRating", "N/A") != "N/A" else None
            imdb_votes  = int(d["imdbVotes"].replace(",", "")) if d.get("imdbVotes", "N/A") != "N/A" else None

            rt_score = None
            for source in d.get("Ratings", []):
                if source["Source"] == "Rotten Tomatoes":
                    rt_score = int(source["Value"].replace("%", ""))
                    break

            mc = d.get("Metascore", "N/A")
            metacritic_score = int(mc) if mc not in ("N/A", None) else None

            bo = d.get("BoxOffice", "N/A")
            omdb_box_office = (
                int(bo.replace("$", "").replace(",", "")) if bo not in ("N/A", None) else None
            )

            return {
                "imdb_rating":       imdb_rating,
                "imdb_votes":        imdb_votes,
                "rt_score":          rt_score,
                "metacritic_score":  metacritic_score,
                "awards":            d.get("Awards") if d.get("Awards") != "N/A" else None,
                "omdb_box_office":   omdb_box_office,
            }

        except PermissionError:
            raise   # 401 → หยุดทันที ไม่ retry
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
            wait = 5 * attempt   # 5s → 10s → 15s
            if attempt < MAX_RETRIES:
                print(f"⏳ OMDB timeout ({imdb_id}) attempt {attempt}/{MAX_RETRIES}, retry in {wait}s...")
                time.sleep(wait)
            else:
                print(f"⚠️  OMDB skipped {imdb_id} after {MAX_RETRIES} timeouts")
                return empty
        except Exception as e:
            print(f"⚠️  OMDB error for {imdb_id}: {e}")
            return empty

    return empty


# ─────────────────────────────────────────────
# TASK 1: ดึงข้อมูลจาก TMDB (เหมือนเดิม)
# ─────────────────────────────────────────────
def fetch_tmdb_netflix():
    os.makedirs("/tmp/netflix_raw", exist_ok=True)

    def fetch_list(media_type: str) -> pd.DataFrame:
        rows = []
        for page in range(1, MAX_PAGES + 1):
            data = tmdb_get(f"/discover/{media_type}", {
                "with_watch_providers": NETFLIX_PROVIDER_ID,
                "watch_region": REGION,
                "sort_by": "popularity.desc",
                "page": page,
            })
            rows.extend(data.get("results", []))
            if page >= data.get("total_pages", 1):
                break
            time.sleep(0.25)
        return pd.DataFrame(rows)

    def fetch_details(ids: list, media_type: str):
        details, credits_rows, keyword_rows, companies_rows = [], [], [], []

        for tid in ids:
            try:
                d = tmdb_get(f"/{media_type}/{tid}", {
                    "append_to_response": (
                        "credits,keywords,videos,"
                        "release_dates,content_ratings,"
                        "external_ids,"
                        "watch/providers"
                    )
                })

                safe_list = lambda key, sub: [x[sub] for x in d.get(key, []) if sub in x]

                if media_type == "movie":
                    us_release = next(
                        (r for r in d.get("release_dates", {}).get("results", [])
                         if r["iso_3166_1"] == "US"), {}
                    )
                    us_cert = next(
                        (rel.get("certification") for rel in us_release.get("release_dates", [])
                         if rel.get("certification")), None
                    )
                    trailers = [v for v in d.get("videos", {}).get("results", [])
                                if v.get("type") == "Trailer" and v.get("site") == "YouTube"]
                    ext = d.get("external_ids", {})
                    us_providers = d.get("watch/providers", {}).get("results", {}).get("US", {})
                    stream_names = [p["provider_name"] for p in us_providers.get("flatrate", [])]

                    details.append({
                        "id":                   d["id"],
                        "title":                d.get("title"),
                        "original_title":       d.get("original_title"),
                        "overview":             d.get("overview"),
                        "tagline":              d.get("tagline"),
                        "release_date":         d.get("release_date"),
                        "runtime_min":          d.get("runtime"),
                        "status":               d.get("status"),
                        "budget_usd":           d.get("budget"),
                        "revenue_usd":          d.get("revenue"),
                        "vote_average":         d.get("vote_average"),
                        "vote_count":           d.get("vote_count"),
                        "popularity":           d.get("popularity"),
                        "original_language":    d.get("original_language"),
                        "genres":               [g["name"] for g in d.get("genres", [])],
                        "production_countries": [c["name"] for c in d.get("production_countries", [])],
                        "spoken_languages":     [l["name"] for l in d.get("spoken_languages", [])],
                        "adult":                d.get("adult"),
                        "imdb_id":              ext.get("imdb_id"),
                        "wikidata_id":          ext.get("wikidata_id"),
                        "collection_id":        d.get("belongs_to_collection", {}).get("id")   if d.get("belongs_to_collection") else None,
                        "collection_name":      d.get("belongs_to_collection", {}).get("name") if d.get("belongs_to_collection") else None,
                        "production_companies": [c["name"] for c in d.get("production_companies", [])],
                        "us_certification":     us_cert,
                        "has_trailer":          len(trailers) > 0,
                        "trailer_count":        len(trailers),
                        "trailer_youtube_key":  trailers[0].get("key") if trailers else None,
                        "streaming_providers":  stream_names,
                        "poster_url":           TMDB_IMG_BASE + d["poster_path"] if d.get("poster_path") else None,
                        "backdrop_url":         TMDB_IMG_BASE + d["backdrop_path"] if d.get("backdrop_path") else None,
                        "homepage":             d.get("homepage"),
                        "is_franchise":         d.get("belongs_to_collection") is not None,
                    })

                else:
                    ratings = d.get("content_ratings", {}).get("results", [])
                    us_rating = next(
                        (r["rating"] for r in ratings if r["iso_3166_1"] == "US"), None
                    )
                    ext = d.get("external_ids", {})
                    created_by = [c.get("name") for c in d.get("created_by", []) if c.get("name")]
                    networks = [n.get("name") for n in d.get("networks", []) if n.get("name")]
                    run_times = d.get("episode_run_time", [])
                    avg_ep_runtime = int(sum(run_times) / len(run_times)) if run_times else None
                    last_ep = d.get("last_episode_to_air", {}) or {}
                    next_ep = d.get("next_episode_to_air", {}) or {}
                    trailers = [v for v in d.get("videos", {}).get("results", [])
                                if v.get("type") == "Trailer" and v.get("site") == "YouTube"]
                    us_providers = d.get("watch/providers", {}).get("results", {}).get("US", {})
                    stream_names = [p["provider_name"] for p in us_providers.get("flatrate", [])]

                    details.append({
                        "id":                   d["id"],
                        "name":                 d.get("name"),
                        "original_name":        d.get("original_name"),
                        "overview":             d.get("overview"),
                        "tagline":              d.get("tagline"),
                        "first_air_date":       d.get("first_air_date"),
                        "last_air_date":        d.get("last_air_date"),
                        "status":               d.get("status"),
                        "type":                 d.get("type"),
                        "number_of_seasons":    d.get("number_of_seasons"),
                        "number_of_episodes":   d.get("number_of_episodes"),
                        "vote_average":         d.get("vote_average"),
                        "vote_count":           d.get("vote_count"),
                        "popularity":           d.get("popularity"),
                        "original_language":    d.get("original_language"),
                        "genres":               [g["name"] for g in d.get("genres", [])],
                        "origin_country":       d.get("origin_country"),
                        "us_content_rating":    us_rating,
                        "in_production":        d.get("in_production"),
                        "imdb_id":              ext.get("imdb_id"),
                        "tvdb_id":              ext.get("tvdb_id"),
                        "freebase_id":          ext.get("freebase_id"),
                        "created_by":           created_by,
                        "networks":             networks,
                        "production_companies": [c["name"] for c in d.get("production_companies", [])],
                        "spoken_languages":     [l["name"] for l in d.get("spoken_languages", [])],
                        "avg_episode_runtime":  avg_ep_runtime,
                        "last_episode_name":    last_ep.get("name"),
                        "last_episode_date":    last_ep.get("air_date"),
                        "last_episode_season":  last_ep.get("season_number"),
                        "next_episode_name":    next_ep.get("name"),
                        "next_episode_date":    next_ep.get("air_date"),
                        "has_trailer":          len(trailers) > 0,
                        "trailer_youtube_key":  trailers[0].get("key") if trailers else None,
                        "streaming_providers":  stream_names,
                        "poster_url":           TMDB_IMG_BASE + d["poster_path"]   if d.get("poster_path")   else None,
                        "backdrop_url":         TMDB_IMG_BASE + d["backdrop_path"] if d.get("backdrop_path") else None,
                        "homepage":             d.get("homepage"),
                    })

                # CREDITS
                for actor in d.get("credits", {}).get("cast", [])[:20]:
                    credits_rows.append({
                        "title_id":             d["id"],
                        "media_type":           media_type,
                        "role":                 "cast",
                        "name":                 actor.get("name"),
                        "original_name":        actor.get("original_name"),
                        "character":            actor.get("character"),
                        "order":                actor.get("order"),
                        "gender":               actor.get("gender"),
                        "popularity":           actor.get("popularity"),
                        "known_for_department": actor.get("known_for_department"),
                        "profile_url":          TMDB_IMG_BASE + actor["profile_path"] if actor.get("profile_path") else None,
                        "credit_id":            actor.get("credit_id"),
                    })

                for crew in d.get("credits", {}).get("crew", []):
                    if crew.get("job") in ("Director", "Producer", "Executive Producer",
                                           "Screenplay", "Writer", "Creator", "Story"):
                        credits_rows.append({
                            "title_id":             d["id"],
                            "media_type":           media_type,
                            "role":                 "crew",
                            "name":                 crew.get("name"),
                            "original_name":        crew.get("original_name"),
                            "character":            crew.get("job"),
                            "department":           crew.get("department"),
                            "gender":               crew.get("gender"),
                            "popularity":           crew.get("popularity"),
                            "known_for_department": crew.get("known_for_department"),
                            "profile_url":          TMDB_IMG_BASE + crew["profile_path"] if crew.get("profile_path") else None,
                            "credit_id":            crew.get("credit_id"),
                        })

                # KEYWORDS
                kw_key = "keywords" if media_type == "movie" else "results"
                for kw in d.get("keywords", {}).get(kw_key, []):
                    keyword_rows.append({
                        "title_id":   d["id"],
                        "media_type": media_type,
                        "keyword":    kw["name"],
                        "keyword_id": kw["id"],
                    })

                # PRODUCTION COMPANIES
                for co in d.get("production_companies", []):
                    companies_rows.append({
                        "title_id":       d["id"],
                        "media_type":     media_type,
                        "company_id":     co.get("id"),
                        "company_name":   co.get("name"),
                        "origin_country": co.get("origin_country"),
                        "logo_url":       TMDB_IMG_BASE + co["logo_path"] if co.get("logo_path") else None,
                    })

            except Exception as e:
                print(f"⚠️  Skip {media_type}/{tid}: {e}")

            time.sleep(0.26)

        return (
            pd.DataFrame(details),
            pd.DataFrame(credits_rows),
            pd.DataFrame(keyword_rows),
            pd.DataFrame(companies_rows),
        )

    print("📥 Fetching Netflix movie list...")
    movies_list = fetch_list("movie")
    print(f"   → {len(movies_list)} movies found")

    print("📥 Fetching Netflix TV show list...")
    tv_list = fetch_list("tv")
    print(f"   → {len(tv_list)} TV shows found")

    print("🔍 Fetching movie details + credits...")
    movie_ids = movies_list["id"].dropna().astype(int).tolist()
    movies_detail, movie_credits, movie_keywords, movie_companies = fetch_details(movie_ids, "movie")

    print("🔍 Fetching TV show details + credits...")
    tv_ids = tv_list["id"].dropna().astype(int).tolist()
    tv_detail, tv_credits, tv_keywords, tv_companies = fetch_details(tv_ids, "tv")

    movies_detail.to_csv("/tmp/netflix_raw/movies.csv",   index=False)
    tv_detail    .to_csv("/tmp/netflix_raw/tv_shows.csv", index=False)

    credits   = pd.concat([movie_credits,   tv_credits],   ignore_index=True)
    keywords  = pd.concat([movie_keywords,  tv_keywords],  ignore_index=True)
    companies = pd.concat([movie_companies, tv_companies], ignore_index=True)

    credits  .to_csv("/tmp/netflix_raw/credits.csv",   index=False)
    keywords .to_csv("/tmp/netflix_raw/keywords.csv",  index=False)
    companies.to_csv("/tmp/netflix_raw/companies.csv", index=False)

    print("✅ Raw data saved to /tmp/netflix_raw/")
    print(f"   Movies: {len(movies_detail)} | TV: {len(tv_detail)} "
          f"| Credits: {len(credits)} | Keywords: {len(keywords)} | Companies: {len(companies)}")


# ─────────────────────────────────────────────
# TASK 2 (NEW): OMDB Enrichment
# ดึง IMDb votes (viewership proxy), RT score, Metacritic ─
# ─────────────────────────────────────────────
def fetch_omdb_enrichment():
    """
    อ่าน imdb_id จาก movies.csv และ tv_shows.csv
    → ดึงข้อมูลจาก OMDB API
    → บันทึก omdb_enrichment.csv

    Fields ที่ได้:
    - imdb_id          : FK เชื่อมกับ movies/tv
    - imdb_rating      : IMDb weighted average (0–10)
    - imdb_votes       : จำนวนคนที่ vote บน IMDb ← BEST viewership proxy
    - rt_score         : Rotten Tomatoes critic score (0–100)
    - metacritic_score : Metacritic score (0–100)
    - awards           : ข้อความรางวัลที่ได้รับ เช่น "Won 3 Oscars"
    - omdb_box_office  : Box office (movies only, USD)
    """
    os.makedirs("/tmp/netflix_raw", exist_ok=True)

    # ── Validate OMDB API key ────────────────────────────────────────────────
    # Key ต้องเป็น alphanumeric ล้วน ห้ามมี & = ? หรือ space
    import re as _re
    if not OMDB_API_KEY or not _re.match(r"^[A-Za-z0-9]{4,16}$", OMDB_API_KEY):
        raise ValueError(
            f"OMDB_API_KEY ดูเหมือนจะไม่ถูกต้อง: {OMDB_API_KEY!r}\n"
            "  Key ที่ถูกต้องมีรูปแบบ: ตัวอักษร+ตัวเลข 8 หลัก เช่น \"d4e1f0bf\"\n"
            "  สมัครฟรีได้ที่ https://www.omdbapi.com/apikey.aspx\n"
            "  แล้วเซ็ต OMDB_API_KEY ใน dag.py หรือ Airflow Variable"
        )

    # ── Preflight: ยิง 1 request ก่อนเพื่อตรวจว่า key ใช้ได้จริง ─────────────
    _test = requests.get(OMDB_BASE_URL, params={"i": "tt0111161", "apikey": OMDB_API_KEY}, timeout=8)
    if _test.status_code == 401:
        raise PermissionError(
            f"OMDB API key \"{OMDB_API_KEY}\" ถูก reject (401 Unauthorized)\n"
            "  → ตรวจสอบว่า copy key ถูกต้อง ไม่มี space หรือ & ต่อท้าย"
        )
    if _test.status_code != 200 or _test.json().get("Response") == "False":
        raise RuntimeError(f"OMDB preflight failed: {_test.status_code} / {_test.text[:200]}")
    print(f"✅ OMDB key valid — preflight passed (tt0111161: The Shawshank Redemption)")

    rows = []

    # รวม imdb_ids จากทั้ง movies และ tv
    for csv_path, media_type in [
        ("/tmp/netflix_raw/movies.csv",   "movie"),
        ("/tmp/netflix_raw/tv_shows.csv", "tv"),
    ]:
        try:
            df = pd.read_csv(csv_path)
        except FileNotFoundError:
            print(f"⚠️  {csv_path} not found, skipping")
            continue

        # Guard: 'imdb_id' อาจไม่มีถ้า TMDB ไม่ return external_ids หรือ CSV เป็น version เก่า
        if "imdb_id" not in df.columns:
            print(f"⚠️  'imdb_id' column missing in {csv_path}")
            print(f"   Available columns: {df.columns.tolist()}")
            print(f"   → Skipping OMDB enrichment for {media_type}")
            continue

        id_col = "id"
        # Guard: ถ้า 'id' column ไม่มีก็ข้ามได้เลย
        if id_col not in df.columns:
            print(f"⚠️  'id' column missing in {csv_path}, skipping")
            continue

        # กรองแถวที่ imdb_id เป็น None/NaN ออกก่อน set_index
        df_with_imdb = df.dropna(subset=["imdb_id"]).copy()
        if df_with_imdb.empty:
            print(f"⚠️  No rows with valid imdb_id in {csv_path}, skipping")
            continue

        imdb_ids = df_with_imdb["imdb_id"].unique().tolist()
        id_map   = df_with_imdb.set_index("imdb_id")[id_col].to_dict()

        print(f"🎬 Fetching OMDB for {len(imdb_ids)} {media_type}s...")

        for imdb_id in imdb_ids:
            enrichment = omdb_get(imdb_id)
            enrichment["imdb_id"]    = imdb_id
            enrichment["tmdb_id"]    = id_map.get(imdb_id)
            enrichment["media_type"] = media_type
            rows.append(enrichment)
            time.sleep(0.12)   # OMDB free tier: ~1000 req/day, ไม่ต้อง aggressive delay

    EMPTY_COLS = ["tmdb_id","media_type","imdb_id","imdb_rating",
                  "imdb_votes","rt_score","metacritic_score","awards","omdb_box_office"]
    omdb_df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=EMPTY_COLS)
    if omdb_df.empty:
        print("⚠️  No OMDB records — saving empty CSV with correct schema")
    omdb_df.to_csv("/tmp/netflix_raw/omdb_enrichment.csv", index=False)
    print(f"✅ OMDB enrichment: {len(omdb_df)} records saved")
    if not omdb_df.empty:
        print(f"   With IMDb votes: {omdb_df['imdb_votes'].notna().sum()} titles")
        print(f"   With RT score:   {omdb_df['rt_score'].notna().sum()} titles")


# ─────────────────────────────────────────────
# TASK 3 (NEW): TMDB Trending Snapshot
# ดึงรายการ trending week/day เพื่อ flag ว่า content ไหนกำลัง hot
# ─────────────────────────────────────────────
def fetch_trending_snapshot():
    """
    ดึง TMDB Trending (week window) สำหรับ movie และ tv
    → บันทึก trending.csv

    Fields:
    - tmdb_id          : TMDB id
    - media_type       : movie | tv
    - trending_rank    : อันดับใน trending list (1 = อันดับ 1)
    - trending_window  : "week" | "day"
    - popularity       : TMDB popularity ณ วันที่ดึงข้อมูล
    - snapshot_date    : วันที่ snapshot
    """
    os.makedirs("/tmp/netflix_raw", exist_ok=True)
    rows = []
    snapshot_date = datetime.utcnow().strftime("%Y-%m-%d")

    for window in ["day", "week"]:
        for media_type in ["movie", "tv"]:
            for page in range(1, 4):   # 3 pages × 20 = 60 titles per window
                data = tmdb_get(f"/trending/{media_type}/{window}", {"page": page})
                results = data.get("results", [])
                for rank, item in enumerate(results, start=(page - 1) * 20 + 1):
                    rows.append({
                        "tmdb_id":         item["id"],
                        "media_type":      media_type,
                        "trending_rank":   rank,
                        "trending_window": window,
                        "popularity":      item.get("popularity"),
                        "vote_average":    item.get("vote_average"),
                        "vote_count":      item.get("vote_count"),
                        "snapshot_date":   snapshot_date,
                    })
                if page >= data.get("total_pages", 1):
                    break
                time.sleep(0.2)

    trending_df = pd.DataFrame(rows)
    trending_df.to_csv("/tmp/netflix_raw/trending.csv", index=False)
    print(f"✅ Trending snapshot: {len(trending_df)} records")
    print(f"   Snapshot date: {snapshot_date}")


# ─────────────────────────────────────────────
# TASK 4 (NEW): ดึง Season-level data สำหรับ TV shows
# เพื่อวิเคราะห์ว่า season ไหน popular ที่สุด
# ─────────────────────────────────────────────
def fetch_tv_seasons():
    """
    สำหรับ TV shows ที่มี imdb_id — ดึง season-level episode counts และ air dates
    ใช้สำหรับ timeline analysis และ audience retention estimation
    """
    os.makedirs("/tmp/netflix_raw", exist_ok=True)

    try:
        tv_df = pd.read_csv("/tmp/netflix_raw/tv_shows.csv")
    except FileNotFoundError:
        print("⚠️  tv_shows.csv not found")
        return

    season_rows = []

    # ดึงเฉพาะ shows ที่มี >= 2 seasons เพื่อ retention analysis
    multi_season = tv_df[tv_df["number_of_seasons"].fillna(0).astype(float) >= 2]
    print(f"📺 Fetching season details for {len(multi_season)} multi-season shows...")

    for _, row in multi_season.iterrows():
        show_id       = int(row["id"])
        num_seasons   = int(row.get("number_of_seasons", 0) or 0)
        for season_num in range(1, num_seasons + 1):
            try:
                s = tmdb_get(f"/tv/{show_id}/season/{season_num}")
                season_rows.append({
                    "show_id":         show_id,
                    "season_number":   season_num,
                    "season_name":     s.get("name"),
                    "air_date":        s.get("air_date"),
                    "episode_count":   len(s.get("episodes", [])),
                    "overview":        s.get("overview"),
                    "vote_average":    s.get("vote_average"),
                    "poster_url":      TMDB_IMG_BASE + s["poster_path"] if s.get("poster_path") else None,
                })
                time.sleep(0.25)
            except Exception as e:
                print(f"⚠️  Skip show {show_id} season {season_num}: {e}")

    seasons_df = pd.DataFrame(season_rows)
    seasons_df.to_csv("/tmp/netflix_raw/tv_seasons.csv", index=False)
    print(f"✅ TV Seasons: {len(seasons_df)} season records saved")


# ─────────────────────────────────────────────
# TASK 5: Upload to Hugging Face
# ─────────────────────────────────────────────
def upload_to_huggingface():
    api = HfApi()
    api.upload_folder(
        folder_path="/tmp/output_parquet/",
        repo_id=HF_REPO_ID,
        repo_type="dataset",
        token=HF_TOKEN,
    )
    print("✅ Uploaded to Hugging Face successfully!")


# ─────────────────────────────────────────────
# DAG DEFINITION
# ─────────────────────────────────────────────
with DAG(
    dag_id="netflix_tmdb_to_hf_pipeline",
    start_date=datetime(2024, 1, 1),
    schedule_interval="@weekly",
    catchup=False,
    tags=["netflix", "tmdb", "data-engineering"],
) as dag:

    fetch_task = PythonOperator(
        task_id="fetch_tmdb_netflix",
        python_callable=fetch_tmdb_netflix,
    )

    # NEW: OMDB enrichment (viewership proxy + critic scores)
    omdb_task = PythonOperator(
        task_id="fetch_omdb_enrichment",
        python_callable=fetch_omdb_enrichment,
    )

    # NEW: TMDB trending snapshot
    trending_task = PythonOperator(
        task_id="fetch_trending_snapshot",
        python_callable=fetch_trending_snapshot,
    )

    # NEW: TV Season details
    seasons_task = PythonOperator(
        task_id="fetch_tv_seasons",
        python_callable=fetch_tv_seasons,
    )

    pyspark_task = BashOperator(
        task_id="run_pyspark_cleaning",
        bash_command="python /opt/airflow/dags/pyspark_job.py",
    )

    upload_task = PythonOperator(
        task_id="upload_to_hf",
        python_callable=upload_to_huggingface,
    )

    # Pipeline flow:
    # fetch_tmdb → [omdb, trending, seasons] → pyspark → upload
    fetch_task >> [omdb_task, trending_task, seasons_task] >> pyspark_task >> upload_task