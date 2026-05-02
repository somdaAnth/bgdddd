from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql import Window
from pyspark.sql.types import ArrayType, StringType, IntegerType
import ast, os

spark = SparkSession.builder.appName("NetflixCleaning").getOrCreate()
os.makedirs("/tmp/output_parquet", exist_ok=True)


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def parse_list_col(df, col):
    """แปลง "['Action', 'Drama']" string → array<string>"""
    udf_parse = F.udf(
        lambda s: ast.literal_eval(s) if s and s.startswith("[") else [],
        ArrayType(StringType())
    )
    return df.withColumn(col, udf_parse(F.col(col)))


def safe_cast_int(df, col):
    return df.withColumn(col, F.col(col).cast(IntegerType()))


def clean_url(df, col):
    """'None' string → null จริง"""
    return df.withColumn(col, F.when(F.col(col) == "None", None).otherwise(F.col(col)))


# ─────────────────────────────────────────────
# LOAD OMDB ENRICHMENT  (NEW)
# imdb_votes คือ viewership proxy ที่ดีที่สุดที่หาได้จาก public API
# ─────────────────────────────────────────────
omdb = (
    spark.read.csv("/tmp/netflix_raw/omdb_enrichment.csv", header=True, inferSchema=True)
    .select(
        F.col("tmdb_id").cast("integer").alias("tmdb_id"),
        F.col("media_type"),
        F.col("imdb_id"),
        F.col("imdb_rating").cast("double").alias("imdb_rating"),
        F.col("imdb_votes").cast("integer").alias("imdb_votes"),    # ← viewership proxy
        F.col("rt_score").cast("integer").alias("rt_score"),
        F.col("metacritic_score").cast("integer").alias("metacritic_score"),
        F.col("awards"),
        F.col("omdb_box_office").cast("long").alias("omdb_box_office"),
    )
    .dropDuplicates(["tmdb_id", "media_type"])
)

# ─────────────────────────────────────────────
# LOAD TRENDING SNAPSHOT  (NEW)
# ─────────────────────────────────────────────
trending_raw = spark.read.csv(
    "/tmp/netflix_raw/trending.csv", header=True, inferSchema=True
)

# เก็บ best rank ต่อ title (week window ถือว่า reliable ที่สุด)
trending = (
    trending_raw
    .filter(F.col("trending_window") == "week")
    .groupBy("tmdb_id", "media_type")
    .agg(
        F.min("trending_rank").alias("best_weekly_rank"),
        F.max("popularity").alias("peak_popularity"),
        F.first("snapshot_date").alias("trending_snapshot_date"),
    )
    .withColumn("is_trending_top10",  F.col("best_weekly_rank") <= 10)
    .withColumn("is_trending_top50",  F.col("best_weekly_rank") <= 50)
)


# ─────────────────────────────────────────────
# 1. MOVIES
# ─────────────────────────────────────────────
movies = spark.read.csv("/tmp/netflix_raw/movies.csv", header=True, inferSchema=True)

movies = (movies
    .dropDuplicates(["id"])
    .dropna(subset=["id", "title"])

    # ── Date / time
    .withColumn("release_year",    F.year(F.to_date("release_date")))
    .withColumn("release_month",   F.month(F.to_date("release_date")))
    .withColumn("release_quarter", F.quarter(F.to_date("release_date")))
    .withColumn("release_decade",                                                 # NEW
        (F.floor(F.year(F.to_date("release_date")) / 10) * 10).cast("integer")
    )

    # ── Financials
    .withColumn("budget_usd",   F.col("budget_usd").cast("long"))
    .withColumn("revenue_usd",  F.col("revenue_usd").cast("long"))
    .withColumn("profit_usd",
        F.when(
            (F.col("revenue_usd") > 0) & (F.col("budget_usd") > 0),
            F.col("revenue_usd") - F.col("budget_usd")
        ).otherwise(None)
    )
    .withColumn("roi",
        F.when(F.col("budget_usd") > 0,
               F.round(F.col("revenue_usd") / F.col("budget_usd"), 4)
        ).otherwise(None)
    )
    .withColumn("is_profitable",
        F.when(F.col("profit_usd") > 0, True)
         .when(F.col("profit_usd").isNotNull(), False)
         .otherwise(None)
    )

    # ── Numeric casts
    .withColumn("runtime_min",   F.col("runtime_min").cast("integer"))
    .withColumn("vote_count",    F.col("vote_count").cast("integer"))
    .withColumn("vote_average",  F.round(F.col("vote_average").cast("double"), 2))
    .withColumn("popularity",    F.round(F.col("popularity").cast("double"), 4))
    .withColumn("trailer_count", F.col("trailer_count").cast("integer"))
    .withColumn("collection_id", F.col("collection_id").cast("integer"))

    # ── Booleans
    .withColumn("adult",        F.col("adult").cast("boolean"))
    .withColumn("has_trailer",  F.col("has_trailer").cast("boolean"))
    .withColumn("is_franchise", F.col("is_franchise").cast("boolean"))

    # ── URL cleanup
    .transform(lambda df: clean_url(df, "poster_url"))
    .transform(lambda df: clean_url(df, "backdrop_url"))
    .transform(lambda df: clean_url(df, "homepage"))
    .transform(lambda df: clean_url(df, "trailer_youtube_key"))

    # ── Rating bucket
    .withColumn("rating_bucket",
        F.when(F.col("vote_average") >= 8.0, "Excellent")
         .when(F.col("vote_average") >= 7.0, "Good")
         .when(F.col("vote_average") >= 5.5, "Average")
         .when(F.col("vote_average").isNotNull(), "Poor")
         .otherwise(None)
    )

    # ── Budget tier
    .withColumn("budget_tier",
        F.when(F.col("budget_usd") >= 150_000_000, "Blockbuster")
         .when(F.col("budget_usd") >= 50_000_000,  "Major")
         .when(F.col("budget_usd") >= 10_000_000,  "Mid-range")
         .when(F.col("budget_usd") > 0,             "Low-budget")
         .otherwise(None)
    )

    # ── Runtime tier (NEW)
    .withColumn("runtime_tier",
        F.when(F.col("runtime_min") >= 150, "Epic (2.5h+)")
         .when(F.col("runtime_min") >= 120, "Long (2h+)")
         .when(F.col("runtime_min") >= 90,  "Standard (1.5-2h)")
         .when(F.col("runtime_min").isNotNull(), "Short (<1.5h)")
         .otherwise(None)
    )
)

# Parse list columns
for col in ["genres", "production_countries", "spoken_languages",
            "production_companies", "streaming_providers"]:
    if col in movies.columns:
        movies = parse_list_col(movies, col)

# ── Join OMDB (NEW) ─────────────────────────
movies_omdb = omdb.filter(F.col("media_type") == "movie").drop("media_type")
movies = movies.join(
    movies_omdb.select(
        F.col("tmdb_id"),
        "imdb_rating", "imdb_votes", "rt_score",
        "metacritic_score", "awards", "omdb_box_office",
    ),
    movies["id"] == movies_omdb["tmdb_id"],
    how="left",
).drop("tmdb_id")

# ── Join Trending (NEW) ─────────────────────
movies_trending = trending.filter(F.col("media_type") == "movie").drop("media_type")
movies = movies.join(
    movies_trending.select(
        F.col("tmdb_id"),
        "best_weekly_rank", "peak_popularity",
        "is_trending_top10", "is_trending_top50",
    ),
    movies["id"] == movies_trending["tmdb_id"],
    how="left",
).drop("tmdb_id")

# ── Viewership & Engagement Metrics (NEW) ───
movies = (movies

    # IMDb votes tier: คนที่ vote บน IMDb ส่วนใหญ่ = คนที่ดูจบ
    .withColumn("imdb_votes_tier",
        F.when(F.col("imdb_votes") >= 1_000_000, "Mega (1M+)")
         .when(F.col("imdb_votes") >= 500_000,   "Hit (500K+)")
         .when(F.col("imdb_votes") >= 100_000,   "Popular (100K+)")
         .when(F.col("imdb_votes") >= 10_000,    "Moderate (10K+)")
         .when(F.col("imdb_votes").isNotNull(),  "Niche (<10K)")
         .otherwise(None)
    )

    # TMDB popularity tier
    .withColumn("popularity_tier",
        F.when(F.col("popularity") >= 500,  "Viral")
         .when(F.col("popularity") >= 100,  "Popular")
         .when(F.col("popularity") >= 30,   "Moderate")
         .when(F.col("popularity").isNotNull(), "Niche")
         .otherwise(None)
    )

    # Audience engagement score: composite metric (0–100)
    # = weighted sum ของ popularity (normalized), vote_count, imdb_rating
    # สูตร: 40% TMDB popularity + 30% vote weight + 30% rating weight
    .withColumn("vote_weight",
        F.when(F.col("vote_count") > 0,
               F.least(F.col("vote_count") / 5000.0 * 10, F.lit(10.0))
        ).otherwise(0.0)
    )
    .withColumn("popularity_norm",
        F.when(F.col("popularity") > 0,
               F.least(F.col("popularity") / 200.0 * 10, F.lit(10.0))
        ).otherwise(0.0)
    )
    .withColumn("audience_engagement_score",
        F.round(
            (F.col("popularity_norm") * 0.4 +
             F.col("vote_weight")     * 0.3 +
             F.coalesce(F.col("imdb_rating"), F.col("vote_average")) * 0.3),
            2
        )
    )
    .drop("vote_weight", "popularity_norm")

    # Critic vs Audience divergence (NEW)
    # ถ้า RT สูงแต่ TMDB ต่ำ = critics love it, audiences don't (หรือกลับกัน)
    .withColumn("critic_audience_gap",
        F.when(
            F.col("rt_score").isNotNull() & F.col("vote_average").isNotNull(),
            F.round(
                (F.col("rt_score") / 10.0) - F.col("vote_average"), 2
            )
        ).otherwise(None)
    )
    .withColumn("critic_audience_verdict",
        F.when(F.col("critic_audience_gap") > 1.5,  "Critics Favorite")
         .when(F.col("critic_audience_gap") < -1.5, "Audience Favorite")
         .when(F.col("critic_audience_gap").isNotNull(), "Consensus")
         .otherwise(None)
    )

    # Awards indicator (NEW)
    .withColumn("has_awards",
        F.when(
            F.col("awards").isNotNull() &
            ~F.col("awards").contains("N/A") &
            (F.col("awards").contains("Won") | F.col("awards").contains("Nominated")),
            True
        ).otherwise(False)
    )
    .withColumn("won_oscar",
        F.when(
            F.col("awards").isNotNull() &
            (F.col("awards").contains("Won") & F.col("awards").contains("Oscar")),
            True
        ).otherwise(False)
    )

    # Revenue accuracy: OMDB box office vs TMDB revenue (cross-validate)
    .withColumn("revenue_verified_usd",
        F.coalesce(F.col("omdb_box_office"), F.col("revenue_usd"))
    )
)

movies.write.mode("overwrite").parquet("/tmp/output_parquet/movies.parquet")
print(f"✅ Movies: {movies.count()} rows | columns: {len(movies.columns)}")


# ─────────────────────────────────────────────
# 2. TV SHOWS
# ─────────────────────────────────────────────
tv = spark.read.csv("/tmp/netflix_raw/tv_shows.csv", header=True, inferSchema=True)

tv = (tv
    .dropDuplicates(["id"])
    .dropna(subset=["id", "name"])

    # ── Dates
    .withColumn("first_air_year",    F.year(F.to_date("first_air_date")))
    .withColumn("first_air_month",   F.month(F.to_date("first_air_date")))
    .withColumn("last_air_year",     F.year(F.to_date("last_air_date")))
    .withColumn("last_episode_date", F.to_date("last_episode_date"))
    .withColumn("next_episode_date", F.to_date("next_episode_date"))
    .withColumn("first_air_decade",                                               # NEW
        (F.floor(F.year(F.to_date("first_air_date")) / 10) * 10).cast("integer")
    )

    # ── Lifespan
    .withColumn("years_on_air",
        F.when(
            F.col("first_air_year").isNotNull() & F.col("last_air_year").isNotNull(),
            F.col("last_air_year") - F.col("first_air_year") + 1
        ).otherwise(None)
    )

    # ── Numeric casts
    .withColumn("number_of_seasons",   F.col("number_of_seasons").cast("integer"))
    .withColumn("number_of_episodes",  F.col("number_of_episodes").cast("integer"))
    .withColumn("avg_episode_runtime", F.col("avg_episode_runtime").cast("integer"))
    .withColumn("vote_count",          F.col("vote_count").cast("integer"))
    .withColumn("vote_average",        F.round(F.col("vote_average").cast("double"), 2))
    .withColumn("popularity",          F.round(F.col("popularity").cast("double"), 4))
    .withColumn("last_episode_season", F.col("last_episode_season").cast("integer"))
    .withColumn("tvdb_id",             F.col("tvdb_id").cast("integer"))

    # ── Booleans
    .withColumn("in_production", F.col("in_production").cast("boolean"))
    .withColumn("has_trailer",   F.col("has_trailer").cast("boolean"))

    # ── URL cleanup
    .transform(lambda df: clean_url(df, "poster_url"))
    .transform(lambda df: clean_url(df, "backdrop_url"))
    .transform(lambda df: clean_url(df, "homepage"))
    .transform(lambda df: clean_url(df, "trailer_youtube_key"))

    # ── Rating bucket
    .withColumn("rating_bucket",
        F.when(F.col("vote_average") >= 8.0, "Excellent")
         .when(F.col("vote_average") >= 7.0, "Good")
         .when(F.col("vote_average") >= 5.5, "Average")
         .when(F.col("vote_average").isNotNull(), "Poor")
         .otherwise(None)
    )

    # ── Show size bucket
    .withColumn("show_size",
        F.when(F.col("number_of_episodes") >= 100, "Long-running")
         .when(F.col("number_of_episodes") >= 30,  "Mid-run")
         .when(F.col("number_of_episodes") >= 10,  "Short-run")
         .when(F.col("number_of_episodes").isNotNull(), "Mini-series")
         .otherwise(None)
    )

    # ── Episode runtime tier (NEW)
    .withColumn("episode_format",
        F.when(F.col("avg_episode_runtime") >= 50, "Drama-length (50min+)")
         .when(F.col("avg_episode_runtime") >= 25, "Half-hour (25-50min)")
         .when(F.col("avg_episode_runtime").isNotNull(), "Short-form (<25min)")
         .otherwise(None)
    )

    # ── Total watch hours estimate (NEW)
    # = number_of_episodes × avg_episode_runtime (นาที) → ชั่วโมง
    .withColumn("total_content_hours",
        F.when(
            F.col("number_of_episodes").isNotNull() &
            F.col("avg_episode_runtime").isNotNull(),
            F.round(F.col("number_of_episodes") * F.col("avg_episode_runtime") / 60.0, 1)
        ).otherwise(None)
    )
)

for col in ["genres", "origin_country", "spoken_languages",
            "production_companies", "streaming_providers",
            "created_by", "networks"]:
    if col in tv.columns:
        tv = parse_list_col(tv, col)

# ── Join OMDB (NEW)
tv_omdb = omdb.filter(F.col("media_type") == "tv").drop("media_type")
tv = tv.join(
    tv_omdb.select(
        F.col("tmdb_id"),
        "imdb_rating", "imdb_votes", "rt_score",
        "metacritic_score", "awards",
    ),
    tv["id"] == tv_omdb["tmdb_id"],
    how="left",
).drop("tmdb_id")

# ── Join Trending (NEW)
tv_trending = trending.filter(F.col("media_type") == "tv").drop("media_type")
tv = tv.join(
    tv_trending.select(
        F.col("tmdb_id"),
        "best_weekly_rank", "peak_popularity",
        "is_trending_top10", "is_trending_top50",
    ),
    tv["id"] == tv_trending["tmdb_id"],
    how="left",
).drop("tmdb_id")

# ── Viewership & Engagement Metrics (NEW)
tv = (tv

    .withColumn("imdb_votes_tier",
        F.when(F.col("imdb_votes") >= 500_000,  "Mega (500K+)")
         .when(F.col("imdb_votes") >= 100_000,  "Hit (100K+)")
         .when(F.col("imdb_votes") >= 20_000,   "Popular (20K+)")
         .when(F.col("imdb_votes") >= 5_000,    "Moderate (5K+)")
         .when(F.col("imdb_votes").isNotNull(), "Niche (<5K)")
         .otherwise(None)
    )

    .withColumn("popularity_tier",
        F.when(F.col("popularity") >= 500,  "Viral")
         .when(F.col("popularity") >= 100,  "Popular")
         .when(F.col("popularity") >= 30,   "Moderate")
         .when(F.col("popularity").isNotNull(), "Niche")
         .otherwise(None)
    )

    # Votes per episode: high = ทุก episode มีคนติดตาม (engagement per episode)
    .withColumn("votes_per_episode",
        F.when(
            F.col("vote_count").isNotNull() &
            (F.col("number_of_episodes") > 0),
            F.round(F.col("vote_count") / F.col("number_of_episodes"), 1)
        ).otherwise(None)
    )

    # IMDb votes per season: proxy for season-level engagement
    .withColumn("imdb_votes_per_season",
        F.when(
            F.col("imdb_votes").isNotNull() &
            (F.col("number_of_seasons") > 0),
            F.round(F.col("imdb_votes") / F.col("number_of_seasons"), 0).cast("integer")
        ).otherwise(None)
    )

    # Audience engagement score (0–10 composite)
    .withColumn("vote_weight",
        F.when(F.col("vote_count") > 0,
               F.least(F.col("vote_count") / 2000.0 * 10, F.lit(10.0))
        ).otherwise(0.0)
    )
    .withColumn("popularity_norm",
        F.when(F.col("popularity") > 0,
               F.least(F.col("popularity") / 200.0 * 10, F.lit(10.0))
        ).otherwise(0.0)
    )
    .withColumn("audience_engagement_score",
        F.round(
            (F.col("popularity_norm") * 0.4 +
             F.col("vote_weight")     * 0.3 +
             F.coalesce(F.col("imdb_rating"), F.col("vote_average")) * 0.3),
            2
        )
    )
    .drop("vote_weight", "popularity_norm")

    # Renewal likelihood (NEW) — heuristic based on in_production + rating + popularity
    .withColumn("renewal_signal",
        F.when(
            F.col("in_production") == True, "Renewed/Ongoing"
        ).when(
            (F.col("vote_average") >= 7.5) & (F.col("popularity") >= 50), "Strong Candidate"
        ).when(
            (F.col("vote_average") >= 6.0) & (F.col("popularity") >= 20), "Possible"
        ).otherwise("Unlikely / Ended")
    )

    # Awards
    .withColumn("has_awards",
        F.when(
            F.col("awards").isNotNull() &
            (F.col("awards").contains("Won") | F.col("awards").contains("Nominated")),
            True
        ).otherwise(False)
    )
)

tv.write.mode("overwrite").parquet("/tmp/output_parquet/tv_shows.parquet")
print(f"✅ TV Shows: {tv.count()} rows | columns: {len(tv.columns)}")


# ─────────────────────────────────────────────
# 3. CREDITS
# ─────────────────────────────────────────────
credits = spark.read.csv("/tmp/netflix_raw/credits.csv", header=True, inferSchema=True)

credits = (credits
    .dropDuplicates(["title_id", "credit_id"])
    .dropna(subset=["title_id", "name"])
    .withColumn("gender",
        F.when(F.col("gender") == 1, "Female")
         .when(F.col("gender") == 2, "Male")
         .otherwise("Unknown")
    )
    .withColumn("order",      F.col("order").cast("integer"))
    .withColumn("popularity", F.round(F.col("popularity").cast("double"), 4))
    .transform(lambda df: clean_url(df, "profile_url"))
)

credits.write.mode("overwrite").parquet("/tmp/output_parquet/credits.parquet")
print(f"✅ Credits: {credits.count()} rows | columns: {len(credits.columns)}")


# ─────────────────────────────────────────────
# 4. KEYWORDS
# ─────────────────────────────────────────────
keywords = spark.read.csv("/tmp/netflix_raw/keywords.csv", header=True, inferSchema=True)

keywords = (keywords
    .dropDuplicates(["title_id", "keyword_id"])
    .dropna()
    .withColumn("keyword_id", F.col("keyword_id").cast("integer"))
    .withColumn("keyword",    F.lower(F.trim(F.col("keyword"))))
)

keywords.write.mode("overwrite").parquet("/tmp/output_parquet/keywords.parquet")
print(f"✅ Keywords: {keywords.count()} rows | columns: {len(keywords.columns)}")


# ─────────────────────────────────────────────
# 5. PRODUCTION COMPANIES
# ─────────────────────────────────────────────
companies = spark.read.csv("/tmp/netflix_raw/companies.csv", header=True, inferSchema=True)

companies = (companies
    .dropDuplicates(["title_id", "company_id"])
    .dropna(subset=["title_id", "company_id", "company_name"])
    .withColumn("company_id", F.col("company_id").cast("integer"))
    .transform(lambda df: clean_url(df, "logo_url"))
)

companies.write.mode("overwrite").parquet("/tmp/output_parquet/companies.parquet")
print(f"✅ Companies: {companies.count()} rows | columns: {len(companies.columns)}")


# ─────────────────────────────────────────────
# 6. FRANCHISE / COLLECTION SUMMARY
# ─────────────────────────────────────────────
movies_raw = spark.read.parquet("/tmp/output_parquet/movies.parquet")

franchises = (movies_raw
    .filter(F.col("collection_id").isNotNull())
    .groupBy("collection_id", "collection_name")
    .agg(
        F.count("id").alias("movie_count"),
        F.sum("revenue_usd").alias("total_revenue_usd"),
        F.sum("budget_usd").alias("total_budget_usd"),
        F.avg("vote_average").alias("avg_rating"),
        F.sum("imdb_votes").alias("total_imdb_votes"),          # NEW
        F.avg("audience_engagement_score").alias("avg_engagement"), # NEW
        F.min("release_year").alias("first_release_year"),
        F.max("release_year").alias("latest_release_year"),
        F.collect_list("title").alias("titles"),
    )
    .withColumn("franchise_roi",
        F.when(F.col("total_budget_usd") > 0,
               F.round(F.col("total_revenue_usd") / F.col("total_budget_usd"), 2)
        ).otherwise(None)
    )
    .withColumn("franchise_lifespan",                                             # NEW
        F.col("latest_release_year") - F.col("first_release_year") + 1
    )
    .orderBy(F.col("total_revenue_usd").desc())
)

franchises.write.mode("overwrite").parquet("/tmp/output_parquet/franchises.parquet")
print(f"✅ Franchises: {franchises.count()} rows | columns: {len(franchises.columns)}")


# ─────────────────────────────────────────────
# 7. TV SEASONS (NEW)
# ─────────────────────────────────────────────
try:
    tv_seasons = spark.read.csv(
        "/tmp/netflix_raw/tv_seasons.csv", header=True, inferSchema=True
    )
    tv_shows_for_seasons = spark.read.parquet("/tmp/output_parquet/tv_shows.parquet") \
        .select("id", "name", "vote_average", "popularity", "imdb_votes", "number_of_seasons")

    tv_seasons = (tv_seasons
        .dropDuplicates(["show_id", "season_number"])
        .withColumn("air_year",    F.year(F.to_date("air_date")))
        .withColumn("season_number", F.col("season_number").cast("integer"))
        .withColumn("episode_count", F.col("episode_count").cast("integer"))
        .withColumn("vote_average",  F.round(F.col("vote_average").cast("double"), 2))
        .transform(lambda df: clean_url(df, "poster_url"))

        # Join show-level engagement data
        .join(
            tv_shows_for_seasons.withColumnRenamed("id", "show_id_join"),
            F.col("show_id") == F.col("show_id_join"),
            how="left",
        ).drop("show_id_join")

        # Season position label
        .withColumn("season_position",
            F.when(F.col("season_number") == 1, "Premiere Season")
             .when(
                 F.col("season_number") == F.col("number_of_seasons"),
                 "Final Season"
             )
             .otherwise("Mid-run Season")
        )
    )

    tv_seasons.write.mode("overwrite").parquet("/tmp/output_parquet/tv_seasons.parquet")
    print(f"✅ TV Seasons: {tv_seasons.count()} rows | columns: {len(tv_seasons.columns)}")
except Exception as e:
    print(f"⚠️  tv_seasons skipped: {e}")


# ─────────────────────────────────────────────
# 8. CONTENT PERFORMANCE TABLE (NEW — KEY analytics table)
# รวม movies + tv เป็น single view สำหรับ cross-content analysis
# ─────────────────────────────────────────────
movies_perf = spark.read.parquet("/tmp/output_parquet/movies.parquet").select(
    F.col("id").alias("content_id"),
    F.lit("movie").alias("media_type"),
    F.col("title").alias("content_name"),
    F.col("release_year").alias("year"),
    F.col("genres"),
    F.col("original_language"),
    F.col("vote_average"),
    F.col("vote_count"),
    F.col("popularity"),
    F.col("imdb_rating"),
    F.col("imdb_votes"),
    F.col("rt_score"),
    F.col("metacritic_score"),
    F.col("audience_engagement_score"),
    F.col("rating_bucket"),
    F.col("popularity_tier"),
    F.col("imdb_votes_tier"),
    F.col("critic_audience_verdict"),
    F.col("best_weekly_rank"),
    F.col("is_trending_top10"),
    F.col("budget_usd"),
    F.col("revenue_usd"),
    F.col("roi"),
    F.col("is_profitable"),
    F.col("has_awards"),
    F.col("won_oscar"),
    F.col("us_certification").alias("content_rating"),
    F.col("runtime_min").alias("duration_min"),
    F.col("poster_url"),
)

tv_perf = spark.read.parquet("/tmp/output_parquet/tv_shows.parquet").select(
    F.col("id").alias("content_id"),
    F.lit("tv").alias("media_type"),
    F.col("name").alias("content_name"),
    F.col("first_air_year").alias("year"),
    F.col("genres"),
    F.col("original_language"),
    F.col("vote_average"),
    F.col("vote_count"),
    F.col("popularity"),
    F.col("imdb_rating"),
    F.col("imdb_votes"),
    F.col("rt_score"),
    F.col("metacritic_score"),
    F.col("audience_engagement_score"),
    F.col("rating_bucket"),
    F.col("popularity_tier"),
    F.col("imdb_votes_tier"),
    F.lit(None).cast("string").alias("critic_audience_verdict"),
    F.col("best_weekly_rank"),
    F.col("is_trending_top10"),
    F.lit(None).cast("long").alias("budget_usd"),
    F.lit(None).cast("long").alias("revenue_usd"),
    F.lit(None).cast("double").alias("roi"),
    F.lit(None).cast("boolean").alias("is_profitable"),
    F.col("has_awards"),
    F.lit(None).cast("boolean").alias("won_oscar"),
    F.col("us_content_rating").alias("content_rating"),
    F.col("avg_episode_runtime").alias("duration_min"),
    F.col("poster_url"),
)

content_performance = (
    movies_perf.unionByName(tv_perf)

    # Global popularity rank (rank across ALL content)
    .withColumn("global_popularity_rank",
        F.rank().over(Window.orderBy(F.col("popularity").desc()))
    )
    # Global IMDb votes rank
    .withColumn("global_imdb_votes_rank",
        F.rank().over(Window.orderBy(F.col("imdb_votes").desc()))
    )
    # Global engagement rank
    .withColumn("global_engagement_rank",
        F.rank().over(Window.orderBy(F.col("audience_engagement_score").desc()))
    )
    # Language group
    .withColumn("language_group",
        F.when(F.col("original_language") == "en", "English")
         .when(F.col("original_language").isin("ko", "ja", "zh"), "East Asian")
         .when(F.col("original_language").isin("es", "pt"), "Spanish/Portuguese")
         .when(F.col("original_language").isin("fr", "de", "it"), "European")
         .otherwise("Other")
    )
)

content_performance.write.mode("overwrite").parquet("/tmp/output_parquet/content_performance.parquet")
print(f"✅ Content Performance: {content_performance.count()} rows | columns: {len(content_performance.columns)}")


# ─────────────────────────────────────────────
# 9. GENRE PERFORMANCE SUMMARY (NEW — สำหรับ dashboard)
# วิเคราะห์ว่า genre ไหน popular / มี ROI ดีที่สุด
# ─────────────────────────────────────────────
cp = spark.read.parquet("/tmp/output_parquet/content_performance.parquet")

# Explode genres (array → row per genre)
genre_performance = (
    cp.select(
        F.explode("genres").alias("genre"),
        "media_type", "vote_average", "imdb_votes",
        "popularity", "audience_engagement_score",
        "rt_score", "roi", "year",
    )
    .groupBy("genre", "media_type")
    .agg(
        F.count("*").alias("title_count"),
        F.round(F.avg("vote_average"), 2).alias("avg_vote_average"),
        F.round(F.avg("imdb_votes"), 0).cast("integer").alias("avg_imdb_votes"),
        F.sum("imdb_votes").alias("total_imdb_votes"),           # total viewership proxy
        F.round(F.avg("popularity"), 2).alias("avg_popularity"),
        F.round(F.avg("audience_engagement_score"), 2).alias("avg_engagement"),
        F.round(F.avg("rt_score"), 1).alias("avg_rt_score"),
        F.round(F.avg("roi"), 2).alias("avg_roi"),
        F.min("year").alias("earliest_year"),
        F.max("year").alias("latest_year"),
    )
    .withColumn("genre_rank_by_votes",
        F.rank().over(
            Window.partitionBy("media_type")
                  .orderBy(F.col("total_imdb_votes").desc())
        )
    )
    .orderBy("media_type", "genre_rank_by_votes")
)

genre_performance.write.mode("overwrite").parquet("/tmp/output_parquet/genre_performance.parquet")
print(f"✅ Genre Performance: {genre_performance.count()} rows | columns: {len(genre_performance.columns)}")


# ─────────────────────────────────────────────
# 10. LANGUAGE & REGION SUMMARY (NEW)
# วิเคราะห์ global content distribution
# ─────────────────────────────────────────────
language_summary = (
    cp.groupBy("original_language", "language_group", "media_type")
    .agg(
        F.count("*").alias("title_count"),
        F.round(F.avg("vote_average"), 2).alias("avg_vote_average"),
        F.sum("imdb_votes").alias("total_imdb_votes"),
        F.round(F.avg("popularity"), 2).alias("avg_popularity"),
        F.round(F.avg("audience_engagement_score"), 2).alias("avg_engagement"),
    )
    .orderBy(F.col("total_imdb_votes").desc())
)

language_summary.write.mode("overwrite").parquet("/tmp/output_parquet/language_summary.parquet")
print(f"✅ Language Summary: {language_summary.count()} rows")


# ─────────────────────────────────────────────
# 11. TOP TALENT TABLE (NEW)
# นักแสดง/ผู้กำกับที่มี engagement สูงสุด
# ─────────────────────────────────────────────
credits_raw  = spark.read.parquet("/tmp/output_parquet/credits.parquet")
movies_eng   = movies_raw.select("id", "audience_engagement_score", "imdb_votes", "vote_average")
tv_eng       = spark.read.parquet("/tmp/output_parquet/tv_shows.parquet") \
                    .select("id", "audience_engagement_score", "imdb_votes", "vote_average")
all_eng      = movies_eng.unionByName(tv_eng)

top_talent = (
    credits_raw
    .join(all_eng, credits_raw["title_id"] == all_eng["id"], how="left")
    .drop("id")
    .groupBy("name", "role", "character")    # character = job for crew
    .agg(
        F.count("title_id").alias("title_count"),
        F.round(F.avg("audience_engagement_score"), 2).alias("avg_content_engagement"),
        F.sum("imdb_votes").alias("total_imdb_votes_across_titles"),
        F.round(F.avg("vote_average"), 2).alias("avg_content_rating"),
        F.first("profile_url").alias("profile_url"),
        F.first("gender").alias("gender"),
        F.max("popularity").alias("peak_popularity"),
    )
    .filter(F.col("title_count") >= 2)       # เฉพาะคนที่ปรากฏใน 2+ titles
    .withColumn("talent_rank_by_engagement",
        F.rank().over(
            Window.partitionBy("role")
                  .orderBy(F.col("avg_content_engagement").desc())
        )
    )
    .orderBy("role", "talent_rank_by_engagement")
)

top_talent.write.mode("overwrite").parquet("/tmp/output_parquet/top_talent.parquet")
print(f"✅ Top Talent: {top_talent.count()} rows | columns: {len(top_talent.columns)}")


# ─────────────────────────────────────────────
# 12. YEAR-OVER-YEAR TREND TABLE (NEW)
# ─────────────────────────────────────────────
yoy_trend = (
    cp.groupBy("year", "media_type")
    .agg(
        F.count("*").alias("title_count"),
        F.round(F.avg("vote_average"), 2).alias("avg_rating"),
        F.round(F.avg("imdb_votes"), 0).cast("integer").alias("avg_imdb_votes"),
        F.round(F.avg("popularity"), 2).alias("avg_popularity"),
        F.round(F.avg("audience_engagement_score"), 2).alias("avg_engagement"),
        F.sum(F.when(F.col("is_trending_top10") == True, 1).otherwise(0)).alias("trending_titles"),
        F.sum(F.when(F.col("has_awards") == True, 1).otherwise(0)).alias("awarded_titles"),
    )
    .filter(F.col("year").between(2000, 2025))
    .orderBy("year", "media_type")
)

yoy_trend.write.mode("overwrite").parquet("/tmp/output_parquet/yoy_trend.parquet")
print(f"✅ YoY Trend: {yoy_trend.count()} rows")


# ─────────────────────────────────────────────
# SUMMARY REPORT
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("🎉 PySpark cleaning complete!")
print("="*60)
tables = [
    ("movies",              "/tmp/output_parquet/movies.parquet"),
    ("tv_shows",            "/tmp/output_parquet/tv_shows.parquet"),
    ("credits",             "/tmp/output_parquet/credits.parquet"),
    ("keywords",            "/tmp/output_parquet/keywords.parquet"),
    ("companies",           "/tmp/output_parquet/companies.parquet"),
    ("franchises",          "/tmp/output_parquet/franchises.parquet"),
    ("tv_seasons",          "/tmp/output_parquet/tv_seasons.parquet"),
    ("content_performance", "/tmp/output_parquet/content_performance.parquet"),   # ★ NEW
    ("genre_performance",   "/tmp/output_parquet/genre_performance.parquet"),     # ★ NEW
    ("language_summary",    "/tmp/output_parquet/language_summary.parquet"),      # ★ NEW
    ("top_talent",          "/tmp/output_parquet/top_talent.parquet"),            # ★ NEW
    ("yoy_trend",           "/tmp/output_parquet/yoy_trend.parquet"),             # ★ NEW
]
for name, path in tables:
    try:
        df = spark.read.parquet(path)
        print(f"  {'★ ' if 'NEW' in name else '  '}{name:<22}: {df.count():>6,} rows × {len(df.columns):>2} cols")
    except Exception:
        print(f"  {name:<22}: (not generated)")

spark.stop()