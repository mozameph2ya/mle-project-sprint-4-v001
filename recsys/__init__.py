"""Подготовка данных и офлайн-рекомендации для музыкального каталога."""

DATA_FILES = ("items.parquet", "events.parquet")
TOP_K = 20
RECOMMENDATION_FILES = (
    "top_popular.parquet",
    "personal_als.parquet",
    "similar.parquet",
    "recommendations.parquet",
)
