"""Расчёт, сохранение и оценка рекомендаций на временном тесте."""

import json
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from recsys import RECOMMENDATION_FILES as FILES
from recsys.data import parquet_writer, write_table
from recsys.models import (
    FEATURES,
    QUERY_BATCH,
    TOP_K,
    ALSRecommendations,
    RankingFeatures,
    rerank,
    sparse_values,
    train_ranker,
)
from recsys.split import TEST_START, VALIDATION_START, temporal_split

METHODS = ("Топ популярных", "ALS", "Ранжирование")
DEFAULT_THREADS = max(1, min(12, (os.cpu_count() or 2) - 2))
K = TOP_K


def track_ids(items: pa.Table) -> np.ndarray:
    return items["track_id"].combine_chunks().to_numpy()


def slate_schema(key: str) -> pa.Schema:
    return pa.schema(
        [
            (key, pa.int32()),
            ("track_ids", pa.list_(pa.int32())),
            ("scores", pa.list_(pa.float32())),
        ]
    )


def slate_batch(
    schema: pa.Schema,
    keys: np.ndarray,
    indices: np.ndarray,
    scores: np.ndarray,
    ids: np.ndarray,
) -> pa.RecordBatch:
    valid = indices >= 0
    counts = valid.sum(axis=1)
    offsets = pa.array(np.r_[0, np.cumsum(counts)], type=pa.int32())
    return pa.RecordBatch.from_arrays(
        [
            pa.array(keys, type=pa.int32()),
            pa.ListArray.from_arrays(
                offsets, pa.array(ids[indices[valid]], type=pa.int32())
            ),
            pa.ListArray.from_arrays(
                offsets, pa.array(scores[valid], type=pa.float32())
            ),
        ],
        schema=schema,
    )


class RankingMetrics:
    def __init__(self, novelty: np.ndarray):
        self.novelty = novelty
        self.recommended = np.zeros(len(novelty), dtype=bool)
        self.users = 0
        self.positions = 0
        self.hit_count = 0
        self.recall = 0.0
        self.novelty_bits = 0.0

    def add(self, users: np.ndarray, slate: np.ndarray, test) -> None:
        target_count = test.indptr[users + 1] - test.indptr[users]
        evaluated = target_count > 0
        if not evaluated.any():
            return
        slate = slate[evaluated]
        relevant = sparse_values(test, users[evaluated], slate) > 0
        hits = relevant.sum(axis=1)
        items = slate[slate >= 0]
        self.users += len(slate)
        self.positions += len(items)
        self.hit_count += int(hits.sum())
        self.recall += float((hits / target_count[evaluated]).sum())
        self.novelty_bits += float(self.novelty[items].sum())
        self.recommended[items] = True

    def result(self) -> dict:
        return {
            f"recall@{K}": self.recall / self.users if self.users else 0.0,
            f"precision@{K}": self.hit_count / (self.users * K) if self.users else 0.0,
            f"coverage@{K}": float(self.recommended.mean()),
            f"novelty@{K}, бит": self.novelty_bits / self.positions
            if self.positions
            else 0.0,
            "пользователей": self.users,
            "доля заполненных позиций": self.positions / (self.users * K)
            if self.users
            else 0.0,
        }


def fit_ranking(data: Path, items: pa.Table, threads: int):
    split = temporal_split(
        data / "events.parquet", track_ids(items), VALIDATION_START, TEST_START
    )
    print("Обучение ALS для недели ранжирования", flush=True)
    als = ALSRecommendations(split.history, threads)
    print("Обучение CatBoostRanker", flush=True)
    ranker, stats = train_ranker(items, als, split.relevant, threads)
    return ranker, {
        "разбиение": split.stats,
        "обучение": stats,
        "признаки": list(FEATURES),
    }


def write_recommendations(
    data: Path, destination: Path, items: pa.Table, ranker, threads: int
) -> dict:
    ids = track_ids(items)
    split = temporal_split(data / "events.parquet", ids, TEST_START)
    print("Обучение ALS на полной истории до 16 декабря", flush=True)
    als = ALSRecommendations(split.history, threads)
    popular = als.popular[:K]
    write_table(
        destination / FILES[0],
        pa.table(
            {
                "track_id": pa.array(ids[popular], type=pa.int32()),
                "listeners": pa.array(als.item_listeners[popular], type=pa.int32()),
                "rank": pa.array(np.arange(1, len(popular) + 1), type=pa.int32()),
            }
        ),
    )

    features = RankingFeatures(items, als)
    novelty = -np.log2((als.item_listeners + 1) / (len(als.warm_users) + 2))
    metrics = {method: RankingMetrics(novelty) for method in METHODS}
    schema = slate_schema("user_id")
    print("Запись персональных рекомендаций и оценка на тесте", flush=True)
    with (
        parquet_writer(destination / FILES[1], schema) as personal_writer,
        parquet_writer(destination / FILES[3], schema) as final_writer,
        threadpool_limits(limits=1, user_api="blas"),
    ):
        for start in range(0, len(als.warm_users), QUERY_BATCH):
            users = als.warm_users[start : start + QUERY_BATCH]
            candidates, scores = als.personalized(users)
            als_slate, als_score = candidates[:, :K], scores[:, :K]
            pool = als.ranking_candidates(users, candidates)
            final, final_score = rerank(ranker, features, users, pool)
            personal_writer.write_batch(
                slate_batch(schema, users, als_slate, als_score, ids)
            )
            final_writer.write_batch(
                slate_batch(schema, users, final, final_score, ids)
            )
            for method, slate in zip(
                METHODS,
                (
                    np.broadcast_to(popular, (len(users), len(popular))),
                    als_slate,
                    final,
                ),
            ):
                metrics[method].add(users, slate, split.relevant)
            if start % (50 * QUERY_BATCH) == 0:
                print(
                    f"Пользователи: {start + len(users):,}/{len(als.warm_users):,}",
                    flush=True,
                )

    print("Поиск похожих треков", flush=True)
    schema = slate_schema("track_id")
    with parquet_writer(destination / FILES[2], schema) as writer:
        for count, (tracks, neighbors, scores) in enumerate(als.similar_batches()):
            writer.write_batch(slate_batch(schema, ids[tracks], neighbors, scores, ids))
            if count % 50 == 0:
                found = min((count + 1) * QUERY_BATCH, len(als.warm_items))
                print(f"Треки: {found:,}/{len(als.warm_items):,}", flush=True)

    return {
        "разбиение": split.stats,
        "треков каталога": len(ids),
        "треков с историей": len(als.warm_items),
        "метрики": {method: metric.result() for method, metric in metrics.items()},
        "файлы": {
            name: pq.ParquetFile(destination / name).metadata.num_rows for name in FILES
        },
    }


def write_report(destination: Path, ranking: dict, evaluation: dict) -> Path:
    path = destination / "metrics.json"
    path.write_text(
        json.dumps(
            {"ранжирование": ranking, "тест": evaluation}, ensure_ascii=False, indent=2
        )
        + "\n",
        encoding="utf-8",
    )
    return path
