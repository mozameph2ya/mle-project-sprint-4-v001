"""ALS, поиск кандидатов и признаки модели ранжирования."""

import faiss
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from catboost import CatBoostRanker, Pool
from implicit.cpu.als import AlternatingLeastSquares
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from recsys import TOP_K

RANDOM_STATE = 42
ALS_CANDIDATES = 40
POPULAR_CANDIDATES = 20
POPULAR_POOL = 200
RANKER_USERS = 40_000
QUERY_BATCH = 4096
FEATURES = ("als_score", "log_track_listeners", "artist_share", "genre_share")


def sparse_values(
    matrix: csr_matrix, rows: np.ndarray, columns: np.ndarray
) -> np.ndarray:
    """По одному значению на пару индексов, с нулём для пустого кандидата."""
    selected = matrix[np.repeat(rows, columns.shape[1]), columns.ravel().clip(min=0)]
    values = np.asarray(selected).reshape(columns.shape)
    return np.where(columns >= 0, values, 0)


def take_valid(
    indices: np.ndarray, valid: np.ndarray, limit: int
) -> tuple[np.ndarray, np.ndarray]:
    positions = np.argsort(~valid, axis=1, kind="stable")[:, :limit]
    chosen = np.take_along_axis(indices, positions, axis=1)
    return np.where(np.take_along_axis(valid, positions, axis=1), chosen, -1), positions


def neighbor_index(vectors: np.ndarray, ids: np.ndarray, *, cosine: bool = False):
    """Индекс FAISS с точным скалярным произведением внутри выбранных кластеров."""
    dimension = vectors.shape[1]
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    if cosine:
        faiss.normalize_L2(vectors)
    if len(vectors) < 10_000:
        index = faiss.IndexIDMap(faiss.IndexFlatIP(dimension))
    else:
        clusters = min(1024, int(np.sqrt(len(vectors))))
        index = faiss.IndexIVFFlat(
            faiss.IndexFlatIP(dimension),
            dimension,
            clusters,
            faiss.METRIC_INNER_PRODUCT,
        )
        index.cp.seed = RANDOM_STATE
        index.cp.niter = 10
        sample = np.random.default_rng(RANDOM_STATE).choice(
            len(vectors), size=min(len(vectors), 48 * clusters), replace=False
        )
        index.train(vectors[sample])
        index.nprobe = min(8, clusters)
    index.add_with_ids(vectors, ids.astype(np.int64))
    return index


class ALSRecommendations:
    def __init__(self, history: csr_matrix, threads: int):
        self.history = history
        self.threads = threads
        self.user_activity = np.diff(history.indptr)
        self.item_listeners = np.bincount(history.indices, minlength=history.shape[1])
        self.warm_users = np.flatnonzero(self.user_activity)
        self.warm_items = np.flatnonzero(self.item_listeners)
        if not len(self.warm_users):
            raise ValueError("В обучающей истории нет взаимодействий")
        self.popular = self.warm_items[
            np.argsort(-self.item_listeners[self.warm_items], kind="stable")[
                :POPULAR_POOL
            ]
        ]
        faiss.omp_set_num_threads(threads)
        with threadpool_limits(limits=1, user_api="blas"):
            self.model = AlternatingLeastSquares(
                factors=32,
                regularization=0.1,
                alpha=10,
                iterations=5,
                random_state=RANDOM_STATE,
                num_threads=threads,
            )
            self.model.fit(
                history,
                show_progress=False,
                callback=lambda step, elapsed, _: print(
                    f"ALS {step + 1}/5, {elapsed:.1f} с", flush=True
                ),
            )
            self.index = neighbor_index(
                self.model.item_factors[self.warm_items], self.warm_items
            )

    def personalized(self, users: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        scores, candidates = self.index.search(
            self.model.user_factors[users], min(128, len(self.warm_items))
        )
        valid = (candidates >= 0) & (
            sparse_values(self.history, users, candidates) == 0
        )
        candidates, positions = take_valid(candidates, valid, ALS_CANDIDATES)
        scores = np.take_along_axis(scores, positions, axis=1)
        return candidates, np.where(candidates >= 0, scores, 0)

    def ranking_candidates(self, users: np.ndarray, als: np.ndarray) -> np.ndarray:
        popular = np.broadcast_to(self.popular, (len(users), len(self.popular)))
        unseen = sparse_values(self.history, users, popular) == 0
        duplicate = np.any(als[:, :, None] == popular[:, None, :], axis=1)
        popular, _ = take_valid(popular, unseen & ~duplicate, POPULAR_CANDIDATES)
        return np.concatenate([als, popular], axis=1)

    def similar_batches(self):
        with threadpool_limits(limits=1, user_api="blas"):
            index = neighbor_index(
                self.model.item_factors[self.warm_items], self.warm_items, cosine=True
            )
            for start in range(0, len(self.warm_items), QUERY_BATCH):
                tracks = self.warm_items[start : start + QUERY_BATCH]
                vectors = np.ascontiguousarray(
                    self.model.item_factors[tracks], dtype=np.float32
                )
                faiss.normalize_L2(vectors)
                scores, neighbors = index.search(
                    vectors, min(TOP_K + 1, len(self.warm_items))
                )
                valid = (neighbors >= 0) & (neighbors != tracks[:, None])
                neighbors, positions = take_valid(neighbors, valid, TOP_K)
                yield (
                    tracks,
                    neighbors,
                    np.take_along_axis(scores, positions, axis=1).clip(-1, 1),
                )


def primary_category(items: pa.Table, column: str) -> tuple[np.ndarray, csr_matrix]:
    lists = items[column].combine_chunks()
    lengths = pc.list_value_length(lists).to_numpy()
    rows = np.flatnonzero(lengths)
    primary = pc.list_flatten(lists).to_numpy()[lists.offsets.to_numpy()[rows]]
    _, codes = np.unique(primary, return_inverse=True)
    code_by_track = np.full(len(items), -1, dtype=np.int32)
    code_by_track[rows] = codes
    matrix = csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, codes)),
        shape=(len(items), int(codes.max()) + 1 if len(codes) else 0),
    )
    return code_by_track, matrix


class RankingFeatures:
    def __init__(self, items: pa.Table, als: ALSRecommendations):
        self.als = als
        self.popularity = np.log1p(als.item_listeners).astype(np.float32)
        self.categories = [
            primary_category(items, column) for column in ("artists", "genres")
        ]

    def transform(self, users: np.ndarray, candidates: np.ndarray) -> np.ndarray:
        tracks = candidates.clip(min=0)
        als_score = np.einsum(
            "ud,ukd->uk",
            self.als.model.user_factors[users],
            self.als.model.item_factors[tracks],
        )
        history = self.als.history[users]
        history.data.fill(1)
        activity = self.als.user_activity[users, None].clip(min=1)
        features = [als_score, self.popularity[tracks]]
        for codes, indicator in self.categories:
            if indicator.shape[1]:
                profile = history @ indicator
                share = (
                    sparse_values(profile, np.arange(len(users)), codes[tracks])
                    / activity
                )
            else:
                share = np.zeros(tracks.shape, dtype=np.float32)
            features.append(share)
        return np.stack(features, axis=-1).astype(np.float32)


def train_ranker(
    items: pa.Table, als: ALSRecommendations, relevant: csr_matrix, threads: int
):
    eligible = als.warm_users[np.diff(relevant.indptr)[als.warm_users] > 0]
    rng = np.random.default_rng(RANDOM_STATE)
    users = np.sort(
        rng.choice(eligible, size=min(RANKER_USERS, len(eligible)), replace=False)
    )
    extractor = RankingFeatures(items, als)
    feature_batches, labels, groups = [], [], []
    for start in range(0, len(users), QUERY_BATCH):
        batch = users[start : start + QUERY_BATCH]
        neighbors, _ = als.personalized(batch)
        candidates = als.ranking_candidates(batch, neighbors)
        target = sparse_values(relevant, batch, candidates) > 0
        valid = (
            (candidates >= 0)
            & target.any(axis=1)[:, None]
            & ((candidates >= 0) & ~target).any(axis=1)[:, None]
        )
        if valid.any():
            feature_batches.append(extractor.transform(batch, candidates)[valid])
            labels.append(target[valid].astype(np.int32))
            groups.append(np.broadcast_to(batch[:, None], candidates.shape)[valid])
    if not groups:
        raise ValueError(
            "Для обучения ранжирования нужны группы с положительными и отрицательными примерами"
        )
    group_ids = np.concatenate(groups)
    labels = np.concatenate(labels)
    pool = Pool(
        np.concatenate(feature_batches),
        labels,
        group_id=group_ids,
        feature_names=list(FEATURES),
    )
    ranker = CatBoostRanker(
        loss_function="YetiRank",
        iterations=100,
        depth=6,
        learning_rate=0.1,
        random_seed=RANDOM_STATE,
        thread_count=threads,
        allow_writing_files=False,
        verbose=False,
    )
    ranker.fit(pool)
    return ranker, {
        "пользователей в выборке": len(users),
        "групп для обучения": len(np.unique(group_ids)),
        "кандидатов для обучения": len(labels),
        "положительных кандидатов": int(labels.sum()),
    }


def rerank(
    ranker: CatBoostRanker,
    features: RankingFeatures,
    users: np.ndarray,
    candidates: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    values = features.transform(users, candidates)
    score = ranker.predict(
        values.reshape(-1, len(FEATURES)), thread_count=features.als.threads
    ).reshape(candidates.shape)
    score[candidates < 0] = -np.inf
    order = np.argsort(-score, axis=1, kind="stable")[:, :TOP_K]
    return np.take_along_axis(candidates, order, axis=1), np.take_along_axis(
        score, order, axis=1
    )
