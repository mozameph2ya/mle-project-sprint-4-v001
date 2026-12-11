"""Временное разбиение событий и матрицы взаимодействий."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix

from recsys.data import BATCH_SIZE, TrackIndex, max_user_id

VALIDATION_START = np.datetime64("2022-12-09")
TEST_START = np.datetime64("2022-12-16")


@dataclass
class TemporalSplit:
    history: csr_matrix
    relevant: csr_matrix
    stats: dict


class EventMatrix:
    def __init__(self, shape: tuple[int, int]):
        self.shape = shape
        self.users = []
        self.tracks = []
        self.size = 0

    def add(self, users: np.ndarray, tracks: np.ndarray) -> None:
        self.users.append(users)
        self.tracks.append(tracks)
        self.size += len(users)

    def build(self) -> csr_matrix:
        if not self.size:
            return csr_matrix(self.shape, dtype=np.float32)
        users, tracks = np.concatenate(self.users), np.concatenate(self.tracks)
        self.users.clear()
        self.tracks.clear()
        return csr_matrix(
            (np.ones(self.size, dtype=np.float32), (users, tracks)), shape=self.shape
        )


def temporal_split(
    path: Path,
    track_ids: np.ndarray,
    cutoff: np.datetime64,
    holdout_end: np.datetime64 | None = None,
) -> TemporalSplit:
    """История строго до cutoff. Цель содержит уникальные новые треки в holdout."""
    events = pq.ParquetFile(path)
    index = TrackIndex(track_ids)
    shape = (max_user_id(events) + 1, len(track_ids))
    history, holdout = EventMatrix(shape), EventMatrix(shape)
    history_rows, holdout_rows = 0, 0
    for batch in events.iter_batches(
        batch_size=BATCH_SIZE, columns=["user_id", "track_id", "started_at"]
    ):
        users, tracks, dates = (column.to_numpy() for column in batch.columns)
        tracks = index.encode(tracks)
        before, after = dates < cutoff, dates >= cutoff
        if holdout_end is not None:
            after &= dates < holdout_end
        history_rows += int(before.sum())
        holdout_rows += int(after.sum())
        before &= tracks >= 0
        after &= tracks >= 0
        history.add(users[before], tracks[before])
        holdout.add(users[after], tracks[after])

    del index
    train, target = history.build(), holdout.build()
    initial_targets = target.nnz
    target.data.fill(1)
    repeated = target.multiply(train)
    repeated.data.fill(1)
    target = target - repeated
    target.sort_indices()
    warm = np.diff(train.indptr) > 0
    relevant = np.diff(target.indptr) > 0
    stats = {
        "граница": str(cutoff),
        "событий в истории": history_rows,
        "событий в отложенном периоде": holdout_rows,
        "пар пользователь–трек в истории": train.nnz,
        "пар пользователь–трек в отложенном периоде": initial_targets,
        "новых пар пользователь–трек": target.nnz,
        "пользователей с историей": int(warm.sum()),
        "пользователей с историей и новыми треками": int((warm & relevant).sum()),
        "пользователей с новыми треками без истории": int((~warm & relevant).sum()),
    }
    return TemporalSplit(train, target, stats)
