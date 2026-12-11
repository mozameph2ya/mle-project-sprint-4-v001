"""Проверка каталога, подготовка Parquet и статистики прослушиваний."""

from contextlib import contextmanager, nullcontext
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

EVENT_COLUMNS = ("user_id", "track_id", "track_seq", "started_at")
METADATA_COLUMNS = {"albums": "album", "artists": "artist", "genres": "genre"}
BATCH_SIZE = 1_048_576


@contextmanager
def parquet_writer(path: Path, schema: pa.Schema):
    """Записывает файл порциями и заменяет предыдущую версию после записи."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with pq.ParquetWriter(temporary, schema, compression="zstd") as writer:
            yield writer
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_table(path: Path, table: pa.Table) -> None:
    with parquet_writer(path, table.schema) as writer:
        writer.write_table(table)


class TrackIndex:
    """Сопоставляет внешние ID с номерами строк каталога для разреженной матрицы."""

    def __init__(self, track_ids: np.ndarray):
        if not len(track_ids) or track_ids[0] < 0 or np.any(np.diff(track_ids) <= 0):
            raise ValueError(
                "ID треков должны быть уникальны, неотрицательны и отсортированы"
            )
        self.track_ids = track_ids
        self.lookup = None
        if track_ids[-1] < 128 * len(track_ids):
            self.lookup = np.full(int(track_ids[-1]) + 1, -1, dtype=np.int32)
            self.lookup[track_ids] = np.arange(len(track_ids), dtype=np.int32)

    def encode(self, ids: np.ndarray) -> np.ndarray:
        result = np.full(ids.shape, -1, dtype=np.int32)
        if self.lookup is not None:
            valid = (ids >= 0) & (ids < len(self.lookup))
            result[valid] = self.lookup[ids[valid]]
        else:
            positions = self.track_ids.searchsorted(ids).clip(
                max=len(self.track_ids) - 1
            )
            valid = self.track_ids[positions] == ids
            result[valid] = positions[valid]
        return result


def max_user_id(events: pq.ParquetFile) -> int:
    column = events.schema_arrow.get_field_index("user_id")
    stats = [
        events.metadata.row_group(group).column(column).statistics
        for group in range(events.num_row_groups)
    ]
    if stats and all(stat is not None and stat.has_min_max for stat in stats):
        return max(stat.max for stat in stats)
    return max(
        pc.max(batch.column(0)).as_py()
        for batch in events.iter_batches(columns=["user_id"])
    )


def catalog_names(catalog: pa.Table, kind: str) -> pa.Table:
    return catalog.filter(pc.equal(catalog["type"], kind)).select(["id", "name"])


def prepare_catalog(source: Path) -> tuple[pa.Table, pa.Table, pd.DataFrame]:
    tracks = (
        pq.read_table(source / "tracks.parquet").sort_by("track_id").combine_chunks()
    )
    catalog = pq.read_table(source / "catalog_names.parquet")
    keys = catalog.select(["type", "id"])
    if any(column.null_count for column in keys.columns):
        raise ValueError("В справочнике есть пустые ключи")
    if keys.group_by(["type", "id"]).aggregate([]).num_rows != len(keys):
        raise ValueError("В справочнике есть повторяющиеся пары (type, id)")

    track_ids = tracks["track_id"].combine_chunks().cast(pa.int32())
    if track_ids.null_count or not len(track_ids):
        raise ValueError("Каталог треков пуст или содержит пустые ID")
    track_names = catalog_names(catalog, "track")
    positions = pc.index_in(track_ids.cast(pa.int64()), value_set=track_names["id"])
    names = pc.take(track_names["name"], positions)
    items = {"track_id": track_ids, "name": names}
    checks = [
        {
            "поле": "name",
            "пустое поле": int(names.null_count),
            "треков с ID без названия": int(names.null_count),
            "треков без известного значения": int(names.null_count),
        }
    ]
    for column, kind in METADATA_COLUMNS.items():
        raw_lists = tracks[column].combine_chunks()
        values = pc.fill_null(raw_lists, pa.scalar([], type=raw_lists.type))
        flat = pc.list_flatten(values)
        related = catalog_names(catalog, kind)
        related = related.filter(pc.is_valid(related["name"]))
        known = pc.is_in(flat, value_set=related["id"]).to_numpy(zero_copy_only=False)
        offsets = values.offsets.to_numpy()
        known_prefix = np.r_[0, np.cumsum(known)]
        counts = np.diff(offsets)
        known_counts = np.diff(known_prefix[offsets])
        checks.append(
            {
                "поле": column,
                "пустое поле": int((counts == 0).sum()),
                "треков с ID без названия": int((known_counts < counts).sum()),
                "треков без известного значения": int((known_counts == 0).sum()),
            }
        )
        items[column] = values.cast(pa.list_(pa.int32()))
    return pa.table(items), catalog, pd.DataFrame(checks).set_index("поле")


def scan_events(
    source: Path, items: pa.Table, output: Path | None = None
) -> tuple[np.ndarray, np.ndarray, dict]:
    events = pq.ParquetFile(source)
    index = TrackIndex(items["track_id"].combine_chunks().to_numpy())
    user_counts = np.zeros(max_user_id(events) + 1, dtype=np.int64)
    track_counts = np.zeros(len(items), dtype=np.int64)
    schema = pa.schema([events.schema_arrow.field(column) for column in EVENT_COLUMNS])
    start, end = None, None
    unknown_tracks = 0
    with (
        parquet_writer(output, schema) if output is not None else nullcontext()
    ) as writer:
        for batch in events.iter_batches(batch_size=BATCH_SIZE, columns=EVENT_COLUMNS):
            if any(column.null_count for column in batch.columns):
                raise ValueError("Во взаимодействиях есть строки с пустыми полями")
            users, tracks, sequence, timestamps = (
                column.to_numpy() for column in batch.columns
            )
            if users.min() < 0 or tracks.min() < 0 or sequence.min() < 1:
                raise ValueError(
                    "Взаимодействия содержат недопустимый ID или track_seq"
                )
            indices = index.encode(tracks)
            in_catalog = indices >= 0
            unknown_tracks += int((~in_catalog).sum())
            user_counts += np.bincount(users, minlength=len(user_counts))
            track_counts += np.bincount(indices[in_catalog], minlength=len(items))
            batch_start, batch_end = timestamps.min(), timestamps.max()
            start = batch_start if start is None else min(start, batch_start)
            end = batch_end if end is None else max(end, batch_end)
            if writer is not None:
                writer.write_batch(
                    pa.RecordBatch.from_arrays(batch.columns, schema=schema)
                )

    return (
        user_counts,
        track_counts,
        {
            "событий": int(user_counts.sum()),
            "пользователей": int(np.count_nonzero(user_counts)),
            "первое прослушивание": pd.Timestamp(start).date().isoformat(),
            "последнее прослушивание": pd.Timestamp(end).date().isoformat(),
            "событий с ID вне каталога": unknown_tracks,
        },
    )


def prepare_data(source: Path, destination: Path) -> tuple:
    items, catalog, checks = prepare_catalog(source)
    user_counts, track_counts, summary = scan_events(
        source / "interactions.parquet", items, destination / "events.parquet"
    )
    write_table(destination / "items.parquet", items)
    return items, catalog, checks, user_counts, track_counts, summary


def genre_popularity(
    items: pa.Table, names: pa.Table, track_counts: np.ndarray
) -> pd.DataFrame:
    genres = items["genres"].combine_chunks()
    genre_ids = pc.list_flatten(genres).to_numpy()
    track_rows = pc.list_parent_indices(genres).to_numpy()
    counts = (
        pd.DataFrame({"id": genre_ids, "прослушиваний": track_counts[track_rows]})
        .groupby("id", as_index=False)["прослушиваний"]
        .sum()
    )
    labels = catalog_names(names, "genre").to_pandas().rename(columns={"name": "жанр"})
    counts = counts.merge(labels, on="id", how="left")
    counts["жанр"] = counts["жанр"].fillna("Неизвестный жанр")
    return counts.sort_values(["прослушиваний", "id"], ascending=[False, True])
