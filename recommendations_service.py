"""Музыкальные рекомендации по офлайн-выгрузкам и недавним прослушиваниям."""

import os
from collections import OrderedDict
from contextlib import asynccontextmanager
from itertools import zip_longest
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal

import numpy as np
import pyarrow.parquet as pq
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from recsys import TOP_K

DEFAULT_ARTIFACTS = Path(__file__).resolve().parent / "recsys" / "recommendations"
LIMIT = Annotated[int, Query(ge=1, le=TOP_K)]
IDENTIFIER = Annotated[int, Field(ge=0, le=np.iinfo(np.int32).max)]
HISTORY_SIZE = 10
MAX_USERS = 10_000


class ListeningEvent(BaseModel):
    user_id: IDENTIFIER
    track_id: IDENTIFIER


class Tracks(BaseModel):
    track_ids: list[int]


class Recommendations(Tracks):
    user_id: int
    source: Literal["personal", "popular", "mixed", "online"]


class SimilarTracks(Tracks):
    track_id: int


class ListeningHistory:
    """Последние уникальные треки, от новых к старым, в памяти одного процесса."""

    def __init__(self):
        self._tracks: OrderedDict[int, tuple[int, ...]] = OrderedDict()
        self._lock = Lock()

    def add(self, event: ListeningEvent) -> None:
        with self._lock:
            previous = self._tracks.pop(event.user_id, ())
            recent = (event.track_id,) + tuple(
                track for track in previous if track != event.track_id
            )
            self._tracks[event.user_id] = recent[:HISTORY_SIZE]
            if len(self._tracks) > MAX_USERS:
                self._tracks.popitem(last=False)

    def get(self, user_id: int) -> tuple[int, ...]:
        with self._lock:
            return self._tracks.get(user_id, ())

    def clear(self, user_id: int) -> None:
        with self._lock:
            self._tracks.pop(user_id, None)


class TrackLists:
    """Поиск по отсортированным ID и чтение только нужного списка треков."""

    def __init__(self, path: Path, key: str):
        table = pq.read_table(path, columns=[key, "track_ids"]).combine_chunks()
        self.keys = table[key].combine_chunks().to_numpy()
        self.tracks = table["track_ids"].combine_chunks()
        if not len(self.keys) or np.any(np.diff(self.keys) <= 0):
            raise ValueError(
                f"{path.name}: нужны непустые данные с уникальным и отсортированным {key}"
            )

    def get(self, identifier: int, limit: int) -> list[int]:
        position = int(self.keys.searchsorted(identifier))
        if position == len(self.keys) or self.keys[position] != identifier:
            return []
        return self.tracks[position].values.slice(0, limit).to_pylist()


class RecommendationStore:
    def __init__(self, directory: Path):
        popular = pq.read_table(
            directory / "top_popular.parquet", columns=["track_id", "rank"]
        )
        self.popular = popular.sort_by("rank")["track_id"].to_pylist()
        if not self.popular:
            raise ValueError("Топ популярных треков пуст")
        self.personal = TrackLists(directory / "recommendations.parquet", "user_id")
        self.similar = TrackLists(directory / "similar.parquet", "track_id")
        self.history = ListeningHistory()

    def recommend(self, user_id: int, limit: int) -> Recommendations:
        history = self.history.get(user_id)
        personal = self.personal.get(user_id, TOP_K)
        offline = iter(personal or self.popular)
        neighbors = [self.similar.get(track, TOP_K) for track in history]
        # Сначала ближайший сосед каждого трека, затем второй и т. д.
        online = (
            track
            for row in zip_longest(*neighbors)
            for track in row
            if track is not None
        )
        seen = set(history)
        result = []
        offline_source = "personal" if personal else "popular"
        streams = [("online", online), (offline_source, offline)]
        sources = set()
        # После каждого успешного выбора передаём очередь другому источнику.
        while streams and len(result) < limit:
            name, stream = streams.pop(0)
            track = next((t for t in stream if t not in seen), None)
            if track is not None:
                result.append(track)
                seen.add(track)
                sources.add(name)
                streams.append((name, stream))

        source = "mixed" if len(sources) == 2 else next(iter(sources), offline_source)
        return Recommendations(user_id=user_id, source=source, track_ids=result)


def create_app(artifacts: Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        directory = artifacts or Path(
            os.environ.get("RECSYS_RECOMMENDATIONS_DIR", DEFAULT_ARTIFACTS)
        )
        application.state.store = RecommendationStore(directory)
        try:
            yield
        finally:
            application.state.store = None

    application = FastAPI(
        title="Музыкальные рекомендации", version="1.1.0", lifespan=lifespan
    )
    application.state.store = None

    @application.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.get("/ready")
    def ready() -> dict[str, str]:
        if application.state.store is None:
            raise HTTPException(503, detail="Рекомендации ещё не загружены")
        return {"status": "ready"}

    @application.post("/events", status_code=204)
    def listen(event: ListeningEvent) -> None:
        application.state.store.history.add(event)

    @application.delete("/events", status_code=204)
    def clear_history(user_id: IDENTIFIER) -> None:
        application.state.store.history.clear(user_id)

    @application.get("/recommendations", response_model=Recommendations)
    def recommend(user_id: IDENTIFIER, limit: LIMIT = TOP_K) -> Recommendations:
        return application.state.store.recommend(user_id, limit)

    @application.get("/similar", response_model=SimilarTracks)
    def similar(track_id: IDENTIFIER, limit: LIMIT = TOP_K) -> SimilarTracks:
        neighbors = application.state.store.similar.get(track_id, limit)
        if not neighbors:
            raise HTTPException(404, detail="Для трека нет похожих рекомендаций")
        return SimilarTracks(track_id=track_id, track_ids=neighbors)

    return application


app = create_app()
