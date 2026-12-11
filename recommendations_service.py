"""HTTP-сервис для выдачи офлайн-рекомендаций."""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import pyarrow.parquet as pq
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from recsys import TOP_K

DEFAULT_ARTIFACTS = Path(__file__).resolve().parent / "recsys" / "recommendations"
LIMIT = Annotated[int, Query(ge=1, le=TOP_K)]
IDENTIFIER = Annotated[int, Query(ge=0, le=np.iinfo(np.int32).max)]


class Tracks(BaseModel):
    track_ids: list[int]


class Recommendations(Tracks):
    user_id: int
    source: Literal["personal", "popular"]


class SimilarTracks(Tracks):
    track_id: int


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
        title="Музыкальные рекомендации", version="1.0.0", lifespan=lifespan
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

    @application.get("/recommendations", response_model=Recommendations)
    def recommend(user_id: IDENTIFIER, limit: LIMIT = TOP_K) -> Recommendations:
        store = application.state.store
        personal = store.personal.get(user_id, limit)
        return Recommendations(
            user_id=user_id,
            source="personal" if personal else "popular",
            track_ids=personal or store.popular[:limit],
        )

    @application.get("/similar", response_model=SimilarTracks)
    def similar(track_id: IDENTIFIER, limit: LIMIT = TOP_K) -> SimilarTracks:
        neighbors = application.state.store.similar.get(track_id, limit)
        if not neighbors:
            raise HTTPException(404, detail="Для трека нет похожих рекомендаций")
        return SimilarTracks(track_id=track_id, track_ids=neighbors)

    return application


app = create_app()
