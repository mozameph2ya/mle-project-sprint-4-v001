"""Проверка отдельного тестового экземпляра сервиса по HTTP на данных Parquet."""

import argparse
import logging
import os
import sys
from itertools import zip_longest
from pathlib import Path

import httpx
import pyarrow.parquet as pq

from recsys import TOP_K
from recommendations_service import DEFAULT_ARTIFACTS

UNKNOWN_ID = 2_147_483_647
LIMIT = 5
logger = logging.getLogger("test_service")


def check_service(client: httpx.Client, directory: Path) -> None:
    def recommendations(user_id: int, limit: int = LIMIT) -> dict:
        response = client.get(
            "/recommendations", params={"user_id": user_id, "limit": limit}
        )
        return response.raise_for_status().json()

    def clear_history(user_id: int) -> None:
        response = client.delete("/events", params={"user_id": user_id})
        assert response.status_code == 204, response.text
        logger.info("DELETE /events user_id=%d — история очищена (204)", user_id)

    def first_list(filename: str, key: str) -> tuple[int, list[int]]:
        table = pq.ParquetFile(directory / filename).read_row_group(
            0, columns=[key, "track_ids"]
        )
        return table[key][0].as_py(), table["track_ids"][0].as_py()

    user_id, personal = first_list("recommendations.parquet", "user_id")
    track_id, similar = first_list("similar.parquet", "track_id")
    popular = (
        pq.read_table(directory / "top_popular.parquet")
        .sort_by("rank")["track_id"]
        .to_pylist()
    )

    assert client.get("/health").raise_for_status().json() == {"status": "ok"}
    assert client.get("/ready").raise_for_status().json() == {"status": "ready"}
    logger.info("Сервис готов. Проверяем выдачу из %d треков.", LIMIT)

    # Подтверждаем состояние пользователя независимо от ответа API.
    matches = pq.read_table(
        directory / "recommendations.parquet",
        columns=["user_id"],
        filters=[("user_id", "=", UNKNOWN_ID)],
    )
    assert matches.num_rows == 0, f"У пользователя {UNKNOWN_ID} есть персональная выдача"
    logger.info("В recommendations.parquet для user_id=%d найдено 0 строк.", UNKNOWN_ID)
    clear_history(UNKNOWN_ID)
    cold = recommendations(UNKNOWN_ID)
    assert cold == {
        "user_id": UNKNOWN_ID,
        "source": "popular",
        "track_ids": popular[:LIMIT],
    }, cold
    logger.info("1. Без персональных рекомендаций — OK %s", cold)

    assert len(personal) >= LIMIT, f"Недостаточно треков для user_id={user_id}"
    logger.info(
        "В recommendations.parquet для user_id=%d найдено %d треков.",
        user_id, len(personal),
    )
    clear_history(user_id)
    offline = recommendations(user_id)
    assert offline == {
        "user_id": user_id,
        "source": "personal",
        "track_ids": personal[:LIMIT],
    }, offline
    logger.info("2. Персональные без онлайн-истории — OK %s", offline)

    # Прослушиваем начало персонального списка, чтобы проверить его фильтрацию.
    history = personal[:2]
    neighbors = pq.read_table(
        directory / "similar.parquet",
        columns=["track_id", "track_ids"],
        filters=[("track_id", "in", history)],
    )
    by_track = {row["track_id"]: row["track_ids"] for row in neighbors.to_pylist()}
    older, latest = history
    online = [
        track
        for pair in zip_longest(by_track[latest], by_track[older])
        for track in pair
        if track is not None
    ]
    try:
        for listened in history:
            event = {"user_id": user_id, "track_id": listened}
            response = client.post("/events", json=event)
            assert response.status_code == 204, response.text
            logger.info("POST /events %s — 204", event)

        mixed = recommendations(user_id)
        assert mixed["source"] == "mixed" and mixed["user_id"] == user_id, mixed
        assert len(mixed["track_ids"]) == LIMIT
        # Списки могут пересекаться. На каждой позиции нужен первый доступный трек.
        for index, track in enumerate(mixed["track_ids"]):
            candidates = online if index % 2 == 0 else personal
            excluded = history + mixed["track_ids"][:index]
            assert track == next(t for t in candidates if t not in excluded), mixed
        logger.info("3. Персональные с онлайн-историей — OK %s", mixed)

        full = recommendations(user_id, TOP_K)["track_ids"]
        assert full[:LIMIT] == mixed["track_ids"]
        assert len(full) == len(set(full)) == TOP_K
        assert set(history).isdisjoint(full)
        assert recommendations(UNKNOWN_ID) == cold
        assert recommendations(user_id, 1)["source"] == "online"
        logger.info(
            "Топ-%d без повторов и прослушанных треков, изоляция пользователей — OK",
            TOP_K,
        )
    finally:
        clear_history(user_id)
    assert recommendations(user_id) == offline
    logger.info("После очистки истории восстановлена исходная выдача — OK")

    response = client.get("/similar", params={"track_id": track_id, "limit": LIMIT})
    assert response.raise_for_status().json() == {
        "track_id": track_id,
        "track_ids": similar[:LIMIT],
    }
    assert track_id not in similar
    assert client.get("/similar", params={"track_id": UNKNOWN_ID}).status_code == 404
    assert client.get("/recommendations", params={"user_id": -1}).status_code == 422
    invalid = client.post("/events", json={"user_id": user_id, "track_id": -1})
    assert invalid.status_code == 422
    assert (
        client.get(
            "/recommendations", params={"user_id": user_id, "limit": TOP_K + 1}
        ).status_code
        == 422
    )
    logger.info("Похожие треки и ответы 404, 422 — OK")
    logger.info("Все проверки пройдены.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=Path(os.environ.get("RECSYS_RECOMMENDATIONS_DIR", DEFAULT_ARTIFACTS)),
    )
    parser.add_argument("--log", type=Path, default=Path("test_service.log"))
    args = parser.parse_args()
    if not __debug__:
        parser.error("Запустите без -O, чтобы работали проверки assert")
    logger.setLevel(logging.INFO)
    logger.addHandler(logging.StreamHandler(sys.stdout))
    logger.addHandler(logging.FileHandler(args.log, mode="w", encoding="utf-8"))
    try:
        with httpx.Client(base_url=args.url, timeout=15, trust_env=False) as client:
            check_service(client, args.artifacts)
    except Exception:
        logger.exception("Проверка не пройдена")
        sys.exit(1)
