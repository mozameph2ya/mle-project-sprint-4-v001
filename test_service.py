"""Проверка запущенного сервиса по HTTP и сверка ответов с Parquet."""

import argparse
from pathlib import Path

import httpx
import pyarrow.parquet as pq

from recsys import TOP_K
from recommendations_service import DEFAULT_ARTIFACTS

UNKNOWN_ID = 2_147_483_647
LIMIT = 5


def check_service(client, directory: Path) -> None:
    def first_list(filename: str, key: str) -> tuple[int, list[int]]:
        table = pq.ParquetFile(directory / filename).read_row_group(
            0, columns=[key, "track_ids"]
        )
        return table[key][0].as_py(), table["track_ids"][0].as_py()[:LIMIT]

    user_id, personal = first_list("recommendations.parquet", "user_id")
    track_id, similar = first_list("similar.parquet", "track_id")
    popular = (
        pq.read_table(directory / "top_popular.parquet")
        .sort_by("rank")["track_id"]
        .to_pylist()
    )

    assert client.get("/health").raise_for_status().json() == {"status": "ok"}
    assert client.get("/ready").raise_for_status().json() == {"status": "ready"}
    response = client.get(
        "/recommendations", params={"user_id": user_id, "limit": LIMIT}
    )
    assert response.raise_for_status().json() == {
        "user_id": user_id,
        "source": "personal",
        "track_ids": personal,
    }
    response = client.get(
        "/recommendations", params={"user_id": UNKNOWN_ID, "limit": LIMIT}
    )
    assert response.raise_for_status().json() == {
        "user_id": UNKNOWN_ID,
        "source": "popular",
        "track_ids": popular[:LIMIT],
    }
    response = client.get("/similar", params={"track_id": track_id, "limit": LIMIT})
    assert response.raise_for_status().json() == {
        "track_id": track_id,
        "track_ids": similar,
    }
    assert track_id not in similar
    assert client.get("/similar", params={"track_id": UNKNOWN_ID}).status_code == 404
    assert client.get("/recommendations", params={"user_id": -1}).status_code == 422
    assert (
        client.get(
            "/recommendations", params={"user_id": user_id, "limit": TOP_K + 1}
        ).status_code
        == 422
    )
    print(
        "Проверены готовность, персональная выдача, топ для нового пользователя, похожие треки и ошибки API."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACTS)
    args = parser.parse_args()
    with httpx.Client(base_url=args.url, timeout=15, trust_env=False) as client:
        check_service(client, args.artifacts)
