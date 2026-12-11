"""Публикация подготовленных файлов в Yandex Object Storage."""

import os
from hashlib import file_digest
from pathlib import Path

import boto3
from boto3.s3.transfer import TransferConfig
from botocore.config import Config
from botocore.exceptions import ClientError
from dotenv import dotenv_values

from recsys import DATA_FILES, RECOMMENDATION_FILES


def _matches_object(head: dict, size: int, sha256: str) -> bool:
    metadata = {name.lower(): value for name, value in head.get("Metadata", {}).items()}
    return head.get("ContentLength") == size and metadata.get("sha256") == sha256


def publish(
    root: Path, section: str | None = None, env_file: Path | None = None
) -> None:
    settings = {**(dotenv_values(env_file) if env_file else {}), **os.environ}
    bucket = settings.get("S3_BUCKET")
    if not bucket:
        raise ValueError("Укажите S3_BUCKET в окружении или передайте --env-file")
    credentials = {
        argument: settings[key]
        for argument, key in {
            "aws_access_key_id": "AWS_ACCESS_KEY_ID",
            "aws_secret_access_key": "AWS_SECRET_ACCESS_KEY",
            "aws_session_token": "AWS_SESSION_TOKEN",
        }.items()
        if settings.get(key)
    }
    client = boto3.client(
        "s3",
        endpoint_url=(
            settings.get("S3_ENDPOINT_URL")
            or settings.get("MLFLOW_S3_ENDPOINT_URL")
            or "https://storage.yandexcloud.net"
        ),
        region_name=settings.get("AWS_DEFAULT_REGION", "ru-central1"),
        config=Config(retries={"mode": "standard", "max_attempts": 5}),
        **credentials,
    )
    transfer = TransferConfig(multipart_chunksize=16 * 1024**2, max_concurrency=6)
    for folder, files in (
        ("data", DATA_FILES),
        ("recommendations", RECOMMENDATION_FILES),
    ):
        if section and folder != section:
            continue
        for name in files:
            path = root / folder / name
            key = f"recsys/{folder}/{name}"
            with path.open("rb") as stream:
                sha256 = file_digest(stream, "sha256").hexdigest()
            size = path.stat().st_size
            try:
                head = client.head_object(Bucket=bucket, Key=key)
            except ClientError as error:
                if error.response["ResponseMetadata"]["HTTPStatusCode"] != 404:
                    raise
                head = {}
            if _matches_object(head, size, sha256):
                print(f"{key} — уже опубликован, {size:,} байт", flush=True)
                continue
            print(f"{key} — загрузка {size:,} байт", flush=True)
            client.upload_file(
                str(path),
                bucket,
                key,
                ExtraArgs={"Metadata": {"sha256": sha256}},
                Config=transfer,
            )
            head = client.head_object(Bucket=bucket, Key=key)
            if not _matches_object(head, size, sha256):
                raise OSError(f"Проверка объекта {key} после загрузки не прошла")
            print(f"{key} — опубликован и проверен", flush=True)
