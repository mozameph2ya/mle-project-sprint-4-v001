"""Командная строка для расчёта и публикации рекомендаций."""

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=ROOT, help="Каталог исходных Parquet"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "recsys", help="Каталог результатов"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="Подготовить items и events")
    for command, help_text in (
        ("train", "Рассчитать и оценить рекомендации по готовым данным"),
        ("run", "Подготовить данные и рассчитать рекомендации"),
    ):
        commands.add_parser(command, help=help_text).add_argument("--threads", type=int)
    upload = commands.add_parser("publish", help="Загрузить файлы в учебный бакет")
    upload.add_argument("--env-file", type=Path)
    upload.add_argument("--section", choices=("data", "recommendations"))
    args = parser.parse_args()

    if args.command in {"prepare", "run"}:
        from recsys.data import prepare_data

        _, _, checks, _, _, summary = prepare_data(args.source, args.output / "data")
        print(checks.to_string())
        print(summary)

    if args.command in {"train", "run"}:
        import pyarrow.parquet as pq

        from recsys.pipeline import (
            DEFAULT_THREADS,
            fit_ranking,
            write_recommendations,
            write_report,
        )

        threads = args.threads if args.threads is not None else DEFAULT_THREADS
        if threads < 1:
            parser.error("--threads должен быть положительным")
        data = args.output / "data"
        items = pq.read_table(data / "items.parquet")
        ranker, ranking = fit_ranking(data, items, threads)
        evaluation = write_recommendations(
            data, args.output / "recommendations", items, ranker, threads
        )
        print(write_report(args.output, ranking, evaluation))
        print(evaluation["метрики"])

    if args.command == "publish":
        from recsys.storage import publish

        publish(args.output, args.section, args.env_file)


if __name__ == "__main__":
    main()
