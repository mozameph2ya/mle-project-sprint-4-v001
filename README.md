# Проект. Создание рекомендательной системы

Прототип музыкальных рекомендаций на 222,6 млн прослушиваний за 2022 год.
В проекте рассчитываются общий топ, персональные рекомендации ALS, похожие
треки и выдача после ранжирования CatBoostRanker. FastAPI отдаёт готовые списки.

## Структура проекта

| Компонент | Назначение |
| --- | --- |
| [recommendations.ipynb](recommendations.ipynb) | Проверки данных, EDA, описание моделей и результаты на тесте |
| [recsys/](recsys/) | Подготовка данных, временное разбиение, расчёт и публикация |
| [recommendations_service.py](recommendations_service.py) | HTTP-сервис рекомендаций |
| [test_service.py](test_service.py) | Сверка API с выгрузками Parquet |
| [recsys/metrics.json](recsys/metrics.json) | Метрики, размер выборок и файлов |

## Установка и расчёт

Python 3.11. Команды запускаются из каталога `Recommend`.
Исходные `tracks.parquet`, `catalog_names.parquet` и `interactions.parquet`
должны находиться в этом же каталоге.

```powershell
py -3.11 -m venv .venv
$python = '.venv/Scripts/python.exe'
& $python -m pip install -r requirements.txt
& $python -m recsys run
```

Для Linux используйте `python3.11 -m venv .venv` и `.venv/bin/python`.
Команда `python -m recsys prepare` выполняет только подготовку,
а `python -m recsys train` рассчитывает рекомендации из готовых данных.
Количество потоков можно задать параметром `--threads` после `train` или `run`.
Для списка параметров запустите `python -m recsys --help`.

Для работы с анализом запустите `python -m jupyterlab` из корня проекта и
откройте `recommendations.ipynb`. Ячейки воспроизводят расчёт с начала.
Если модель уже посчитана, запустите JupyterLab с `RECSYS_REUSE_RESULTS=1`,
чтобы пересчитать EDA и прочитать готовые рекомендации и метрики.
Для полного расчёта на исходной выборке потребуется несколько гигабайт оперативной памяти
и около 1,5 ГБ диска сверх входных файлов.

## Файлы результатов

| Путь | Содержимое |
| --- | --- |
| `recsys/data/items.parquet` | ID, название и массивы ID альбомов, исполнителей и жанров |
| `recsys/data/events.parquet` | Все исходные прослушивания без служебного индекса pandas |
| `recsys/recommendations/top_popular.parquet` | 20 треков по числу уникальных слушателей в train |
| `recsys/recommendations/personal_als.parquet` | Список треков и оценки ALS на каждого пользователя с историей |
| `recsys/recommendations/similar.parquet` | Соседи и косинусное сходство для треков с историей до границы train |
| `recsys/recommendations/recommendations.parquet` | Персональные списки по оценкам CatBoostRanker |

В персональных файлах и файле похожих треков позиция внутри `track_ids`
определяет ранг. `scores` содержит оценку для каждой позиции.

### Публикация в S3

Бакет проекта в Yandex Object Storage — `s3-student-mle-20261005-e9cf9bd995`.

| Файлы | Путь в S3 |
| --- | --- |
| `items.parquet`, `events.parquet` | `s3://s3-student-mle-20261005-e9cf9bd995/recsys/data/` |
| `top_popular.parquet`, `personal_als.parquet`, `similar.parquet`, `recommendations.parquet` | `s3://s3-student-mle-20261005-e9cf9bd995/recsys/recommendations/` |

Для публикации задайте `S3_BUCKET` и доступы AWS в окружении. По умолчанию
используются endpoint `https://storage.yandexcloud.net` и регион `ru-central1`.
Команда проверяет размер объекта и SHA-256 в метаданных после загрузки.

```powershell
$env:S3_BUCKET = 's3-student-mle-20261005-e9cf9bd995'
& $python -m recsys publish
```

Можно передать путь к локальному файлу настроек через `--env-file`.
Ключи доступа сохраняйте в окружении или в локальном `.env`.

## API и проверка

Запустите сервис из корня проекта. Он читает файлы из `recsys/recommendations`
на старте. При другом расположении задайте `RECSYS_RECOMMENDATIONS_DIR`.

```powershell
& $python -m uvicorn recommendations_service:app --host 127.0.0.1 --port 8000
```

| Запрос | Результат |
| --- | --- |
| `GET /recommendations?user_id=0&limit=5` | ID треков и источник выдачи. Для нового пользователя используется общий топ |
| `GET /similar?track_id=26&limit=5` | ID похожих треков. Если для трека нет соседей, сервис возвращает 404 |
| `GET /health`, `GET /ready` | Состояние сервиса и готовность данных |

`limit` принимает значения от 1 до 20, по умолчанию возвращается до 20 треков.
Интерактивная документация доступна по [адресу /docs](http://127.0.0.1:8000/docs).
Во втором терминале проверьте ответы на готовых артефактах.

```powershell
$python = '.venv/Scripts/python.exe'
& $python test_service.py
```

## Оценка качества

Для итогового расчёта используется вся история строго до 16 декабря 2022 года.
На событиях 16–31 декабря оценены 752 870 пользователей с историей и хотя бы
одним новым треком. Отложенная неделя 9–15 декабря используется для разметки
групп CatBoostRanker. Ранжировщик учитывает оценку ALS, популярность трека
и доли исполнителя и жанра в истории пользователя.

| Метод | Recall@20 | Precision@20 | Coverage@20 | Novelty@20, бит |
| --- | ---: | ---: | ---: | ---: |
| Топ популярных | 0,00743 | 0,00428 | 0,002% | 4,04 |
| ALS | 0,02679 | 0,01038 | 2,488% | 6,28 |
| CatBoostRanker | 0,03170 | 0,01263 | 3,058% | 6,49 |
