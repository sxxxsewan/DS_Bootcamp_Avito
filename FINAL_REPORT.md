# Итоговый отчёт: ранжирование объявлений

## Выбранное решение

Финальная конфигурация — `CatBoostRanker` с loss `YetiRank`, глубиной 7, learning rate 0.05 и 700 итерациями. Модель обучена на полном train-наборе. Используется полный набор числовых и текстовых признаков D + групповые признаки.

## Валидация

Baseline pCTR был рассчитан собственной реализацией NDCG@10 с gain 0/1/3 и tie-break по `item_id`.

| Схема | pCTR baseline | Лучший ranker |
|---|---:|---:|
| Group holdout | 0.272146 | 0.304999 |
| Temporal fold 1 (дни 0-2 -> 3) | 0.262061 | 0.290715 |
| Temporal fold 2 (дни 0-3 -> 4) | 0.263564 | 0.299937 |

CatBoostRanker стабильно улучшает pCTR baseline во всех трёх схемах. На group holdout он также опережает CatBoostClassifier D (0.302138), CatBoostRegressor D (0.299524) и LightGBM LambdaRank D (0.290934).

## Архитектуры и признаки

- Точные исходные признаки и производные логарифмирования цены/возраста.
- Пользовательские признаки и их missing-индикаторы.
- Признак наличия недавнего просмотра объявления и давности просмотров.
- Групповые признаки выдачи: rank/percentile pCTR, ранги цены, медиана/среднее/стандартные отклонения, относительные цены и возраст.
- Text matching: common token count, query coverage, Jaccard, IDF overlap, common numbers/alphanumeric, exact normalized match и prefix similarity.
- CatBoost YetiRank обучался с `search_id` в качестве group id.
- LightGBM LambdaRank использовал relevance 0/1/2 для исходных gains 0/1/3.

## Финальный submission

- Сохранён `submission.csv`: 979632 пар search_id/item_id.
- Пропуски и бесконечные score отсутствуют.
- Дубликаты ключей отсутствуют.
- Пары полностью совпадают с шаблоном и исходным test.
- Упакованный ответ сохранён в `submission-top10.txt`.

## Воспроизводимость

Основной исполняемый сценарий: `src/solution.py`.

Примеры запуска:

```bash
.venv/bin/python src/solution.py --fold group_holdout
.venv/bin/python src/solution.py --fold temporal_fold_1 --ranker-only
.venv/bin/python src/solution.py --fold temporal_fold_2 --ranker-only
.venv/bin/python src/finalize_ranker.py
python data/pack_submission.py submission.csv --candidates data/test.csv --output submission-top10.txt
```
