# ML Quickstart

Короткий маршрут по ML-части проекта.

## Что делает проект

Сервис ранжирует cashback-категории для известного клиента.

Основной контур:

- исторические офферы берутся из `data/cb.csv`
- offline-обучение и quality metrics считаются только по `data/cb.csv`
- `data/validate.csv` используется как demo-month и внешний словарь новых категорий
- core-модель считает вероятность активации категории
- отдельная regression-модель считает ожидаемый spend
- слой category resolver обрабатывает:
  - `supported`
  - `mapped`
  - `novel`
  - `fallback`

## Куда смотреть

- `pipeline.py`
  - train
  - predict
  - category resolver
  - drift / similarity / status logic
- `main.py`
  - API
  - `/predict`
  - `/train`
  - `/status`
- `train.py`
  - ручное оффлайн-обучение
- `docs/BACKEND_API.md`
  - контракт API
- `docs/ARCHITECTURE.md`
  - взаимодействие backend <-> ML и резервные режимы
- `docs/BUSINESS_METRICS.md`
  - объяснение precision / recall / R2 для бизнеса
- `CRITERIA.md`
  - быстрые ответы по критериям для проверки на защите

## Быстрый локальный путь

Обучить модель:

```bash
python train.py --quick
```

Запустить API:

```bash
python main.py
```

Потом:

- `GET /status`
- `POST /predict`

Если модель еще не готова, API не автообучается. Нужно:

- либо запустить `python train.py --quick`
- либо вызвать `POST /train`

## Что появилось в статусе

`GET /status` теперь показывает:

- readiness модели
- статус фонового обучения
- offline quality metrics из `cb.csv`
- источник метрик и demo data source
- готовность popular fallback
- drift summary
- similarity summary
- доступность локального LLM-resolver

## Метрики качества

Classification:

- `roc_auc`
- `precision_at_3`
- `recall_at_3`
- `precision_at_5`
- `recall_at_5`
- `ndcg_at_5`

Regression:

- `rmse`
- `mae`
- `r2`

## Если хочется докинуть LLM

LLM здесь не заменяет ranking model.

Лучшее место для LLM:

- нормализация noisy category
- поиск ближайшей канонической категории
- weak explanation для operator/backend

Поддерживается локальный small-model resolver:

- включить `CASHBACK_ENABLE_LLM_RESOLVER=1`
- поднять локальную модель, например `qwen2.5:1.5b`
- по умолчанию код ожидает локальный `ollama` endpoint `http://127.0.0.1:11434`

Важный принцип:

- `LLM -> category understanding`
- не `LLM -> предсказывать user behavior вместо основной модели`

## Что не стоит ломать

- не менять смысл `score`, `estimated_spend`, `expected_spend` без синхронизации с backend
- не использовать `validate.csv` как ground truth для обучения или официальных метрик качества
- не возвращать `500` из-за неизвестного пользователя или странной категории
- не включать автообучение на старте сервиса

## Что менять безопаснее всего

- thresholds для `mapped / novel / fallback`
- LLM prompt для category normalization
- similarity-логика
- drift thresholds
- explainability reasons
