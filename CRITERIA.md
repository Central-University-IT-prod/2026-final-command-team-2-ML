# Criteria Responses

Короткий файл для быстрой проверки на защите: критерий -> что сделано.

## ML

### Реализация ML-компонента

- ML встроен в `POST /predict`
- модель не живет отдельно от продукта
- ответ содержит не только score, но и explainability

### Контур обучения, обновления и версионирования

- ручное обучение через `train.py`
- API-ручка `POST /train`
- артефакты версионируются в `models/model_bundle.pkl` и `models/model_metadata.json`
- readiness и training status выводятся в `GET /status`

### Обработка неопределенности

- `mapped`
- `novel`
- `fallback`
- для совсем непонятной категории возвращается `score=0`

### Объяснимость

- поле `reasons` в `POST /predict`
- отдельные объяснения для `mapped`, `novel`, `fallback`
- similarity указывается для сложных категорий

### Качество и валидация

- offline split: train / validation / test внутри `cb.csv`
- `validate.csv` не используется как truth для качества, а только как demo-month и taxonomy source
- classification metrics:
  - `roc_auc`
  - `precision_at_3`
  - `recall_at_3`
  - `precision_at_5`
  - `recall_at_5`
  - `ndcg_at_5`
- regression metrics:
  - `rmse`
  - `mae`
  - `r2`

### Мониторинг деградации

- `GET /status` показывает `drift_metrics`
- есть summary по:
  - category distribution drift
  - offer score shift
  - spend-feature shift
  - unseen category share

### Резервный режим

- сервис не автообучается при старте
- если модель не готова, `/status` явно показывает `model_ready=false`
- если bundle/inference временно недоступны, `POST /predict` может вернуться через popular fallback из metadata
- неизвестный пользователь не ломает сервис, а получает controlled error

### LLM

- добавлен optional local LLM resolver для подбора ближайшей категории
- по умолчанию ориентир на локальную small model `qwen2.5:1.5b`
- LLM не заменяет основную ranking-модель

## Backend

### Контракты API

- `GET /ping`
- `GET /status`
- `POST /train`
- `POST /predict`

### Ошибки

- unknown `client_id` -> controlled `4xx`
- model not ready -> popular fallback, а если fallback тоже недоступен -> `503`
- сверх-непонятная категория -> `score=0`, а не падение сервиса

### Наблюдаемость

- `GET /status` показывает:
  - readiness
  - training state
  - offline metrics
  - source of metrics and demo dataset
  - popular fallback readiness
  - drift
  - similarity summary
  - LLM resolver availability

## Product / Осознанность

### Почему такие метрики

- `precision@n` = меньше промахов
- `recall@n` = больше покрытие по клиентам/сценариям
- `r2` = насколько разумно оцениваем денежный потенциал

Подробнее:

- `docs/BUSINESS_METRICS.md`

### Почему такая архитектура

- без автообучения на старте
- с явной readiness-моделью
- с ручным train flow
- с fallback-слоем и резервным режимом

Подробнее:

- `docs/ARCHITECTURE.md`
