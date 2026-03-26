# Backend API

## Endpoints

- `GET /ping`
  - liveness probe
- `GET /status`
  - model readiness, metadata-backed quality summary and train state
- `POST /train`
  - explicit background training trigger
- `POST /predict`
  - main inference endpoint

## `POST /predict`

Request:

```json
{
  "client_id": "31471",
  "top_n": 3,
  "categories": ["Супермаркеты", "Медицина", "Маркетплейсы"]
}
```

Behavior:

- `client_id` must exist in the internal dataset
- omitted `categories` fall back to known user categories
- very unclear category can return `score=0` with explicit reasons
- if the main bundle is temporarily unavailable, service can switch to popular fallback categories from metadata

Errors:

- `422`
  - unknown `client_id`
  - invalid payload
- `503`
  - model artifacts are not ready and no reserve fallback is available

## `GET /status`

Fast endpoint based on `models/model_metadata.json`.

Main fields:

- `model_ready`
- `model_artifact_state`
- `training_status`
- `metric_source`
- `demo_data_source`
- `popular_fallback_status`
- `classification_metrics`
- `regression_metrics`
- `similarity_metrics`
- `drift_metrics`

## `POST /train`

Starts training explicitly instead of startup auto-training.

Training uses `cb.csv` for offline fit/evaluation and `validate.csv` only as demo-month / taxonomy input.

Minimal request:

```json
{
  "quick": true
}
```
