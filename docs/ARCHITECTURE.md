# Architecture

## Main Flow

1. Backend sends `client_id` and optional candidate categories to `POST /predict`.
2. API loads the current model bundle from `models/`.
3. Category resolver converts incoming labels into:
   - `supported`
   - `mapped`
   - `novel`
   - `fallback`
4. Classifier predicts activation probability.
5. Regressor predicts conditional spend.
6. Response returns:
   - `score`
   - `estimated_spend`
   - `expected_spend`
   - `reasons`
   - category-level status info

## Train Flow

1. Model is trained explicitly:
   - `python train.py --quick`
   - or `POST /train`
2. Training uses only `cb.csv` for offline split and quality metrics.
3. `validate.csv` is loaded only as:
   - demo-month dataset for live product demonstration
   - external taxonomy source for new category registry
4. Training builds:
   - feature schema
   - classifier
   - regressor
   - category registry
   - embedding similarity index
5. Artifacts are saved to:
   - `models/model_bundle.pkl`
   - `models/model_metadata.json`

## Startup Policy

- service does not auto-train on startup
- if artifacts are missing, API stays available but model is `not ready`
- readiness is visible in `GET /status`

## Error Handling

- unknown `client_id` -> controlled `4xx`
- missing / invalid model artifacts -> metadata-based popular fallback, or `503` if fallback is also unavailable
- extremely unclear category -> `score=0` with explicit reason

## Reserve Mode

The reserve mode is layered:

- if category is known -> normal scoring
- if category can be normalized -> `mapped`
- if category is new but still similar and present in demo taxonomy -> `novel`
- if category is weakly understood -> conservative `fallback`
- if category is too unclear -> zero-score refusal path
- if bundle or inference runtime fails -> popular global categories from metadata

## Drift

`GET /status` exposes a lightweight drift summary:

- latest month vs historical baseline
- category distribution drift via JS divergence
- offer score shift
- `gmv_prev_3m` shift
- share of categories outside the core taxonomy

States:

- `healthy`
- `watch`
- `alert`

## Local LLM Resolver

The LLM layer is optional.

Use case:

- prompt a local small instruct model for nearest canonical category
- accept answer only if confidence is high enough
- otherwise fall back to alias / embedding / heuristic logic

Default expectation:

- provider: `ollama`
- model: `qwen2.5:1.5b`
- endpoint: `http://127.0.0.1:11434`
