from __future__ import annotations

import argparse
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, status as http_status
from pydantic import BaseModel, ConfigDict, Field

from pipeline import (
    get_model_artifact_state,
    get_status,
    predict,
    start_training_job,
    warm_reserve_mode_caches,
)


TRAIN_PASSWORD_FILE = Path(os.environ.get("CASHBACK_TRAIN_PASSWORD_FILE", "train_password.txt"))


def ensure_model_bundle() -> None:
    artifact_state = get_model_artifact_state()
    if artifact_state["state"] == "ready":
        print(f"Model artifacts ready. Version={artifact_state['actual_version']}")
        return
    raise RuntimeError(
        "Model artifacts are not ready. Start training explicitly through POST /train or run train.py."
    )


@asynccontextmanager
async def lifespan(_: FastAPI):
    artifact_state = get_model_artifact_state()
    print(f"FastAPI lifespan started. model_artifact_state={artifact_state['state']}")
    if artifact_state["state"] != "ready":
        reserve_mode_state = warm_reserve_mode_caches()
        fallback_state = "ready" if reserve_mode_state["popular_fallback_ready"] else "unavailable"
        print(
            "Reserve mode warmup finished. "
            f"popular_fallback={fallback_state}, known_user_count={reserve_mode_state['known_user_count']}"
        )
    yield


app = FastAPI(
    title="Cashback Recommendation API",
    version="3.0.0",
    lifespan=lifespan,
    description=(
        "Category-first cashback recommendation service.\n\n"
        "The API works only with users already present in the internal data.\n"
        "It ranks product categories, supports new categories through normalization and fallback logic, "
        "and returns explainable spend-oriented recommendations.\n\n"
        "The service uses two ML models:\n"
        "- classification model: predicts probability of category activation\n"
        "- linear spend model: predicts expected user spend in money for the category\n\n"
        "Training uses a user-level train/validation/test split built from `cb.csv`.\n"
        "`validate.csv` is used only as demo-month input and as an external taxonomy source for new categories.\n"
        "Validation is used for model selection and early stopping. Final metrics in `/status` are reported on the offline test split.\n\n"
        "The service loads ready model artifacts from `/models`.\n"
        "If artifacts are missing, the service stays in not-ready state until manual training is started."
    ),
)


class PredictRequest(BaseModel):
    client_id: str = Field(..., description="Known user identifier from the internal dataset.")
    top_n: int | None = Field(
        default=None,
        ge=1,
        description="Optional limit for the number of returned categories. If omitted, the service default is used.",
    )
    categories: list[str] | None = Field(
        default=None,
        description=(
            "Optional product categories. They may include canonical model categories or new categories from the "
            "extended validation taxonomy. If omitted, the service falls back to known user categories."
        ),
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "client_id": "31471",
                "top_n": 10,
                "categories": [
                    "Duty Free",
                    "Авиабилеты",
                    "Автосалоны",
                    "Автоуслуги",
                    "Аптеки",
                    "Гаджеты и техника",
                    "Госуслуги",
                    "Детские товары",
                    "Другое",
                    "Ж/д билеты",
                    "ЖКХ",
                    "Животные",
                    "Заправки",
                    "Интернет",
                    "Искусство",
                    "Каршеринг",
                    "Кино",
                    "Книги и канцтовары",
                    "Красота",
                    "Лотереи",
                    "Маркетплейсы",
                    "Медицина",
                    "Местный транспорт",
                    "Металлы в слитках",
                    "Мобильная связь",
                    "Музыка",
                    "НКО",
                    "Наличные",
                    "Образование",
                    "Одежда и обувь",
                    "Онлайн-кинотеатры",
                    "Отели",
                    "Охрана",
                    "Парковки",
                    "Переводы",
                    "Платные дороги",
                    "Подарки и творчество",
                    "Развлечения",
                    "Различные товары",
                    "Различные услуги",
                    "Ремонт и мебель",
                    "Рестораны",
                    "Самокаты",
                    "Связь",
                    "Сервис",
                    "Спорттовары",
                    "Супермаркеты",
                    "Такси",
                    "Тренировки",
                    "Турагентства",
                    "Фастфуд",
                    "Финансы",
                    "Фото и копицентры",
                    "Цветы",
                    "Цифровые товары",
                    "Штрафы",
                    "Экосистема Сбер",
                    "Экосистема Яндекс",
                    "Ювелирные изделия и часы",
                ],
            }
        }
    )


class PredictionItem(BaseModel):
    category: str = Field(..., description="Requested product category from backend or UI.")
    canonical_category: str | None = Field(
        default=None,
        description="Canonical model category used for scoring. Null if the category was scored via fallback without mapping.",
    )
    category_status: str = Field(..., description="How the category was handled by the model: `supported`, `mapped`, `novel` or `fallback`.")
    mapping_source: str = Field(..., description="Category normalization source: `supported`, `alias`, `embedding`, `heuristic` or `fallback`.")
    mapping_confidence: float = Field(..., description="Confidence of category normalization.")
    score: float = Field(..., description="Final ranking score.")
    estimated_spend: float = Field(..., description="Predicted conditional user spend amount in money for this category if the category is relevant.")
    expected_spend: float = Field(..., description="Probability-weighted expected spend: `score * estimated_spend`.")
    reasons: list[str] = Field(..., description="Top business-readable reasons for the returned score.")


class CategoryMetricsItem(BaseModel):
    requested_category_count: int = Field(..., description="How many product categories were evaluated in the request.")
    returned_category_count: int = Field(..., description="How many scored categories were returned.")
    supported_count: int = Field(..., description="Count of categories scored directly by the core model taxonomy.")
    mapped_count: int = Field(..., description="Count of categories normalized to a supported model category.")
    novel_count: int = Field(..., description="Count of new categories scored through novel-category logic.")
    fallback_count: int = Field(..., description="Count of categories scored through fallback logic.")
    average_score: float = Field(..., description="Average final score across the returned categories.")
    average_estimated_spend: float = Field(..., description="Average conditional predicted spend across the returned categories.")
    average_expected_spend: float = Field(..., description="Average probability-weighted expected spend across the returned categories.")


class PredictResponse(BaseModel):
    predictions: list[PredictionItem] = Field(..., description="Scored categories with explicit support/mapping/fallback status.")
    category_metrics: CategoryMetricsItem = Field(..., description="Summary metrics for the returned category batch.")


class StatusResponse(BaseModel):
    models_loaded: bool
    model_ready: bool
    model_artifact_state: str
    model_load_error: str | None = None
    model_bundle_path: str
    version: str | None = None
    spend_model_type: str | None = None
    metric_source: str | None = None
    demo_data_source: str | None = None
    trained_at_utc: str | None = None
    holdout_month: str | None = None
    supported_category_count: int = 0
    registry_category_count: int = 0
    validate_only_category_count: int
    category_registry_metrics: dict[str, int] | None = None
    validate_taxonomy_metrics: dict[str, float] | None = None
    similarity_metrics: dict[str, float | int] | None = None
    drift_metrics: dict[str, float | int | str] | None = None
    popular_fallback_status: dict[str, object | None] | None = None
    llm_resolver_status: dict[str, object | None]
    training_status: dict[str, object | None]
    train_rows: int | None = None
    validation_rows: int | None = None
    test_rows: int | None = None
    validation_classification_metrics: dict[str, float] | None = None
    dummy_validation_classification_metrics: dict[str, float] | None = None
    validation_regression_metrics: dict[str, float] | None = None
    dummy_validation_regression_metrics: dict[str, float] | None = None
    classification_metrics: dict[str, float] | None = None
    dummy_classification_metrics: dict[str, float] | None = None
    regression_metrics: dict[str, float] | None = None
    dummy_regression_metrics: dict[str, float] | None = None


class TrainRequest(BaseModel):
    quick: bool = Field(default=False, description="Use a light training preset for smoke or local validation.")
    password: str | None = Field(default=None, description="Password for protected manual training endpoint.")
    classifier_iterations: int | None = Field(default=None, ge=1)
    regressor_iterations: int | None = Field(default=None, ge=1)
    early_stopping_rounds: int = Field(default=100, ge=1)
    max_train_rows: int | None = Field(default=None, ge=1)
    max_validation_rows: int | None = Field(default=None, ge=1)

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "quick": True,
                "password": ""
            }
        }
    )


class TrainResponse(BaseModel):
    state: str
    job_id: str | None = None
    started_at_utc: str | None = None
    finished_at_utc: str | None = None
    last_success_at_utc: str | None = None
    last_error: str | None = None


def _read_train_password() -> str | None:
    if not TRAIN_PASSWORD_FILE.exists():
        return None
    value = TRAIN_PASSWORD_FILE.read_text(encoding="utf-8").strip()
    return value or None


def _ensure_train_password(password: str | None) -> None:
    expected_password = _read_train_password()
    if expected_password is None:
        return
    if password != expected_password:
        raise HTTPException(
            status_code=http_status.HTTP_403_FORBIDDEN,
            detail=(
                f"Training endpoint is protected. Provide correct password from '{TRAIN_PASSWORD_FILE.name}' "
                "in POST /train request body."
            ),
        )


@app.get(
    "/ping",
    summary="Healthcheck",
    description="Returns service availability. Does not trigger model inference.",
)
def ping() -> dict[str, str]:
    return {"message": "pong"}


@app.get(
    "/status",
    response_model=StatusResponse,
    summary="Model and system status",
    description=(
        "Returns current model version, training timestamp and validation/test metrics.\n\n"
        "Classification metric: ROC-AUC.\n"
        "Ranking metrics: Precision@3/5, Recall@3/5 and NDCG@5.\n"
        "Regression metrics: RMSE, MAE and R2 on estimated monthly spend.\n"
        "Offline metrics are computed on an internal cb.csv split.\n"
        "The response also includes model readiness, training status, demo taxonomy summary, popular fallback readiness, category similarity summary and drift signals."
    ),
)
def status() -> StatusResponse:
    return StatusResponse(**get_status())


@app.post(
    "/predict",
    response_model=PredictResponse,
    summary="Predict cashback categories",
    description=(
        "Main production prediction endpoint.\n\n"
        "Works only for users already present in the internal dataset.\n\n"
        "Request fields:\n"
        "- `client_id`: existing user identifier\n"
        "- `categories`: optional product categories from backend or UI\n\n"
        "Response fields:\n"
        "- `canonical_category`: model category used for scoring\n"
        "- `category_status`: `supported`, `mapped`, `novel` or `fallback`\n"
        "- `score`: final ranking score\n"
        "- `estimated_spend`: conditional predicted spend amount, not cashback payout\n"
        "- `expected_spend`: probability-weighted expected spend\n"
        "- `category_metrics`: batch-level summary for supported / mapped / novel / fallback categories\n"
        "- `reasons`: explainability output for product and business teams"
    ),
)
def predict_endpoint(payload: PredictRequest) -> PredictResponse:
    try:
        result = predict(client_id=payload.client_id, categories=payload.categories, top_n=payload.top_n)
    except ValueError as exc:
        raise HTTPException(status_code=http_status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=http_status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    return PredictResponse(**result)


@app.post(
    "/train",
    response_model=TrainResponse,
    status_code=http_status.HTTP_202_ACCEPTED,
    summary="Start manual model training",
    description=(
        "Starts model training in the background.\n\n"
        "Use this endpoint instead of startup auto-training. "
        "The current training state is always visible in `/status`."
    ),
)
def train_endpoint(payload: TrainRequest) -> TrainResponse:
    _ensure_train_password(payload.password)
    training_state = start_training_job(
        quick=payload.quick,
        classifier_iterations=payload.classifier_iterations,
        regressor_iterations=payload.regressor_iterations,
        early_stopping_rounds=payload.early_stopping_rounds,
        max_train_rows=payload.max_train_rows,
        max_validation_rows=payload.max_validation_rows,
    )
    return TrainResponse(
        state=str(training_state.get("state", "idle")),
        job_id=training_state.get("job_id"),
        started_at_utc=training_state.get("started_at_utc"),
        finished_at_utc=training_state.get("finished_at_utc"),
        last_success_at_utc=training_state.get("last_success_at_utc"),
        last_error=training_state.get("last_error"),
    )


if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser(description="Run cashback recommendation API server.")
    parser.add_argument(
        "--no-train",
        action="store_true",
        help=(
            "Deprecated flag kept for backward compatibility. "
            "The API no longer auto-trains on startup and always expects explicit training through train.py or POST /train."
        ),
    )
    args = parser.parse_args()

    if args.no_train:
        os.environ["CASHBACK_NO_TRAIN"] = "1"
        print("Starting API with deprecated --no-train flag. Startup auto-training is already disabled by default.")

    uvicorn.run(app, host="0.0.0.0", port=8008, reload=False)
