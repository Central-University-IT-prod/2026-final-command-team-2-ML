from __future__ import annotations

import ast
import json
import math
import os
import pickle
import threading
import traceback
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_FAMILY_VERSION = "2.9.3"
MODEL_VERSION = f"{MODEL_FAMILY_VERSION}"
MODEL_BUNDLE_PATH = MODELS_DIR / "model_bundle.pkl"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"
DEFAULT_TOP_N = 10
DEFAULT_CLASSIFIER_ITERATIONS = 1400
DEFAULT_REGRESSOR_ITERATIONS = 700
VERBOSE = 50

USER_ID_COL = "client_id"
MONTH_COL = "hcb_month"
CATEGORY_COL = "loyalty_cashback_category_nm"
CLASSIFICATION_TARGET = "active_flg"
INTERNAL_REGRESSION_TARGET = "cashback"
EXTERNAL_GMV_TARGET = "validate_gmv"
OFFLINE_CLASSIFICATION_TARGET = "validate_target"
OFFLINE_REGRESSION_TARGET = EXTERNAL_GMV_TARGET
SNAPSHOT_MONTH_COL = "offer_snapshot_month"

OFFERS_COLUMNS = [
    "party_rk",
    MONTH_COL,
    CATEGORY_COL,
    "date_first_trnx_prev_3m",
    "gmv_prev_3m",
    "num_trnx_prev_3m",
    "hcash_cashback_prev_3m",
    "gmv_with_cb_prev_3m",
    "offer_score",
    CLASSIFICATION_TARGET,
    "gmv",
    INTERNAL_REGRESSION_TARGET,
]

VALIDATE_COLUMNS = [
    "party_rk",
    MONTH_COL,
    CATEGORY_COL,
    "gmv",
]

SAFE_USER_PROFILE_COLUMNS = [
    MONTH_COL,
    USER_ID_COL,
    "soc_dem___gender_cd",
    "soc_dem___education_level_cd",
    "soc_dem___marital_status_cd",
    "soc_dem___children_cnt",
    "soc_dem___foreign_flg",
    "soc_dem___age_bucket",
    "soc_dem___income_bucket",
    "lifestyle___super_cnt",
    "lifestyle___super_ordered_month_cnt",
    "lifestyle___super_cnt_30",
    "lifestyle___super_cnt_90",
    "lifestyle___super_cnt_180",
    "lifestyle___super_cnt_365",
    "lifestyle___super_sum",
    "lifestyle___super_sum_30",
    "lifestyle___super_sum_90",
    "lifestyle___super_sum_180",
    "lifestyle___super_sum_365",
    "lifestyle___super_last_order_days_ago",
    "lifestyle___super_first_order_days_ago",
    "lifestyle___super_cashback_sum",
    "lifestyle___super_cashback_sum_30",
    "lifestyle___super_cashback_sum_90",
    "lifestyle___super_cashback_sum_180",
    "lifestyle___super_cashback_sum_365",
    "lifestyle___fuel_cnt_365",
    "lifestyle___air_cnt_365",
    "lifestyle___afisha_sum_365",
    "mb_session___cnt_90",
    "mb_session___duration_sec_sum_90",
    "mb_session___min_days_ago",
    "loyalty_cashback_category_nm_arr",
]

USER_CATEGORICAL_COLUMNS = [
    "soc_dem___gender_cd",
    "soc_dem___education_level_cd",
    "soc_dem___marital_status_cd",
    "soc_dem___foreign_flg",
    "soc_dem___age_bucket",
    "soc_dem___income_bucket",
]

CAMPAIGN_KEYWORD_RULES: dict[str, tuple[str, ...]] = {
    "Аптеки": ("аптек", "pharmacy", "м.косметик", "золотое яблоко", "лэтуаль"),
    "Рестораны": ("ресторан", "кафе", "coffee", "кофе", "суши", "pizza", "пицц", "бургер", "шаверм", "tanuki", "якитория"),
    "Фастфуд": ("fast", "фаст", "burger", "бург", "шаверм", "шаурм", "чебур"),
    "Ремонт и мебель": ("мебел", "ремонт", "divan", "hoff", "fandeco", "matras", "матрас"),
    "Одежда и обувь": ("lamoda", "lime", "maag", "kari", "intimissimi", "shopping", "шопинг", "обув", "одежд"),
    "Развлечения": ("кино", "cinema", "киномакс", "каро", "синема", "афиша", "vr", "horror"),
    "Супермаркеты": ("spar", "дикси", "перекр", "магнит", "пятер", "pyater", "супермар", "доставка"),
    "Заправки": ("топливо", "заправ", "fuel", "gas", "азс"),
    "Автоуслуги": ("авто", "автосервис", "мойка", "детейл", "шиномонтаж", "car"),
    "Ж/д билеты": ("ж/д", "поезд", "rail"),
    "Такси": ("такси", "taxi"),
    "Цветы": ("цвет", "flowers", "букет", "flor"),
    "Красота": ("beauty", "nail", "brow", "эпиляц", "лазер", "barber", "spa"),
    "Спорттовары": ("спорт", "fit", "fitness", "pilates"),
    "Образование": ("школ", "academy", "академ", "образов", "язык"),
    "Книги и канцтовары": ("книг", "канц", "print", "типограф"),
    "Животные": ("pet", "zoo", "грумер", "ветер", "живот"),
    "Искусство": ("art", "искус", "худож", "музе"),
    "Музыка": ("music", "музык"),
    "Каршеринг": ("каршер", "carsharing"),
    "Подарки и творчество": ("подар", "творч", "сувенир"),
}

CATEGORY_ALIAS_RULES: dict[str, str] = {
    "Авиабилеты": "Ж/д билеты",
    "Автосалоны": "Автоуслуги",
    "Детские товары": "Одежда и обувь",
    "Кино": "Развлечения",
    "Лотереи": "Развлечения",
    "Медицина": "Аптеки",
    "Местный транспорт": "Такси",
    "Онлайн-кинотеатры": "Развлечения",
    "Отели": "Ж/д билеты",
    "Парковки": "Автоуслуги",
    "Платные дороги": "Автоуслуги",
    "Самокаты": "Каршеринг",
    "Тренировки": "Спорттовары",
    "Турагентства": "Ж/д билеты",
    "Фото и копицентры": "Книги и канцтовары",
    "Штрафы": "Автоуслуги",
    "Ювелирные изделия и часы": "Подарки и творчество",
}

CATEGORY_MAPPING_PENALTIES: dict[str, float] = {
    "supported": 1.0,
    "alias": 0.96,
    "llm": 0.95,
    "embedding": 0.93,
    "heuristic": 0.88,
    "novel": 0.82,
    "fallback": 0.75,
}

NOVEL_CATEGORY_MIN_VALIDATE_EVENTS = 50
EMBEDDING_MATCH_THRESHOLD = 0.42
EMBEDDING_NOVEL_THRESHOLD = 0.24
UNKNOWN_CATEGORY_ZERO_SCORE_THRESHOLD = 0.12
POPULAR_FALLBACK_CATEGORY_LIMIT = 50

METRIC_K_VALUES = (3, 5)
DRIFT_JS_HEALTHY_THRESHOLD = 0.08
DRIFT_JS_ALERT_THRESHOLD = 0.16
DRIFT_UNSEEN_HEALTHY_THRESHOLD = 0.02
DRIFT_UNSEEN_ALERT_THRESHOLD = 0.07
DRIFT_SCORE_DELTA_HEALTHY_THRESHOLD = 0.08
DRIFT_SCORE_DELTA_ALERT_THRESHOLD = 0.18

LLM_PROVIDER = os.environ.get("CASHBACK_LLM_PROVIDER", "ollama").strip().lower() or "ollama"
LLM_ENDPOINT = os.environ.get("CASHBACK_LLM_ENDPOINT", "http://127.0.0.1:11434").strip()
LLM_MODEL = os.environ.get("CASHBACK_LLM_MODEL", "qwen2.5:1.5b").strip()
LLM_TIMEOUT_SEC = float(os.environ.get("CASHBACK_LLM_TIMEOUT_SEC", "8"))
LLM_CONFIDENCE_THRESHOLD = float(os.environ.get("CASHBACK_LLM_CONFIDENCE_THRESHOLD", "0.55"))

_TRAINING_STATE_LOCK = threading.Lock()
_TRAINING_STATE: dict[str, Any] = {
    "state": "idle",
    "job_id": None,
    "started_at_utc": None,
    "finished_at_utc": None,
    "last_success_at_utc": None,
    "last_error": None,
    "last_error_traceback": None,
    "last_config": None,
}

RUNTIME_QUICK_CLASSIFIER_ITERATIONS = 120
RUNTIME_QUICK_REGRESSOR_ITERATIONS = 120
RUNTIME_QUICK_EARLY_STOPPING_ROUNDS = 20


@dataclass(frozen=True)
class ClassificationMetrics:
    roc_auc: float = 0.0
    precision_at_3: float = 0.0
    recall_at_3: float = 0.0
    precision_at_5: float = 0.0
    recall_at_5: float = 0.0
    ndcg_at_5: float = 0.0


@dataclass(frozen=True)
class RegressionMetrics:
    rmse: float = 0.0
    mae: float = 0.0
    r2: float = 0.0


@dataclass
class CategoryEmbeddingIndex:
    vectorizer: TfidfVectorizer
    prototype_matrix: Any
    prototype_categories: list[str]
    prototype_texts: list[str]
    prototype_sources: list[str]


@dataclass(frozen=True)
class TrainingMetadata:
    version: str
    trained_at_utc: str
    holdout_month: str
    train_rows: int
    validation_rows: int
    test_rows: int
    validation_classification: ClassificationMetrics = ClassificationMetrics()
    validation_regression: RegressionMetrics = RegressionMetrics()
    dummy_validation_classification: ClassificationMetrics = ClassificationMetrics()
    dummy_validation_regression: RegressionMetrics = RegressionMetrics()
    classification: ClassificationMetrics = ClassificationMetrics()
    regression: RegressionMetrics = RegressionMetrics()
    dummy_classification: ClassificationMetrics = ClassificationMetrics()
    dummy_regression: RegressionMetrics = RegressionMetrics()


@dataclass
class ModelBundle:
    classifier: CatBoostClassifier
    regressor: Any
    category_embedding_index: CategoryEmbeddingIndex | None
    feature_columns: list[str]
    categorical_features: list[str]
    numeric_fill_values: dict[str, float]
    inference_users: pd.DataFrame
    inference_context: dict[str, pd.DataFrame]
    latest_offer_rows: pd.DataFrame
    category_registry: pd.DataFrame
    spend_cap: float
    metadata: TrainingMetadata
    all_categories: list[str]
    default_top_n: int = 10
    training_config: dict[str, Any] | None = None
    data_sources: dict[str, Any] | None = None


def get_model_artifact_paths() -> tuple[Path, Path]:
    return MODEL_BUNDLE_PATH, MODEL_METADATA_PATH


def ensure_models_dir() -> Path:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    return MODELS_DIR


def runtime_training_enabled() -> bool:
    # Kept for backward compatibility in the API layer and tests.
    # Runtime auto-training on startup is intentionally disabled.
    return False


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _describe_data_source(path: Path) -> dict[str, Any]:
    resolved_path = path.resolve()
    exists = resolved_path.exists()
    stat = resolved_path.stat() if exists else None
    return {
        "path": str(resolved_path),
        "exists": exists,
        "size_bytes": int(stat.st_size) if stat is not None else 0,
        "modified_at_utc": datetime.fromtimestamp(stat.st_mtime, tz=UTC).isoformat() if stat is not None else None,
    }


def _copy_training_state() -> dict[str, Any]:
    with _TRAINING_STATE_LOCK:
        return dict(_TRAINING_STATE)


def _update_training_state(**updates: Any) -> dict[str, Any]:
    with _TRAINING_STATE_LOCK:
        _TRAINING_STATE.update(updates)
        return dict(_TRAINING_STATE)


def get_training_status() -> dict[str, Any]:
    return _copy_training_state()


def _is_truthy_env(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in {"1", "true", "yes", "on"}


def _normalize_numeric(value: Any) -> float:
    if value is None:
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    text = str(value).strip().replace("\xa0", " ").replace(" ", "").replace(",", ".")
    if not text:
        return np.nan
    try:
        return float(text)
    except ValueError:
        return np.nan


def _normalize_category(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).replace("\xa0", " ").strip()
    return " ".join(text.split())


def _safe_parse_array(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    text = str(value).strip()
    if not text:
        return []
    try:
        parsed = ast.literal_eval(text)
    except Exception:
        return [text]
    if isinstance(parsed, list):
        return parsed
    if isinstance(parsed, tuple):
        return list(parsed)
    return [parsed]


def _coerce_numeric_columns(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    converted = df.copy()
    for column in columns:
        if column in converted.columns:
            converted[column] = converted[column].map(_normalize_numeric)
    return converted


def _clip_non_negative(values: Sequence[float] | np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(values, dtype=float), a_min=0.0, a_max=None)


def _month_index(series: pd.Series) -> pd.Series:
    normalized = pd.to_datetime(series, errors="coerce")
    return normalized.dt.year * 12 + normalized.dt.month


def _safe_roc_auc(y_true: Sequence[int], scores: Sequence[float]) -> float:
    y = pd.Series(y_true).astype(int)
    if y.nunique() < 2:
        return 0.5
    return float(roc_auc_score(y, scores))


def _ranking_group_columns(frame: pd.DataFrame) -> list[str]:
    return [USER_ID_COL, MONTH_COL] if MONTH_COL in frame.columns else [USER_ID_COL]


def _precision_at_k(frame: pd.DataFrame, score_column: str, target_column: str, k: int) -> float:
    group_columns = _ranking_group_columns(frame)
    ranked = frame.sort_values(group_columns + [score_column], ascending=[True] * len(group_columns) + [False]).copy()
    ranked["rank_within_group"] = ranked.groupby(group_columns).cumcount() + 1
    top_k = ranked.loc[ranked["rank_within_group"] <= k]
    if top_k.empty:
        return 0.0
    per_group_precision = top_k.groupby(group_columns, dropna=False)[target_column].mean()
    return float(per_group_precision.mean()) if not per_group_precision.empty else 0.0


def _recall_at_k(frame: pd.DataFrame, score_column: str, target_column: str, k: int) -> float:
    group_columns = _ranking_group_columns(frame)
    ranked = frame.sort_values(group_columns + [score_column], ascending=[True] * len(group_columns) + [False]).copy()
    ranked["rank_within_group"] = ranked.groupby(group_columns).cumcount() + 1
    top_k = ranked.loc[ranked["rank_within_group"] <= k].copy()
    if top_k.empty:
        return 0.0

    positives_per_group = frame.groupby(group_columns, dropna=False)[target_column].sum().replace(0.0, np.nan)
    hits_per_group = top_k.groupby(group_columns, dropna=False)[target_column].sum()
    recall = (hits_per_group / positives_per_group).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return float(recall.mean()) if not recall.empty else 0.0


def _ndcg_at_k(frame: pd.DataFrame, score_column: str, target_column: str, k: int) -> float:
    group_columns = _ranking_group_columns(frame)
    sorted_frame = frame.sort_values(group_columns + [score_column], ascending=[True] * len(group_columns) + [False])
    ndcg_values: list[float] = []
    discounts = 1.0 / np.log2(np.arange(2, k + 2, dtype=float))

    for _, group in sorted_frame.groupby(group_columns, sort=False, dropna=False):
        relevances = group[target_column].to_numpy(dtype=float)
        if relevances.size == 0:
            continue
        top_relevances = relevances[:k]
        dcg = float(np.sum(top_relevances * discounts[: len(top_relevances)]))
        ideal_relevances = np.sort(relevances)[::-1][:k]
        ideal_dcg = float(np.sum(ideal_relevances * discounts[: len(ideal_relevances)]))
        ndcg_values.append(dcg / ideal_dcg if ideal_dcg > 0 else 0.0)

    return float(np.mean(ndcg_values)) if ndcg_values else 0.0


def _dummy_ranking_scores(frame: pd.DataFrame) -> np.ndarray:
    hash_columns = [column for column in [USER_ID_COL, MONTH_COL, CATEGORY_COL] if column in frame.columns]
    hashed = pd.util.hash_pandas_object(frame[hash_columns].astype(str), index=False).to_numpy(dtype=np.uint64)
    return hashed.astype(np.float64) / np.float64(np.iinfo(np.uint64).max)


def load_offers(path: Path | None = None) -> pd.DataFrame:
    offers_path = path or DATA_DIR / "cb.csv"
    offers = pd.read_csv(offers_path, usecols=OFFERS_COLUMNS)
    offers = offers.rename(columns={"party_rk": USER_ID_COL})
    offers[USER_ID_COL] = offers[USER_ID_COL].astype(str)
    offers[MONTH_COL] = pd.to_datetime(offers[MONTH_COL], errors="coerce")
    offers["date_first_trnx_prev_3m"] = pd.to_datetime(offers["date_first_trnx_prev_3m"], errors="coerce")
    offers[CATEGORY_COL] = offers[CATEGORY_COL].map(_normalize_category)
    offers = _coerce_numeric_columns(
        offers,
        [
            "gmv_prev_3m",
            "num_trnx_prev_3m",
            "hcash_cashback_prev_3m",
            "gmv_with_cb_prev_3m",
            "offer_score",
            CLASSIFICATION_TARGET,
            "gmv",
            INTERNAL_REGRESSION_TARGET,
        ],
    )
    offers = offers.sort_values([USER_ID_COL, MONTH_COL, CATEGORY_COL]).reset_index(drop=True)
    return offers


@lru_cache(maxsize=1)
def load_default_offers_cached() -> pd.DataFrame:
    return load_offers().copy()


@lru_cache(maxsize=1)
def load_known_user_ids_cached() -> frozenset[str]:
    users = load_users()
    return frozenset(users[USER_ID_COL].astype(str).tolist())


def load_validate_events(path: Path | None = None) -> pd.DataFrame:
    validate_path = path or DATA_DIR / "validate.csv"
    if not validate_path.exists():
        return pd.DataFrame(columns=[USER_ID_COL, MONTH_COL, CATEGORY_COL, EXTERNAL_GMV_TARGET, OFFLINE_CLASSIFICATION_TARGET])
    validate = pd.read_csv(validate_path, usecols=VALIDATE_COLUMNS)
    validate = validate.rename(columns={"party_rk": USER_ID_COL})
    validate[USER_ID_COL] = validate[USER_ID_COL].astype(str)
    validate[MONTH_COL] = pd.to_datetime(validate[MONTH_COL], errors="coerce")
    validate[CATEGORY_COL] = validate[CATEGORY_COL].map(_normalize_category)
    validate["gmv"] = _clip_non_negative(pd.to_numeric(validate["gmv"], errors="coerce").fillna(0.0))
    validate = validate.groupby([USER_ID_COL, MONTH_COL, CATEGORY_COL], as_index=False).agg(validate_gmv=("gmv", "sum"))
    validate[OFFLINE_CLASSIFICATION_TARGET] = 1
    return validate


def prepare_users(raw_users: pd.DataFrame) -> pd.DataFrame:
    prepared = raw_users.copy()
    for column in SAFE_USER_PROFILE_COLUMNS:
        if column not in prepared.columns:
            prepared[column] = np.nan

    prepared[USER_ID_COL] = prepared[USER_ID_COL].astype(str)
    prepared[MONTH_COL] = pd.to_datetime(prepared[MONTH_COL], errors="coerce")

    numeric_columns = [
        column
        for column in SAFE_USER_PROFILE_COLUMNS
        if column not in {MONTH_COL, USER_ID_COL, *USER_CATEGORICAL_COLUMNS, "loyalty_cashback_category_nm_arr"}
    ]
    prepared = _coerce_numeric_columns(prepared, numeric_columns)

    prepared["candidate_categories"] = prepared["loyalty_cashback_category_nm_arr"].apply(
        lambda values: [_normalize_category(item) for item in _safe_parse_array(values) if _normalize_category(item)]
    )
    prepared["candidate_category_count"] = prepared["candidate_categories"].map(len).astype(float)
    prepared["has_known_candidates"] = (prepared["candidate_category_count"] > 0).astype(float)
    prepared = prepared.drop(columns=["loyalty_cashback_category_nm_arr"])

    rename_map = {
        column: f"user_{column}"
        for column in prepared.columns
        if column not in {USER_ID_COL, MONTH_COL, "candidate_categories"}
    }
    prepared = prepared.rename(columns=rename_map)
    return prepared


def load_users(path: Path | None = None) -> pd.DataFrame:
    users_path = path or DATA_DIR / "dano.tsv"
    raw_users = pd.read_csv(
        users_path,
        sep="\t",
        usecols=lambda column: column in SAFE_USER_PROFILE_COLUMNS,
        low_memory=False,
    )
    return prepare_users(raw_users)


def build_history_context(history_offers: pd.DataFrame, users: pd.DataFrame) -> dict[str, pd.DataFrame]:
    category_history = history_offers.groupby(CATEGORY_COL, as_index=False).agg(
        history_category_activation_rate=(CLASSIFICATION_TARGET, "mean"),
        history_category_offer_count=(CLASSIFICATION_TARGET, "size"),
        history_category_mean_offer_score=("offer_score", "mean"),
        history_category_mean_gmv_prev_3m=("gmv_prev_3m", "mean"),
        history_category_mean_num_trnx_prev_3m=("num_trnx_prev_3m", "mean"),
        history_category_mean_cashback=(INTERNAL_REGRESSION_TARGET, "mean"),
    )

    user_category_history = history_offers.groupby([USER_ID_COL, CATEGORY_COL], as_index=False).agg(
        user_category_history_count=(CLASSIFICATION_TARGET, "size"),
        user_category_history_activation_rate=(CLASSIFICATION_TARGET, "mean"),
        user_category_mean_offer_score=("offer_score", "mean"),
        user_category_mean_gmv_prev_3m=("gmv_prev_3m", "mean"),
        user_category_mean_num_trnx_prev_3m=("num_trnx_prev_3m", "mean"),
        user_category_mean_cashback=(INTERNAL_REGRESSION_TARGET, "mean"),
        user_category_last_seen_month=(MONTH_COL, "max"),
    )

    user_history = history_offers.groupby(USER_ID_COL, as_index=False).agg(
        user_history_offer_count=(CLASSIFICATION_TARGET, "size"),
        user_history_active_rate=(CLASSIFICATION_TARGET, "mean"),
        user_history_category_diversity=(CATEGORY_COL, "nunique"),
        user_history_total_gmv_prev_3m=("gmv_prev_3m", "sum"),
        user_history_total_num_trnx_prev_3m=("num_trnx_prev_3m", "sum"),
        user_history_total_cashback_prev_3m=("hcash_cashback_prev_3m", "sum"),
        user_history_mean_offer_score=("offer_score", "mean"),
    )

    segment_source = history_offers.merge(
        users[
            [
                USER_ID_COL,
                MONTH_COL,
                "user_soc_dem___gender_cd",
                "user_soc_dem___age_bucket",
                "user_soc_dem___income_bucket",
            ]
        ],
        on=[USER_ID_COL, MONTH_COL],
        how="left",
    )
    segment_history = segment_source.groupby(
        [CATEGORY_COL, "user_soc_dem___gender_cd", "user_soc_dem___age_bucket"],
        as_index=False,
    ).agg(
        segment_activation_rate=(CLASSIFICATION_TARGET, "mean"),
        segment_offer_count=(CLASSIFICATION_TARGET, "size"),
    )

    return {
        "category_history": category_history,
        "user_category_history": user_category_history,
        "user_history": user_history,
        "segment_history": segment_history,
    }


def _add_rank_features(frame: pd.DataFrame) -> pd.DataFrame:
    ranked = frame.copy()
    ranked["candidate_set_size"] = ranked.groupby([USER_ID_COL, MONTH_COL])[CATEGORY_COL].transform("size").astype(float)
    for source_column, target_column in [
        ("offer_score", "offer_score_rank_pct"),
        ("gmv_prev_3m", "gmv_prev_3m_rank_pct"),
        ("num_trnx_prev_3m", "num_trnx_prev_3m_rank_pct"),
    ]:
        rank = ranked.groupby([USER_ID_COL, MONTH_COL])[source_column].rank(method="average", ascending=False)
        denominator = (ranked["candidate_set_size"] - 1.0).clip(lower=1.0)
        ranked[target_column] = 1.0 - ((rank - 1.0) / denominator)
    return ranked


def build_feature_frame(offers_or_candidates: pd.DataFrame, users: pd.DataFrame, context: dict[str, pd.DataFrame]) -> pd.DataFrame:
    frame = offers_or_candidates.copy()
    if "party_rk" in frame.columns:
        frame = frame.rename(columns={"party_rk": USER_ID_COL})

    frame[USER_ID_COL] = frame[USER_ID_COL].astype(str)
    frame[MONTH_COL] = pd.to_datetime(frame[MONTH_COL], errors="coerce")
    frame[CATEGORY_COL] = frame[CATEGORY_COL].map(_normalize_category)
    frame["date_first_trnx_prev_3m"] = pd.to_datetime(frame.get("date_first_trnx_prev_3m"), errors="coerce")
    if SNAPSHOT_MONTH_COL not in frame.columns:
        frame[SNAPSHOT_MONTH_COL] = frame[MONTH_COL]
    frame[SNAPSHOT_MONTH_COL] = pd.to_datetime(frame[SNAPSHOT_MONTH_COL], errors="coerce").fillna(frame[MONTH_COL])

    merged = frame.merge(users, on=[USER_ID_COL, MONTH_COL], how="left")
    merged = merged.merge(context["category_history"], on=CATEGORY_COL, how="left")
    merged = merged.merge(context["user_category_history"], on=[USER_ID_COL, CATEGORY_COL], how="left")
    merged = merged.merge(context["user_history"], on=USER_ID_COL, how="left")
    merged = merged.merge(
        context["segment_history"],
        on=[CATEGORY_COL, "user_soc_dem___gender_cd", "user_soc_dem___age_bucket"],
        how="left",
    )

    merged["days_since_first_trnx_prev_3m"] = (merged[MONTH_COL] - merged["date_first_trnx_prev_3m"]).dt.days.astype(float)
    merged["snapshot_recency_months"] = (_month_index(merged[MONTH_COL]) - _month_index(merged[SNAPSHOT_MONTH_COL])).astype(float)
    merged["has_recent_category_history"] = (
        merged["gmv_prev_3m"].fillna(0.0).gt(0.0) | merged["num_trnx_prev_3m"].fillna(0.0).gt(0.0)
    ).astype(float)
    merged["offer_avg_check_prev_3m"] = merged["gmv_prev_3m"].fillna(0.0) / (merged["num_trnx_prev_3m"].fillna(0.0) + 1.0)
    merged["offer_cashback_ratio_prev_3m"] = merged["hcash_cashback_prev_3m"].fillna(0.0) / (
        merged["gmv_with_cb_prev_3m"].fillna(0.0) + 1.0
    )
    merged["with_cb_share_prev_3m"] = merged["gmv_with_cb_prev_3m"].fillna(0.0) / (merged["gmv_prev_3m"].fillna(0.0) + 1.0)
    merged["user_gmv_share_prev_3m"] = merged["gmv_prev_3m"].fillna(0.0) / (merged["user_history_total_gmv_prev_3m"].fillna(0.0) + 1.0)
    merged["user_trnx_share_prev_3m"] = merged["num_trnx_prev_3m"].fillna(0.0) / (
        merged["user_history_total_num_trnx_prev_3m"].fillna(0.0) + 1.0
    )
    merged["offer_score_gap_to_category_mean"] = merged["offer_score"].fillna(0.0) - merged["history_category_mean_offer_score"].fillna(0.0)
    merged["offer_score_gap_to_user_mean"] = merged["offer_score"].fillna(0.0) - merged["user_history_mean_offer_score"].fillna(0.0)
    merged["user_history_known"] = (merged["user_category_history_count"].fillna(0.0) > 0.0).astype(float)
    merged["segment_history_known"] = (merged["segment_offer_count"].fillna(0.0) > 0.0).astype(float)
    merged["category_history_known"] = (merged["history_category_offer_count"].fillna(0.0) > 0.0).astype(float)
    merged["month_number"] = merged[MONTH_COL].dt.month.fillna(0).astype(int)
    merged["category_recency_months"] = (_month_index(merged[MONTH_COL]) - _month_index(merged["user_category_last_seen_month"])).astype(float)

    merged = _add_rank_features(merged)

    categorical_columns = [
        CATEGORY_COL,
        "user_soc_dem___gender_cd",
        "user_soc_dem___education_level_cd",
        "user_soc_dem___marital_status_cd",
        "user_soc_dem___foreign_flg",
        "user_soc_dem___age_bucket",
        "user_soc_dem___income_bucket",
    ]
    protected_columns = {
        USER_ID_COL,
        MONTH_COL,
        SNAPSHOT_MONTH_COL,
        "date_first_trnx_prev_3m",
        CLASSIFICATION_TARGET,
        INTERNAL_REGRESSION_TARGET,
        "gmv",
        "candidate_categories",
    }
    for column in categorical_columns:
        if column in merged.columns:
            merged[column] = merged[column].fillna("missing").astype(str)

    numeric_columns = [column for column in merged.columns if column not in categorical_columns and column not in protected_columns]
    for column in numeric_columns:
        merged[column] = pd.to_numeric(merged[column], errors="coerce")
        merged[column] = merged[column].replace([np.inf, -np.inf], np.nan)
    return merged


def _split_users_for_train_validation_test(
    frame: pd.DataFrame,
    random_state: int,
    validation_fraction: float = 0.2,
    test_fraction: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    unique_users = frame[USER_ID_COL].astype(str).drop_duplicates().to_numpy()
    if len(unique_users) < 3:
        raise ValueError("Need at least 3 unique users for train/validation/test split")

    rng = np.random.default_rng(random_state)
    rng.shuffle(unique_users)

    validation_user_count = max(1, int(round(len(unique_users) * validation_fraction)))
    test_user_count = max(1, int(round(len(unique_users) * test_fraction)))
    train_user_count = len(unique_users) - validation_user_count - test_user_count
    if train_user_count < 1:
        train_user_count = 1
        overflow = validation_user_count + test_user_count - (len(unique_users) - 1)
        if overflow > 0:
            if validation_user_count >= test_user_count:
                validation_user_count = max(1, validation_user_count - overflow)
            else:
                test_user_count = max(1, test_user_count - overflow)

    train_users = set(unique_users[:train_user_count])
    validation_users = set(unique_users[train_user_count : train_user_count + validation_user_count])
    test_users = set(unique_users[train_user_count + validation_user_count :])

    train_frame = frame.loc[frame[USER_ID_COL].isin(train_users)].copy()
    validation_frame = frame.loc[frame[USER_ID_COL].isin(validation_users)].copy()
    test_frame = frame.loc[frame[USER_ID_COL].isin(test_users)].copy()
    if train_frame.empty or validation_frame.empty or test_frame.empty:
        raise ValueError("Train/validation/test split produced an empty frame")
    return train_frame, validation_frame, test_frame


def _prepare_model_matrices(
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
) -> tuple[list[str], list[str], dict[str, float], pd.DataFrame, pd.DataFrame]:
    categorical_features = [
        CATEGORY_COL,
        "user_soc_dem___gender_cd",
        "user_soc_dem___education_level_cd",
        "user_soc_dem___marital_status_cd",
        "user_soc_dem___foreign_flg",
        "user_soc_dem___age_bucket",
        "user_soc_dem___income_bucket",
    ]
    excluded_columns = {
        USER_ID_COL,
        MONTH_COL,
        SNAPSHOT_MONTH_COL,
        "date_first_trnx_prev_3m",
        CLASSIFICATION_TARGET,
        INTERNAL_REGRESSION_TARGET,
        "gmv",
        "candidate_categories",
        "validate_target",
        EXTERNAL_GMV_TARGET,
    }
    feature_columns = [column for column in train_frame.columns if column not in excluded_columns]
    numeric_columns = [column for column in feature_columns if column not in categorical_features]
    numeric_fill_values = {
        column: float(pd.to_numeric(train_frame[column], errors="coerce").median())
        if pd.to_numeric(train_frame[column], errors="coerce").notna().any()
        else 0.0
        for column in numeric_columns
    }

    prepared_train = _apply_feature_schema(train_frame.copy(), categorical_features, numeric_columns, numeric_fill_values)
    prepared_validation = _apply_feature_schema(validation_frame.copy(), categorical_features, numeric_columns, numeric_fill_values)
    return feature_columns, categorical_features, numeric_fill_values, prepared_train, prepared_validation


def _apply_feature_schema(
    frame: pd.DataFrame,
    categorical_features: list[str],
    numeric_columns: list[str],
    numeric_fill_values: dict[str, float],
) -> pd.DataFrame:
    prepared = frame.copy()
    for column in categorical_features:
        if column in prepared.columns:
            prepared[column] = prepared[column].fillna("missing").astype(str)
    for column in numeric_columns:
        if column in prepared.columns:
            prepared[column] = (
                pd.to_numeric(prepared[column], errors="coerce")
                .replace([np.inf, -np.inf], np.nan)
                .fillna(numeric_fill_values[column])
            )
    return prepared


def _build_spend_regressor(
    *,
    iterations: int,
    depth: int = 6,
    learning_rate: float = 0.05,
    l2_leaf_reg: float = 8.0,
    random_strength: float = 1.0,
    subsample: float = 0.8,
    rsm: float = 0.8,
    random_state: int = 42,
) -> CatBoostRegressor:
    return CatBoostRegressor(
        iterations=iterations,
        depth=depth,
        learning_rate=learning_rate,
        loss_function="RMSE",
        eval_metric="RMSE",
        random_seed=random_state,
        l2_leaf_reg=l2_leaf_reg,
        random_strength=random_strength,
        bootstrap_type="Bernoulli",
        subsample=subsample,
        rsm=rsm,
        od_type="Iter",
        verbose=VERBOSE,
        allow_writing_files=False,
    )


def _build_category_embedding_training_frame(
    users: pd.DataFrame,
    all_categories: Sequence[str],
    validate_events: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    category_set = {_normalize_category(category) for category in all_categories}

    for category in sorted(category_set):
        if not category:
            continue
        rows.append({"text": category, "target_category": category, "source": "canonical"})
        rows.append({"text": f"кэшбэк {category}", "target_category": category, "source": "canonical"})
        rows.append({"text": f"{category} cashback", "target_category": category, "source": "canonical"})

    for raw_alias, mapped_category in CATEGORY_ALIAS_RULES.items():
        normalized_alias = _normalize_category(raw_alias)
        normalized_target = _normalize_category(mapped_category)
        if normalized_alias and normalized_target in category_set:
            rows.append({"text": normalized_alias, "target_category": normalized_target, "source": "alias"})

    for category, keywords in CAMPAIGN_KEYWORD_RULES.items():
        normalized_category = _normalize_category(category)
        if normalized_category not in category_set:
            continue
        for keyword in keywords:
            rows.append({"text": keyword, "target_category": normalized_category, "source": "keyword"})
            rows.append({"text": f"{keyword} cashback", "target_category": normalized_category, "source": "keyword"})
            rows.append({"text": f"{keyword} category", "target_category": normalized_category, "source": "keyword"})

    validate_categories = (
        validate_events[CATEGORY_COL].dropna().map(_normalize_category).value_counts().to_dict()
        if CATEGORY_COL in validate_events.columns
        else {}
    )
    for validate_category, count in validate_categories.items():
        if count < 10 or not validate_category:
            continue
        if validate_category in category_set:
            rows.append({"text": validate_category, "target_category": validate_category, "source": "validate_exact"})
            continue
        if validate_category in CATEGORY_ALIAS_RULES:
            mapped_category = _normalize_category(CATEGORY_ALIAS_RULES[validate_category])
            if mapped_category in category_set:
                rows.append({"text": validate_category, "target_category": mapped_category, "source": "validate_alias"})

    candidate_series = users.get("candidate_categories")
    if candidate_series is not None:
        label_counter: dict[tuple[str, str], int] = {}
        for labels in candidate_series:
            for label in labels if isinstance(labels, list) else []:
                normalized_label = _normalize_category(label)
                if normalized_label in category_set:
                    label_counter[(normalized_label, normalized_label)] = label_counter.get((normalized_label, normalized_label), 0) + 1
                    continue
                inferred_category, _, source, _, _ = _infer_requested_category_with_details(
                    normalized_label,
                    all_categories=sorted(category_set),
                    embedding_index=None,
                )
                if inferred_category and source in {"alias", "heuristic"}:
                    key = (normalized_label, inferred_category)
                    label_counter[key] = label_counter.get(key, 0) + 1

        for (text, target_category), count in label_counter.items():
            if count >= 3:
                rows.append({"text": text, "target_category": target_category, "source": "user_candidates"})

    return pd.DataFrame(rows).drop_duplicates().reset_index(drop=True)


def _build_category_embedding_index(
    users: pd.DataFrame,
    all_categories: Sequence[str],
    validate_events: pd.DataFrame,
) -> CategoryEmbeddingIndex | None:
    training_frame = _build_category_embedding_training_frame(users, all_categories, validate_events)
    if training_frame.empty:
        return None
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
    prototype_matrix = vectorizer.fit_transform(training_frame["text"])
    return CategoryEmbeddingIndex(
        vectorizer=vectorizer,
        prototype_matrix=prototype_matrix,
        prototype_categories=training_frame["target_category"].astype(str).tolist(),
        prototype_texts=training_frame["text"].astype(str).tolist(),
        prototype_sources=training_frame["source"].astype(str).tolist(),
    )


def _predict_category_from_embedding(
    embedding_index: CategoryEmbeddingIndex | None,
    label: str,
    all_categories: Sequence[str],
    similarity_threshold: float = EMBEDDING_MATCH_THRESHOLD,
) -> tuple[str | None, float, str]:
    if embedding_index is None:
        return None, 0.0, "fallback"
    normalized_label = _normalize_category(label)
    if not normalized_label:
        return None, 0.0, "fallback"
    query_vector = embedding_index.vectorizer.transform([normalized_label])
    similarities = (query_vector @ embedding_index.prototype_matrix.T).toarray()[0]
    if similarities.size == 0:
        return None, 0.0, "fallback"

    best_by_category: dict[str, float] = {}
    for index, score in enumerate(similarities):
        category = embedding_index.prototype_categories[index]
        if category not in all_categories:
            continue
        current_best = best_by_category.get(category, 0.0)
        if score > current_best:
            best_by_category[category] = float(score)

    if not best_by_category:
        return None, 0.0, "fallback"
    best_category, best_score = max(best_by_category.items(), key=lambda item: item[1])
    if best_score < similarity_threshold:
        return None, float(best_score), "fallback"
    return best_category, float(best_score), "embedding"


def _nearest_category_from_embedding(
    embedding_index: CategoryEmbeddingIndex | None,
    label: str,
    all_categories: Sequence[str],
) -> tuple[str | None, float]:
    if embedding_index is None:
        return None, 0.0
    normalized_label = _normalize_category(label)
    if not normalized_label:
        return None, 0.0
    query_vector = embedding_index.vectorizer.transform([normalized_label])
    similarities = (query_vector @ embedding_index.prototype_matrix.T).toarray()[0]
    if similarities.size == 0:
        return None, 0.0

    best_by_category: dict[str, float] = {}
    for index, score in enumerate(similarities):
        category = embedding_index.prototype_categories[index]
        if category not in all_categories:
            continue
        current_best = best_by_category.get(category, 0.0)
        if score > current_best:
            best_by_category[category] = float(score)

    if not best_by_category:
        return None, 0.0
    best_category, best_score = max(best_by_category.items(), key=lambda item: item[1])
    return best_category, float(best_score)


def llm_resolver_enabled() -> bool:
    return _is_truthy_env("CASHBACK_ENABLE_LLM_RESOLVER") and bool(LLM_MODEL)


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    text = str(raw_text or "").strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _llm_chat_completion(prompt: str) -> str:
    if not llm_resolver_enabled():
        raise RuntimeError("LLM resolver is disabled")

    headers = {"Content-Type": "application/json"}
    timeout = max(LLM_TIMEOUT_SEC, 1.0)
    provider = LLM_PROVIDER
    endpoint = LLM_ENDPOINT.rstrip("/")
    if provider == "openai":
        payload = {
            "model": LLM_MODEL,
            "messages": [
                {"role": "system", "content": "You are a strict category normalization engine."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.0,
        }
        request = urllib.request.Request(
            f"{endpoint}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
        choices = body.get("choices") or []
        if not choices:
            return ""
        message = choices[0].get("message") or {}
        return str(message.get("content", "")).strip()

    payload = {
        "model": LLM_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0},
    }
    request = urllib.request.Request(
        f"{endpoint}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.loads(response.read().decode("utf-8"))
    return str(body.get("response", "")).strip()


@lru_cache(maxsize=1)
def get_llm_resolver_status() -> dict[str, Any]:
    enabled = llm_resolver_enabled()
    status: dict[str, Any] = {
        "enabled": enabled,
        "provider": LLM_PROVIDER,
        "endpoint": LLM_ENDPOINT,
        "model": LLM_MODEL,
        "available": False,
        "error": None,
    }
    if not enabled:
        return status

    try:
        endpoint = LLM_ENDPOINT.rstrip("/")
        if LLM_PROVIDER == "openai":
            request = urllib.request.Request(f"{endpoint}/v1/models", method="GET")
            with urllib.request.urlopen(request, timeout=max(LLM_TIMEOUT_SEC, 1.0)) as response:
                body = json.loads(response.read().decode("utf-8"))
            models = [item.get("id") for item in body.get("data", []) if isinstance(item, dict)]
            status["available"] = LLM_MODEL in models if models else True
            if not status["available"]:
                status["error"] = f"Configured model '{LLM_MODEL}' is not exposed by the local OpenAI-compatible server"
        else:
            request = urllib.request.Request(f"{endpoint}/api/tags", method="GET")
            with urllib.request.urlopen(request, timeout=max(LLM_TIMEOUT_SEC, 1.0)) as response:
                body = json.loads(response.read().decode("utf-8"))
            models = [item.get("name") for item in body.get("models", []) if isinstance(item, dict)]
            status["available"] = LLM_MODEL in models if models else False
            if not status["available"]:
                status["error"] = f"Configured Ollama model '{LLM_MODEL}' is not available locally"
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        status["available"] = False
        status["error"] = str(exc)
    return status


def _resolve_category_with_llm(label: str, all_categories: Sequence[str]) -> tuple[str | None, float, str, str | None]:
    llm_status = get_llm_resolver_status()
    if not llm_status["enabled"] or not llm_status["available"]:
        return None, 0.0, "fallback", llm_status.get("error")

    categories = [str(category) for category in all_categories]
    prompt = (
        "Choose the single closest canonical cashback category for the user request.\n"
        "Return JSON only with keys: category, confidence, reason.\n"
        "If no category is good enough, return category=null.\n"
        f"Requested category: {label}\n"
        f"Allowed canonical categories: {json.dumps(categories, ensure_ascii=False)}"
    )
    try:
        raw_response = _llm_chat_completion(prompt)
    except Exception as exc:
        return None, 0.0, "fallback", str(exc)

    payload = _extract_json_object(raw_response)
    if not payload:
        return None, 0.0, "fallback", "LLM returned non-JSON answer"

    category = payload.get("category")
    confidence = float(payload.get("confidence", 0.0) or 0.0)
    reason = str(payload.get("reason", "")).strip() or None
    if not category or category not in categories or confidence < LLM_CONFIDENCE_THRESHOLD:
        return None, confidence, "fallback", reason
    return str(category), confidence, "llm", reason


def _infer_requested_category_with_details(
    label: str,
    all_categories: Sequence[str],
    *,
    embedding_index: CategoryEmbeddingIndex | None = None,
) -> tuple[str | None, float, str, str | None, float]:
    normalized_label = _normalize_category(label)
    if not normalized_label:
        return None, 0.0, "fallback", None, 0.0
    if normalized_label in all_categories:
        return normalized_label, 1.0, "supported", normalized_label, 1.0
    if normalized_label in CATEGORY_ALIAS_RULES:
        mapped_category = CATEGORY_ALIAS_RULES[normalized_label]
        if mapped_category in all_categories:
            return mapped_category, 1.0, "alias", mapped_category, 1.0

    llm_category, llm_confidence, llm_source, _ = _resolve_category_with_llm(normalized_label, all_categories)
    if llm_category:
        return llm_category, llm_confidence, llm_source, llm_category, llm_confidence

    predicted_category, confidence, mapping_source = _predict_category_from_embedding(
        embedding_index,
        normalized_label,
        all_categories,
    )
    nearest_category, nearest_similarity = _nearest_category_from_embedding(
        embedding_index,
        normalized_label,
        all_categories,
    )
    if predicted_category:
        return predicted_category, confidence, mapping_source, nearest_category, nearest_similarity

    lowered = normalized_label.lower()
    for category, keywords in CAMPAIGN_KEYWORD_RULES.items():
        if category not in all_categories:
            continue
        if any(keyword in lowered for keyword in keywords):
            return category, 0.2, "heuristic", category, 0.2
    return None, 0.0, "fallback", nearest_category, nearest_similarity


def _infer_category(
    label: str,
    all_categories: Sequence[str],
    *,
    embedding_index: CategoryEmbeddingIndex | None = None,
) -> str | None:
    category, _, _, _, _ = _infer_requested_category_with_details(
        label,
        all_categories=all_categories,
        embedding_index=embedding_index,
    )
    return category


def _build_category_registry(
    validate_events: pd.DataFrame,
    all_categories: Sequence[str],
    embedding_index: CategoryEmbeddingIndex | None,
) -> pd.DataFrame:
    validate_summary = validate_events.groupby(CATEGORY_COL, as_index=False).agg(
        validate_event_count=(OFFLINE_CLASSIFICATION_TARGET, "sum"),
        mean_validate_gmv=(EXTERNAL_GMV_TARGET, "mean"),
    )
    validate_summary[CATEGORY_COL] = validate_summary[CATEGORY_COL].map(_normalize_category)
    summary_by_category = validate_summary.set_index(CATEGORY_COL)
    registry_rows: list[dict[str, Any]] = []
    registry_categories = sorted(set(all_categories) | set(validate_summary[CATEGORY_COL].tolist()))
    max_event_count = float(validate_summary["validate_event_count"].max()) if not validate_summary.empty else 0.0

    for category in registry_categories:
        mapped_category, mapping_confidence, mapping_source, nearest_category, nearest_similarity = _infer_requested_category_with_details(
            category,
            all_categories=all_categories,
            embedding_index=embedding_index,
        )
        if category in all_categories:
            category_status = "supported"
        elif mapped_category:
            category_status = "mapped"
        elif validate_summary.loc[validate_summary[CATEGORY_COL] == category, "validate_event_count"].sum() >= NOVEL_CATEGORY_MIN_VALIDATE_EVENTS:
            category_status = "novel"
        else:
            category_status = "fallback"

        if category in summary_by_category.index:
            summary_row = summary_by_category.loc[category]
            validate_event_count = float(summary_row["validate_event_count"])
            mean_validate_gmv = float(summary_row["mean_validate_gmv"])
        else:
            validate_event_count = 0.0
            mean_validate_gmv = 0.0
        validate_popularity = validate_event_count / max(max_event_count, 1.0)

        registry_rows.append(
            {
                CATEGORY_COL: category,
                "canonical_category": mapped_category,
                "category_status": category_status,
                "mapping_source": mapping_source,
                "mapping_confidence": float(mapping_confidence),
                "nearest_model_category": nearest_category,
                "nearest_model_similarity": float(nearest_similarity),
                "validate_event_count": validate_event_count,
                "mean_validate_gmv": mean_validate_gmv,
                "validate_popularity": validate_popularity,
            }
        )

    return pd.DataFrame(registry_rows).sort_values([CATEGORY_COL]).reset_index(drop=True)

def _build_internal_training_frame(
    offers: pd.DataFrame,
    users: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Timestamp]:
    if offers.empty:
        raise ValueError("Offers dataset is empty")

    offers = offers.sort_values([MONTH_COL, USER_ID_COL, CATEGORY_COL]).reset_index(drop=True)
    monthly_frames: list[pd.DataFrame] = []
    unique_months = sorted(pd.Series(offers[MONTH_COL].dropna().unique()).tolist())

    for month in unique_months:
        history_offers = offers.loc[offers[MONTH_COL] < month].copy()
        current_month_offers = offers.loc[offers[MONTH_COL] == month].copy()
        if history_offers.empty or current_month_offers.empty:
            continue
        context = build_history_context(history_offers, users)
        month_frame = build_feature_frame(current_month_offers, users, context)
        month_frame[OFFLINE_CLASSIFICATION_TARGET] = (
            pd.to_numeric(month_frame[CLASSIFICATION_TARGET], errors="coerce").fillna(0.0).astype(int)
        )
        month_frame[OFFLINE_REGRESSION_TARGET] = _clip_non_negative(
            pd.to_numeric(month_frame["gmv"], errors="coerce").fillna(0.0)
        )
        monthly_frames.append(month_frame)

    if not monthly_frames:
        raise ValueError("Need at least two months of cb.csv data to build history-only offline training frame")

    training_frame = pd.concat(monthly_frames, ignore_index=True)
    latest_month = pd.Timestamp(training_frame[MONTH_COL].max())
    return training_frame, latest_month


def _build_external_validation_frame(
    offers: pd.DataFrame,
    users: pd.DataFrame,
    validate_events: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Timestamp]:
    if validate_events.empty:
        raise ValueError("validate.csv is required for external holdout validation frame")

    holdout_month = pd.Timestamp(validate_events[MONTH_COL].max())
    history_offers = offers.loc[offers[MONTH_COL] < holdout_month].copy()
    holdout_offers = offers.loc[offers[MONTH_COL] == holdout_month].copy()
    if history_offers.empty or holdout_offers.empty:
        raise ValueError("External validation setup failed: empty history or holdout offers")

    context = build_history_context(history_offers, users)
    external_frame = build_feature_frame(holdout_offers, users, context)
    external_frame = external_frame.merge(
        validate_events[[USER_ID_COL, MONTH_COL, CATEGORY_COL, OFFLINE_CLASSIFICATION_TARGET, EXTERNAL_GMV_TARGET]],
        on=[USER_ID_COL, MONTH_COL, CATEGORY_COL],
        how="left",
    )
    external_frame[OFFLINE_CLASSIFICATION_TARGET] = external_frame[OFFLINE_CLASSIFICATION_TARGET].fillna(0).astype(int)
    external_frame[EXTERNAL_GMV_TARGET] = _clip_non_negative(
        pd.to_numeric(external_frame[EXTERNAL_GMV_TARGET], errors="coerce").fillna(0.0)
    )
    return external_frame, holdout_month


def _inverse_log_predictions(predictions: np.ndarray) -> np.ndarray:
    return _clip_non_negative(np.expm1(predictions))


def _monthlyize_prev_3m(values: pd.Series) -> np.ndarray:
    numeric_values = pd.to_numeric(values, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    return _clip_non_negative(numeric_values / 3.0)


def _blend_spend_estimate(feature_frame: pd.DataFrame, raw_predictions: np.ndarray, spend_cap: float | None = None) -> np.ndarray:
    capped_raw = _clip_non_negative(raw_predictions)
    if spend_cap is not None and spend_cap > 0:
        capped_raw = np.clip(capped_raw, a_min=0.0, a_max=spend_cap)
    recent_category_spend_series = pd.to_numeric(feature_frame["gmv_prev_3m"], errors="coerce")
    user_category_spend_series = pd.to_numeric(feature_frame["user_category_mean_gmv_prev_3m"], errors="coerce")
    category_spend_series = pd.to_numeric(feature_frame["history_category_mean_gmv_prev_3m"], errors="coerce")
    user_history_total_spend_series = pd.to_numeric(feature_frame["user_history_total_gmv_prev_3m"], errors="coerce")
    user_history_offer_count_series = pd.to_numeric(feature_frame["user_history_offer_count"], errors="coerce")
    recent_category_history_flags = feature_frame["has_recent_category_history"].fillna(0.0).to_numpy(dtype=float)
    category_history_flags = np.where(
        recent_category_history_flags > 0,
        1.0,
        np.where(user_category_spend_series.notna().to_numpy(), 1.0, 0.0),
    )
    # `*_prev_3m` features are three-month totals, while the offline regression target is a one-month amount.
    # Convert historical amounts to a monthly proxy before blending them with the model output.
    recent_category_spend = _monthlyize_prev_3m(recent_category_spend_series.fillna(0.0))
    user_category_spend = np.where(
        user_category_spend_series.notna().to_numpy(),
        _monthlyize_prev_3m(user_category_spend_series),
        recent_category_spend,
    )
    category_spend = np.where(
        category_spend_series.notna().to_numpy(),
        _monthlyize_prev_3m(category_spend_series),
        np.full(len(feature_frame), float(np.nanmedian(capped_raw)), dtype=float),
    )
    user_history_monthly_spend = np.where(
        user_history_offer_count_series.fillna(0.0).to_numpy(dtype=float) > 0.0,
        _clip_non_negative(
            user_history_total_spend_series.fillna(0.0).to_numpy(dtype=float)
            / user_history_offer_count_series.replace(0.0, np.nan).fillna(1.0).to_numpy(dtype=float)
            / 3.0
        ),
        category_spend,
    )
    # Keep the learned regressor as the main source of spend signal.
    # Historical spend is used only as a light stabilizer, otherwise it dominates
    # the model output and noticeably degrades offline regression quality.
    estimated_spend = np.where(
        category_history_flags > 0,
        0.90 * capped_raw + 0.07 * recent_category_spend + 0.03 * user_category_spend,
        0.55 * capped_raw + 0.20 * category_spend + 0.25 * user_history_monthly_spend,
    )
    return _clip_non_negative(estimated_spend)


def _evaluate_classification_outputs(
    frame: pd.DataFrame,
    scores: np.ndarray,
    spend_predictions: np.ndarray,
    *,
    dummy_constant_score: float,
    dummy_regression_value: float,
) -> tuple[ClassificationMetrics, ClassificationMetrics]:
    del spend_predictions, dummy_regression_value
    dummy_scores = _dummy_ranking_scores(frame)
    classification_metrics = ClassificationMetrics(
        roc_auc=_safe_roc_auc(frame[OFFLINE_CLASSIFICATION_TARGET], scores),
        precision_at_3=_precision_at_k(
            frame.assign(model_score=scores),
            score_column="model_score",
            target_column=OFFLINE_CLASSIFICATION_TARGET,
            k=3,
        ),
        recall_at_3=_recall_at_k(
            frame.assign(model_score=scores),
            score_column="model_score",
            target_column=OFFLINE_CLASSIFICATION_TARGET,
            k=3,
        ),
        precision_at_5=_precision_at_k(
            frame.assign(model_score=scores),
            score_column="model_score",
            target_column=OFFLINE_CLASSIFICATION_TARGET,
            k=5,
        ),
        recall_at_5=_recall_at_k(
            frame.assign(model_score=scores),
            score_column="model_score",
            target_column=OFFLINE_CLASSIFICATION_TARGET,
            k=5,
        ),
        ndcg_at_5=_ndcg_at_k(
            frame.assign(model_score=scores),
            score_column="model_score",
            target_column=OFFLINE_CLASSIFICATION_TARGET,
            k=5,
        ),
    )
    dummy_classification_metrics = ClassificationMetrics(
        roc_auc=_safe_roc_auc(frame[OFFLINE_CLASSIFICATION_TARGET], dummy_scores),
        precision_at_3=_precision_at_k(
            frame.assign(dummy_score=dummy_scores),
            score_column="dummy_score",
            target_column=OFFLINE_CLASSIFICATION_TARGET,
            k=3,
        ),
        recall_at_3=_recall_at_k(
            frame.assign(dummy_score=dummy_scores),
            score_column="dummy_score",
            target_column=OFFLINE_CLASSIFICATION_TARGET,
            k=3,
        ),
        precision_at_5=_precision_at_k(
            frame.assign(dummy_score=dummy_scores),
            score_column="dummy_score",
            target_column=OFFLINE_CLASSIFICATION_TARGET,
            k=5,
        ),
        recall_at_5=_recall_at_k(
            frame.assign(dummy_score=dummy_scores),
            score_column="dummy_score",
            target_column=OFFLINE_CLASSIFICATION_TARGET,
            k=5,
        ),
        ndcg_at_5=_ndcg_at_k(
            frame.assign(dummy_score=dummy_scores),
            score_column="dummy_score",
            target_column=OFFLINE_CLASSIFICATION_TARGET,
            k=5,
        ),
    )
    return classification_metrics, dummy_classification_metrics


def _evaluate_regression_outputs(
    frame: pd.DataFrame,
    spend_predictions: np.ndarray,
    *,
    dummy_regression_value: float,
) -> tuple[RegressionMetrics, RegressionMetrics]:
    target = pd.to_numeric(frame[OFFLINE_REGRESSION_TARGET], errors="coerce").fillna(0.0).astype(float)
    regression_metrics = RegressionMetrics(
        rmse=float(math.sqrt(mean_squared_error(target, spend_predictions))),
        mae=float(mean_absolute_error(target, spend_predictions)),
        r2=float(r2_score(target, spend_predictions)),
    )
    dummy_regression_predictions = np.full(len(frame), dummy_regression_value, dtype=float)
    dummy_regression_metrics = RegressionMetrics(
        rmse=float(math.sqrt(mean_squared_error(target, dummy_regression_predictions))),
        mae=float(mean_absolute_error(target, dummy_regression_predictions)),
        r2=float(r2_score(target, dummy_regression_predictions)),
    )
    return regression_metrics, dummy_regression_metrics


def _evaluate_model_outputs(
    frame: pd.DataFrame,
    scores: np.ndarray,
    spend_predictions: np.ndarray,
    *,
    dummy_constant_score: float,
    dummy_regression_value: float,
) -> tuple[ClassificationMetrics, RegressionMetrics, ClassificationMetrics, RegressionMetrics]:
    classification_metrics, dummy_classification_metrics = _evaluate_classification_outputs(
        frame,
        scores,
        spend_predictions,
        dummy_constant_score=dummy_constant_score,
        dummy_regression_value=dummy_regression_value,
    )
    regression_metrics, dummy_regression_metrics = _evaluate_regression_outputs(
        frame,
        spend_predictions,
        dummy_regression_value=dummy_regression_value,
    )
    return classification_metrics, regression_metrics, dummy_classification_metrics, dummy_regression_metrics


def train_and_save_models(
    offers_path: Path | None = None,
    users_path: Path | None = None,
    *,
    top_n: int = DEFAULT_TOP_N,
    random_state: int = 42,
    classifier_iterations: int | None = None,
    classifier_depth: int = 7,
    classifier_learning_rate: float = 0.03,
    classifier_l2_leaf_reg: float = 12.0,
    classifier_random_strength: float = 1.5,
    classifier_subsample: float = 0.8,
    classifier_rsm: float = 0.8,
    regressor_iterations: int | None = None,
    regressor_depth: int = 6,
    regressor_learning_rate: float = 0.05,
    regressor_l2_leaf_reg: float = 8.0,
    regressor_random_strength: float = 1.0,
    regressor_subsample: float = 0.8,
    regressor_rsm: float = 0.8,
    early_stopping_rounds: int = 100,
    max_train_rows: int | None = None,
    max_validation_rows: int | None = None,
    save_artifacts: bool = True,
) -> ModelBundle:
    classifier_iterations = classifier_iterations or DEFAULT_CLASSIFIER_ITERATIONS
    regressor_iterations = regressor_iterations or DEFAULT_REGRESSOR_ITERATIONS
    top_n = top_n or DEFAULT_TOP_N
    offers_source_path = offers_path or DATA_DIR / "cb.csv"
    users_source_path = users_path or DATA_DIR / "dano.tsv"
    validate_source_path = DATA_DIR / "validate.csv"
    print("Training primary category recommendation bundle...")

    print("Loading offers data...")
    offers = load_offers(offers_source_path)
    print(f"Offers loaded: {len(offers)} rows")

    print("Loading user profiles...")
    users = load_users(users_source_path)
    print(f"User snapshots loaded: {len(users)} rows")

    validate_events = load_validate_events(validate_source_path)
    if validate_events.empty:
        print("Demo validation dataset is not available. Training will continue with cb.csv only.")
    else:
        print(f"Demo validation events loaded: {len(validate_events)} rows")

    if not validate_events.empty:
        print("Building external validation frame from holdout candidates and historical features...")
        candidate_frame, demo_month = _build_external_validation_frame(offers, users, validate_events)
        metric_source = "validate.csv_holdout_month"
        offline_split_strategy = "holdout_month_user_split_with_historical_features"
        print(f"Holdout month: {demo_month.date()}")
        print(f"Candidate rows for holdout month: {len(candidate_frame)}")
    else:
        print("validate.csv is not available, fallback to cb.csv-only offline frame...")
        candidate_frame, demo_month = _build_internal_training_frame(offers, users)
        metric_source = "cb.csv_offline_split"
        offline_split_strategy = "history_only_by_month_then_user_split"
        print(f"Offline dataset latest month: {demo_month.date()}")
        print(f"Candidate rows for offline training: {len(candidate_frame)}")
    print(f"Positive rate on offline frame: {candidate_frame[OFFLINE_CLASSIFICATION_TARGET].mean():.6f}")

    train_frame, validation_frame, test_frame = _split_users_for_train_validation_test(candidate_frame, random_state=random_state)
    if max_train_rows is not None and len(train_frame) > max_train_rows:
        train_frame = train_frame.sample(max_train_rows, random_state=random_state)
    if max_validation_rows is not None and len(validation_frame) > max_validation_rows:
        validation_frame = validation_frame.sample(max_validation_rows, random_state=random_state)

    print("Preparing model matrices...")
    feature_columns, categorical_features, numeric_fill_values, train_frame, validation_frame = _prepare_model_matrices(
        train_frame,
        validation_frame,
    )
    numeric_columns = [column for column in feature_columns if column not in categorical_features]
    test_frame = _apply_feature_schema(test_frame.copy(), categorical_features, numeric_columns, numeric_fill_values)
    print(f"Train rows: {len(train_frame)}")
    print(f"Validation rows: {len(validation_frame)}")
    print(f"Test rows: {len(test_frame)}")
    print(f"Feature columns: {len(feature_columns)}")
    print(f"Train positive rate: {train_frame[OFFLINE_CLASSIFICATION_TARGET].mean():.6f}")
    print(f"Validation positive rate: {validation_frame[OFFLINE_CLASSIFICATION_TARGET].mean():.6f}")
    print(f"Test positive rate: {test_frame[OFFLINE_CLASSIFICATION_TARGET].mean():.6f}")

    print("Training classifier on external category-hit target..." if metric_source == "validate.csv_holdout_month" else "Training classifier on internal activation target...")
    classifier = CatBoostClassifier(
        iterations=classifier_iterations,
        depth=classifier_depth,
        learning_rate=classifier_learning_rate,
        loss_function="Logloss",
        eval_metric="AUC",
        auto_class_weights="Balanced",
        random_seed=random_state,
        l2_leaf_reg=classifier_l2_leaf_reg,
        random_strength=classifier_random_strength,
        bootstrap_type="Bernoulli",
        subsample=classifier_subsample,
        rsm=classifier_rsm,
        od_type="Iter",
        verbose=VERBOSE,
        allow_writing_files=False,
    )
    classifier.fit(
        train_frame[feature_columns],
        train_frame[OFFLINE_CLASSIFICATION_TARGET].astype(int),
        cat_features=categorical_features,
        eval_set=(validation_frame[feature_columns], validation_frame[OFFLINE_CLASSIFICATION_TARGET].astype(int)),
        use_best_model=True,
        early_stopping_rounds=early_stopping_rounds,
    )

    regression_train = train_frame.loc[train_frame[OFFLINE_CLASSIFICATION_TARGET] == 1].copy()
    regression_validation = validation_frame.loc[validation_frame[OFFLINE_CLASSIFICATION_TARGET] == 1].copy()
    regression_test = test_frame.loc[test_frame[OFFLINE_CLASSIFICATION_TARGET] == 1].copy()
    if regression_train.empty or regression_validation.empty or regression_test.empty:
        raise ValueError("Regression training requires positive rows in train, validation and test splits")

    print("Training CatBoost spend model on positive campaign hits..." if metric_source == "validate.csv_holdout_month" else "Training CatBoost spend model on positive internal activations...")
    print(f"Regression train rows: {len(regression_train)}")
    print(f"Regression validation rows: {len(regression_validation)}")
    print(f"Regression test rows: {len(regression_test)}")
    spend_cap = float(regression_train[OFFLINE_REGRESSION_TARGET].quantile(0.99))
    regressor = _build_spend_regressor(
        iterations=regressor_iterations,
        depth=regressor_depth,
        learning_rate=regressor_learning_rate,
        l2_leaf_reg=regressor_l2_leaf_reg,
        random_strength=regressor_random_strength,
        subsample=regressor_subsample,
        rsm=regressor_rsm,
        random_state=random_state,
    )
    regressor.fit(
        regression_train[feature_columns],
        np.log1p(regression_train[OFFLINE_REGRESSION_TARGET].astype(float)),
        cat_features=categorical_features,
        eval_set=(
            regression_validation[feature_columns],
            np.log1p(regression_validation[OFFLINE_REGRESSION_TARGET].astype(float)),
        ),
        use_best_model=True,
        early_stopping_rounds=early_stopping_rounds,
    )

    print("Evaluating models on validation and test splits...")
    validation_scores = classifier.predict_proba(validation_frame[feature_columns])[:, 1]
    raw_validation_spend = _inverse_log_predictions(regressor.predict(validation_frame[feature_columns]))
    conditional_validation_spend = _blend_spend_estimate(validation_frame, raw_validation_spend, spend_cap=spend_cap)
    validation_spend = validation_scores * conditional_validation_spend
    dummy_constant_score = float(train_frame[OFFLINE_CLASSIFICATION_TARGET].mean())
    dummy_regression_value = float(regression_train[OFFLINE_REGRESSION_TARGET].mean())
    validation_classification_metrics, dummy_validation_classification_metrics = _evaluate_classification_outputs(
        validation_frame,
        validation_scores,
        validation_spend,
        dummy_constant_score=dummy_constant_score,
        dummy_regression_value=dummy_regression_value,
    )
    validation_positive_mask = validation_frame[OFFLINE_CLASSIFICATION_TARGET] == 1
    validation_regression_metrics, dummy_validation_regression_metrics = _evaluate_regression_outputs(
        regression_validation,
        conditional_validation_spend[validation_positive_mask.to_numpy()],
        dummy_regression_value=dummy_regression_value,
    )

    test_scores = classifier.predict_proba(test_frame[feature_columns])[:, 1]
    raw_test_spend = _inverse_log_predictions(regressor.predict(test_frame[feature_columns]))
    conditional_test_spend = _blend_spend_estimate(test_frame, raw_test_spend, spend_cap=spend_cap)
    test_spend = test_scores * conditional_test_spend
    classification_metrics, dummy_classification_metrics = _evaluate_classification_outputs(
        test_frame,
        test_scores,
        test_spend,
        dummy_constant_score=dummy_constant_score,
        dummy_regression_value=dummy_regression_value,
    )
    test_positive_mask = test_frame[OFFLINE_CLASSIFICATION_TARGET] == 1
    regression_metrics, dummy_regression_metrics = _evaluate_regression_outputs(
        regression_test,
        conditional_test_spend[test_positive_mask.to_numpy()],
        dummy_regression_value=dummy_regression_value,
    )

    def _format_metrics(label: str, cls_metrics: ClassificationMetrics, reg_metrics: RegressionMetrics) -> str:
        return (
            f"{label:<17}"
            f"ROC-AUC={cls_metrics.roc_auc:.6f} | "
            f"Precision@3={cls_metrics.precision_at_3:.6f} | "
            f"Recall@3={cls_metrics.recall_at_3:.6f} | "
            f"Precision@5={cls_metrics.precision_at_5:.6f} | "
            f"Recall@5={cls_metrics.recall_at_5:.6f} | "
            f"NDCG@5={cls_metrics.ndcg_at_5:.6f} | "
            f"RMSE={reg_metrics.rmse:.6f} | "
            f"MAE={reg_metrics.mae:.6f} | "
            f"R2={reg_metrics.r2:.6f}"
        )

    print("Primary metrics")
    print(_format_metrics("Validation", validation_classification_metrics, validation_regression_metrics))
    print(_format_metrics("Test", classification_metrics, regression_metrics))
    print("Dummy baseline")
    print(_format_metrics("Validation dummy", dummy_validation_classification_metrics, dummy_validation_regression_metrics))
    print(_format_metrics("Test dummy", dummy_classification_metrics, dummy_regression_metrics))

    print("Preparing inference artifacts from the latest internal snapshots...")
    inference_context = build_history_context(offers, users)
    inference_users = users.sort_values([USER_ID_COL, MONTH_COL]).drop_duplicates(USER_ID_COL, keep="last")
    inference_users = inference_users.set_index(USER_ID_COL, drop=False)
    latest_offer_rows = offers.sort_values([USER_ID_COL, CATEGORY_COL, MONTH_COL]).drop_duplicates(
        [USER_ID_COL, CATEGORY_COL],
        keep="last",
    )
    latest_offer_rows[SNAPSHOT_MONTH_COL] = latest_offer_rows[MONTH_COL]
    latest_offer_rows = latest_offer_rows.set_index([USER_ID_COL, CATEGORY_COL], drop=False)
    all_categories = (
        inference_context["category_history"]
        .sort_values(["history_category_activation_rate", "history_category_offer_count"], ascending=[False, False])[CATEGORY_COL]
        .astype(str)
        .tolist()
    )
    category_embedding_index = _build_category_embedding_index(users, all_categories, validate_events)
    category_registry = _build_category_registry(validate_events, all_categories, category_embedding_index)

    metadata = TrainingMetadata(
        version=MODEL_VERSION,
        trained_at_utc=datetime.now(UTC).isoformat(),
        holdout_month=str(pd.Timestamp(demo_month).date()),
        train_rows=len(train_frame),
        validation_rows=len(validation_frame),
        test_rows=len(test_frame),
        validation_classification=validation_classification_metrics,
        validation_regression=validation_regression_metrics,
        dummy_validation_classification=dummy_validation_classification_metrics,
        dummy_validation_regression=dummy_validation_regression_metrics,
        classification=classification_metrics,
        regression=regression_metrics,
        dummy_classification=dummy_classification_metrics,
        dummy_regression=dummy_regression_metrics,
    )
    training_config = {
        "top_n": int(top_n),
        "random_state": int(random_state),
        "classifier_iterations": int(classifier_iterations),
        "classifier_depth": int(classifier_depth),
        "classifier_learning_rate": float(classifier_learning_rate),
        "classifier_l2_leaf_reg": float(classifier_l2_leaf_reg),
        "classifier_random_strength": float(classifier_random_strength),
        "classifier_subsample": float(classifier_subsample),
        "classifier_rsm": float(classifier_rsm),
        "regressor_iterations": int(regressor_iterations),
        "regressor_depth": int(regressor_depth),
        "regressor_learning_rate": float(regressor_learning_rate),
        "regressor_l2_leaf_reg": float(regressor_l2_leaf_reg),
        "regressor_random_strength": float(regressor_random_strength),
        "regressor_subsample": float(regressor_subsample),
        "regressor_rsm": float(regressor_rsm),
        "early_stopping_rounds": int(early_stopping_rounds),
        "max_train_rows": int(max_train_rows) if max_train_rows is not None else None,
        "max_validation_rows": int(max_validation_rows) if max_validation_rows is not None else None,
        "offline_split_strategy": offline_split_strategy,
        "metric_source": metric_source,
    }
    data_sources = {
        "offers": _describe_data_source(offers_source_path),
        "users": _describe_data_source(users_source_path),
        "demo_validate": _describe_data_source(validate_source_path),
    }
    bundle = ModelBundle(
        classifier=classifier,
        regressor=regressor,
        category_embedding_index=category_embedding_index,
        feature_columns=feature_columns,
        categorical_features=categorical_features,
        numeric_fill_values=numeric_fill_values,
        inference_users=inference_users,
        inference_context=inference_context,
        latest_offer_rows=latest_offer_rows,
        category_registry=category_registry,
        spend_cap=spend_cap,
        metadata=metadata,
        all_categories=all_categories,
        default_top_n=top_n,
        training_config=training_config,
        data_sources=data_sources,
    )
    if save_artifacts:
        print("Saving model bundle...")
        save_bundle(bundle)
        print(f"Model bundle saved to: {MODEL_BUNDLE_PATH}")
    return bundle


def save_bundle(bundle: ModelBundle) -> None:
    ensure_models_dir()
    validate_only_count = int(
        bundle.category_registry.loc[
            (~bundle.category_registry[CATEGORY_COL].isin(bundle.all_categories))
            & (bundle.category_registry["category_status"] != "supported")
        ].shape[0]
    ) if not bundle.category_registry.empty else 0
    category_registry_metrics = {
        "supported_count": int((bundle.category_registry["category_status"] == "supported").sum()),
        "mapped_count": int((bundle.category_registry["category_status"] == "mapped").sum()),
        "novel_count": int((bundle.category_registry["category_status"] == "novel").sum()),
        "fallback_count": int((bundle.category_registry["category_status"] == "fallback").sum()),
    } if not bundle.category_registry.empty else None
    validate_taxonomy_metrics = None
    if not bundle.category_registry.empty:
        validate_registry = bundle.category_registry.loc[bundle.category_registry["validate_event_count"] > 0].copy()
        if not validate_registry.empty:
            validate_taxonomy_metrics = {
                "validate_category_count": int(len(validate_registry)),
                "supported_count": int((validate_registry["category_status"] == "supported").sum()),
                "mapped_count": int((validate_registry["category_status"] == "mapped").sum()),
                "novel_count": int((validate_registry["category_status"] == "novel").sum()),
                "fallback_count": int((validate_registry["category_status"] == "fallback").sum()),
                "average_embedding_similarity": round(
                    float(pd.to_numeric(validate_registry["nearest_model_similarity"], errors="coerce").fillna(0.0).mean()),
                    6,
                ),
            }
    similarity_metrics = _build_similarity_metrics(bundle)
    drift_metrics = _build_drift_metrics(bundle)
    popular_fallback = _build_popular_fallback_catalog(bundle)

    with MODEL_BUNDLE_PATH.open("wb") as file_obj:
        pickle.dump(bundle, file_obj)
    with MODEL_METADATA_PATH.open("w", encoding="utf-8") as file_obj:
        metric_source = (
            bundle.training_config.get("metric_source")
            if isinstance(bundle.training_config, dict) and bundle.training_config.get("metric_source")
            else "cb.csv_offline_split"
        )
        json.dump(
            {
                "version": bundle.metadata.version,
                "spend_model_type": type(bundle.regressor).__name__,
                "metric_source": metric_source,
                "demo_data_source": "validate.csv",
                "training_config": bundle.training_config,
                "data_sources": bundle.data_sources,
                "trained_at_utc": bundle.metadata.trained_at_utc,
                "holdout_month": bundle.metadata.holdout_month,
                "supported_category_count": len(bundle.all_categories),
                "registry_category_count": int(len(bundle.category_registry)),
                "validate_only_category_count": validate_only_count,
                "category_registry_metrics": category_registry_metrics,
                "validate_taxonomy_metrics": validate_taxonomy_metrics,
                "similarity_metrics": similarity_metrics,
                "drift_metrics": drift_metrics,
                "popular_fallback": popular_fallback,
                "train_rows": bundle.metadata.train_rows,
                "validation_rows": bundle.metadata.validation_rows,
                "test_rows": bundle.metadata.test_rows,
                "validation_classification": {
                    "roc_auc": bundle.metadata.validation_classification.roc_auc,
                    "precision_at_3": bundle.metadata.validation_classification.precision_at_3,
                    "recall_at_3": bundle.metadata.validation_classification.recall_at_3,
                    "precision_at_5": bundle.metadata.validation_classification.precision_at_5,
                    "recall_at_5": bundle.metadata.validation_classification.recall_at_5,
                    "ndcg_at_5": bundle.metadata.validation_classification.ndcg_at_5,
                },
                "dummy_validation_classification": {
                    "roc_auc": bundle.metadata.dummy_validation_classification.roc_auc,
                    "precision_at_3": bundle.metadata.dummy_validation_classification.precision_at_3,
                    "recall_at_3": bundle.metadata.dummy_validation_classification.recall_at_3,
                    "precision_at_5": bundle.metadata.dummy_validation_classification.precision_at_5,
                    "recall_at_5": bundle.metadata.dummy_validation_classification.recall_at_5,
                    "ndcg_at_5": bundle.metadata.dummy_validation_classification.ndcg_at_5,
                },
                "validation_regression": {
                    "rmse": bundle.metadata.validation_regression.rmse,
                    "mae": bundle.metadata.validation_regression.mae,
                    "r2": bundle.metadata.validation_regression.r2,
                },
                "dummy_validation_regression": {
                    "rmse": bundle.metadata.dummy_validation_regression.rmse,
                    "mae": bundle.metadata.dummy_validation_regression.mae,
                    "r2": bundle.metadata.dummy_validation_regression.r2,
                },
                "classification": {
                    "roc_auc": bundle.metadata.classification.roc_auc,
                    "precision_at_3": bundle.metadata.classification.precision_at_3,
                    "recall_at_3": bundle.metadata.classification.recall_at_3,
                    "precision_at_5": bundle.metadata.classification.precision_at_5,
                    "recall_at_5": bundle.metadata.classification.recall_at_5,
                    "ndcg_at_5": bundle.metadata.classification.ndcg_at_5,
                },
                "dummy_classification": {
                    "roc_auc": bundle.metadata.dummy_classification.roc_auc,
                    "precision_at_3": bundle.metadata.dummy_classification.precision_at_3,
                    "recall_at_3": bundle.metadata.dummy_classification.recall_at_3,
                    "precision_at_5": bundle.metadata.dummy_classification.precision_at_5,
                    "recall_at_5": bundle.metadata.dummy_classification.recall_at_5,
                    "ndcg_at_5": bundle.metadata.dummy_classification.ndcg_at_5,
                },
                "regression": {
                    "rmse": bundle.metadata.regression.rmse,
                    "mae": bundle.metadata.regression.mae,
                    "r2": bundle.metadata.regression.r2,
                },
                "dummy_regression": {
                    "rmse": bundle.metadata.dummy_regression.rmse,
                    "mae": bundle.metadata.dummy_regression.mae,
                    "r2": bundle.metadata.dummy_regression.r2,
                },
            },
            file_obj,
            indent=2,
        )


def load_bundle() -> ModelBundle:
    bundle_path, _ = get_model_artifact_paths()
    with bundle_path.open("rb") as file_obj:
        return pickle.load(file_obj)


def read_model_metadata() -> dict[str, Any] | None:
    _, metadata_path = get_model_artifact_paths()
    if not metadata_path.exists() or metadata_path.stat().st_size <= 0:
        return None
    try:
        return json.loads(metadata_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def has_model_artifacts() -> bool:
    ensure_models_dir()
    bundle_path, metadata_path = get_model_artifact_paths()
    return (
        bundle_path.exists()
        and bundle_path.stat().st_size > 0
        and metadata_path.exists()
        and metadata_path.stat().st_size > 0
    )


def get_model_artifact_state() -> dict[str, Any]:
    ensure_models_dir()
    bundle_path, metadata_path = get_model_artifact_paths()
    metadata = read_model_metadata()
    bundle_exists = bundle_path.exists() and bundle_path.stat().st_size > 0
    metadata_exists = metadata_path.exists() and metadata_path.stat().st_size > 0
    if not bundle_exists or not metadata_exists:
        return {
            "state": "missing",
            "expected_version": MODEL_VERSION,
            "actual_version": None,
        }
    if metadata is None:
        return {
            "state": "invalid_metadata",
            "expected_version": MODEL_VERSION,
            "actual_version": None,
        }
    actual_version = str(metadata.get("version", "")).strip() or None
    if actual_version != MODEL_VERSION:
        return {
            "state": "outdated",
            "expected_version": MODEL_VERSION,
            "actual_version": actual_version,
        }
    return {
        "state": "ready",
        "expected_version": MODEL_VERSION,
        "actual_version": actual_version,
    }


def load_or_train_bundle(force_retrain: bool = False) -> ModelBundle:
    if force_retrain:
        raise RuntimeError("Force retrain through load_or_train_bundle is disabled. Use start_training_job().")

    artifact_state = get_model_artifact_state()
    if artifact_state["state"] != "ready":
        raise RuntimeError(
            "Model artifacts are not ready. Trigger training explicitly through POST /train or run train.py."
        )
    try:
        bundle = load_bundle()
    except Exception as exc:
        raise RuntimeError(f"Model artifacts exist but could not be loaded: {exc}") from exc
    if bundle.metadata.version != MODEL_VERSION:
        raise RuntimeError(
            f"Loaded model version {bundle.metadata.version!r} is outdated. Expected {MODEL_VERSION!r}. Retrain the model."
        )
    return bundle


@lru_cache(maxsize=1)
def get_bundle() -> ModelBundle:
    return load_or_train_bundle(force_retrain=False)


def _run_training_job(config: dict[str, Any]) -> None:
    try:
        _update_training_state(
            state="running",
            started_at_utc=_utc_now_iso(),
            finished_at_utc=None,
            last_error=None,
            last_error_traceback=None,
            last_config=config,
        )
        train_and_save_models(**config)
        get_bundle.cache_clear()
        _update_training_state(
            state="succeeded",
            finished_at_utc=_utc_now_iso(),
            last_success_at_utc=_utc_now_iso(),
        )
    except Exception as exc:
        get_bundle.cache_clear()
        _update_training_state(
            state="failed",
            finished_at_utc=_utc_now_iso(),
            last_error=str(exc),
            last_error_traceback=traceback.format_exc(),
        )


def start_training_job(
    *,
    quick: bool = False,
    classifier_iterations: int | None = None,
    regressor_iterations: int | None = None,
    early_stopping_rounds: int = 100,
    max_train_rows: int | None = None,
    max_validation_rows: int | None = None,
) -> dict[str, Any]:
    current_state = get_training_status()
    if current_state["state"] == "running":
        return current_state

    config: dict[str, Any] = {
        "classifier_iterations": classifier_iterations,
        "regressor_iterations": regressor_iterations,
        "early_stopping_rounds": early_stopping_rounds,
        "max_train_rows": max_train_rows,
        "max_validation_rows": max_validation_rows,
    }
    if quick:
        config["classifier_iterations"] = config["classifier_iterations"] or RUNTIME_QUICK_CLASSIFIER_ITERATIONS
        config["regressor_iterations"] = config["regressor_iterations"] or RUNTIME_QUICK_REGRESSOR_ITERATIONS
        config["early_stopping_rounds"] = min(int(config["early_stopping_rounds"] or 100), RUNTIME_QUICK_EARLY_STOPPING_ROUNDS)

    job_id = str(uuid.uuid4())
    _update_training_state(
        state="queued",
        job_id=job_id,
        started_at_utc=None,
        finished_at_utc=None,
        last_error=None,
        last_error_traceback=None,
        last_config=config,
    )
    thread = threading.Thread(target=_run_training_job, kwargs={"config": config}, daemon=True, name=f"train-{job_id[:8]}")
    thread.start()
    return get_training_status()


def _resolve_user_frame(bundle: ModelBundle, client_id: str) -> pd.DataFrame:
    if client_id in bundle.inference_users.index:
        return bundle.inference_users.loc[[client_id]].copy().reset_index(drop=True)
    raise ValueError(f"Unknown client_id={client_id!r}. The service works only with users present in the internal dataset")


def _resolve_categories(bundle: ModelBundle, user_row: pd.Series, explicit_categories: Sequence[str] | None, top_n: int) -> list[str]:
    known_categories = set(bundle.all_categories)

    def _extend_with_fallback(seed_categories: list[str], minimum_size: int) -> list[str]:
        categories = list(dict.fromkeys(seed_categories))
        requested_from_user = [
            _normalize_category(category)
            for category in user_row.get("candidate_categories", [])
            if _normalize_category(category)
        ]
        for category in requested_from_user:
            if category in known_categories and category not in categories:
                categories.append(category)
            if len(categories) >= minimum_size:
                return categories
        for category in bundle.all_categories:
            if category not in categories:
                categories.append(category)
            if len(categories) >= minimum_size:
                break
        return categories

    if explicit_categories:
        resolved_explicit: list[str] = []
        for raw_category in explicit_categories:
            normalized = _normalize_category(raw_category)
            if not normalized:
                continue
            if normalized in known_categories:
                resolved_explicit.append(normalized)
                continue
            inferred = _infer_category(
                normalized,
                all_categories=bundle.all_categories,
                embedding_index=bundle.category_embedding_index,
            )
            if inferred and inferred in known_categories:
                resolved_explicit.append(inferred)
        return _extend_with_fallback(resolved_explicit, top_n)

    requested = [_normalize_category(category) for category in user_row.get("candidate_categories", []) if _normalize_category(category)]
    categories = [category for category in dict.fromkeys(requested) if category in known_categories]
    return _extend_with_fallback(categories, max(top_n, len(categories)))


def _build_candidate_frame(bundle: ModelBundle, user_row: pd.Series, categories: Sequence[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    prediction_month = pd.to_datetime(user_row[MONTH_COL], errors="coerce")
    for category in categories:
        key = (str(user_row[USER_ID_COL]), category)
        if key in bundle.latest_offer_rows.index:
            offer_row = bundle.latest_offer_rows.loc[key]
            if isinstance(offer_row, pd.DataFrame):
                offer_row = offer_row.iloc[-1]
            row = offer_row.to_dict()
            row[MONTH_COL] = prediction_month
            row[CATEGORY_COL] = category
        else:
            row = {
                USER_ID_COL: str(user_row[USER_ID_COL]),
                MONTH_COL: prediction_month,
                CATEGORY_COL: category,
                SNAPSHOT_MONTH_COL: prediction_month,
                "date_first_trnx_prev_3m": pd.NaT,
                "gmv_prev_3m": np.nan,
                "num_trnx_prev_3m": np.nan,
                "hcash_cashback_prev_3m": np.nan,
                "gmv_with_cb_prev_3m": np.nan,
                "offer_score": np.nan,
                CLASSIFICATION_TARGET: np.nan,
                "gmv": np.nan,
                INTERNAL_REGRESSION_TARGET: np.nan,
            }
        rows.append(row)
    return pd.DataFrame(rows)


def _align_feature_frame(frame: pd.DataFrame, bundle: ModelBundle) -> pd.DataFrame:
    aligned = frame.copy()
    for column in bundle.feature_columns:
        if column not in aligned.columns:
            aligned[column] = "missing" if column in bundle.categorical_features else bundle.numeric_fill_values.get(column, 0.0)
    for column in bundle.categorical_features:
        aligned[column] = aligned[column].fillna("missing").astype(str)
    numeric_columns = [column for column in bundle.feature_columns if column not in bundle.categorical_features]
    for column in numeric_columns:
        aligned[column] = pd.to_numeric(aligned[column], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(bundle.numeric_fill_values.get(column, 0.0))
    return aligned


def _build_reasons(row: pd.Series) -> list[str]:
    reasons: list[str] = []
    if row.get("has_recent_category_history", 0.0) > 0:
        reasons.append("У клиента уже была недавняя активность в этой категории за последние 3 месяца")
    if row.get("offer_score_rank_pct", 0.0) >= 0.8:
        reasons.append("Категория находится среди лидеров по внутреннему offer score для этого клиента")
    if row.get("user_history_known", 0.0) > 0 and row.get("user_category_history_activation_rate", 0.0) >= row.get(
        "history_category_activation_rate",
        0.0,
    ):
        reasons.append("История клиента по этой категории лучше среднего по категории")
    if row.get("segment_history_known", 0.0) > 0 and row.get("segment_activation_rate", 0.0) > row.get(
        "history_category_activation_rate",
        0.0,
    ):
        reasons.append("Категория исторически сильнее работает в сегменте пола и возраста клиента")
    if row.get("user_gmv_share_prev_3m", 0.0) >= 0.15:
        reasons.append("Категория занимает заметную долю в недавнем обороте клиента")
    if row.get("snapshot_recency_months", 0.0) > 0:
        reasons.append("Для части признаков использован последний доступный исторический срез по клиенту")
    if not reasons:
        reasons.append("Категория выбрана по совокупности исторических паттернов клиента и глобального спроса")
    return reasons[:3]


def _get_registry_row(bundle: ModelBundle, category: str) -> dict[str, Any]:
    if bundle.category_registry.empty:
        return {
            CATEGORY_COL: category,
            "canonical_category": None,
            "category_status": "fallback",
            "mapping_source": "fallback",
            "mapping_confidence": 0.0,
            "validate_event_count": 0.0,
            "mean_validate_gmv": 0.0,
            "validate_popularity": 0.0,
        }
    normalized_category = _normalize_category(category)
    matches = bundle.category_registry.loc[bundle.category_registry[CATEGORY_COL] == normalized_category]
    if matches.empty:
        canonical_category, mapping_confidence, mapping_source, nearest_category, nearest_similarity = _infer_requested_category_with_details(
            normalized_category,
            all_categories=bundle.all_categories,
            embedding_index=bundle.category_embedding_index,
        )
        category_status = "supported" if normalized_category in bundle.all_categories else ("mapped" if canonical_category else "fallback")
        return {
            CATEGORY_COL: normalized_category,
            "canonical_category": canonical_category,
            "category_status": category_status,
            "mapping_source": mapping_source,
            "mapping_confidence": mapping_confidence,
            "nearest_model_category": nearest_category,
            "nearest_model_similarity": float(nearest_similarity),
            "validate_event_count": 0.0,
            "mean_validate_gmv": 0.0,
            "validate_popularity": 0.0,
        }
    return matches.iloc[0].to_dict()


def _is_hard_unknown_category(registry_row: dict[str, Any]) -> bool:
    canonical_category = registry_row.get("canonical_category")
    nearest_similarity = float(pd.to_numeric(registry_row.get("nearest_model_similarity"), errors="coerce") or 0.0)
    validate_event_count = float(pd.to_numeric(registry_row.get("validate_event_count"), errors="coerce") or 0.0)
    return bool(pd.isna(canonical_category) or canonical_category in {None, ""}) and validate_event_count <= 0.0 and nearest_similarity < UNKNOWN_CATEGORY_ZERO_SCORE_THRESHOLD


def _estimate_non_model_category_score(
    bundle: ModelBundle,
    user_row: pd.Series,
    registry_row: dict[str, Any],
    neighbor_prediction: dict[str, Any] | None = None,
) -> tuple[float, float]:
    user_history = bundle.inference_context["user_history"]
    user_history_row = user_history.loc[user_history[USER_ID_COL] == str(user_row[USER_ID_COL])]
    if user_history_row.empty:
        user_active_rate = float(bundle.inference_context["category_history"]["history_category_activation_rate"].mean())
        user_recent_monthly_gmv = float(bundle.inference_context["category_history"]["history_category_mean_gmv_prev_3m"].fillna(0.0).median() / 3.0)
    else:
        user_history_row = user_history_row.iloc[0]
        user_active_rate = float(pd.to_numeric(user_history_row.get("user_history_active_rate"), errors="coerce") or 0.0)
        total_gmv_prev_3m = float(pd.to_numeric(user_history_row.get("user_history_total_gmv_prev_3m"), errors="coerce") or 0.0)
        offer_count = float(pd.to_numeric(user_history_row.get("user_history_offer_count"), errors="coerce") or 0.0)
        user_recent_monthly_gmv = total_gmv_prev_3m / max(offer_count, 1.0) / 3.0

    global_active_rate = float(bundle.inference_context["category_history"]["history_category_activation_rate"].mean())
    neighbor_similarity = float(pd.to_numeric(registry_row.get("nearest_model_similarity"), errors="coerce") or 0.0)
    neighbor_score = float(neighbor_prediction["score"]) if neighbor_prediction else global_active_rate
    neighbor_spend = float(neighbor_prediction["estimated_spend"]) if neighbor_prediction else user_recent_monthly_gmv
    category_status = str(registry_row.get("category_status", "fallback"))

    if category_status == "novel":
        score = min(0.55, 0.35 * user_active_rate + 0.25 * global_active_rate + 0.40 * neighbor_score * max(neighbor_similarity, 0.0))
        spend = 0.55 * max(user_recent_monthly_gmv, 0.0) + 0.45 * max(neighbor_spend, 0.0) * max(neighbor_similarity, 0.0)
    else:
        score = min(0.35, 0.60 * user_active_rate + 0.25 * global_active_rate + 0.15 * neighbor_score * max(neighbor_similarity, 0.0))
        spend = 0.70 * max(user_recent_monthly_gmv, 0.0) + 0.30 * max(neighbor_spend, 0.0) * max(neighbor_similarity, 0.0)
    return max(score, 0.0), max(spend, 0.0)


def _build_v3_metrics(
    predictions: Sequence[dict[str, Any]],
    *,
    requested_category_count: int | None = None,
) -> dict[str, Any]:
    if not predictions:
        return {
            "requested_category_count": int(requested_category_count or 0),
            "returned_category_count": 0,
            "supported_count": 0,
            "mapped_count": 0,
            "novel_count": 0,
            "fallback_count": 0,
            "average_score": 0.0,
            "average_estimated_spend": 0.0,
            "average_expected_spend": 0.0,
        }

    score_values = [float(item.get("score", 0.0) or 0.0) for item in predictions]
    spend_values = [float(item.get("estimated_spend", 0.0) or 0.0) for item in predictions]
    expected_spend_values = [float(item.get("expected_spend", 0.0) or 0.0) for item in predictions]
    return {
        "requested_category_count": int(requested_category_count or len(predictions)),
        "returned_category_count": len(predictions),
        "supported_count": sum(1 for item in predictions if item.get("category_status") == "supported"),
        "mapped_count": sum(1 for item in predictions if item.get("category_status") == "mapped"),
        "novel_count": sum(1 for item in predictions if item.get("category_status") == "novel"),
        "fallback_count": sum(1 for item in predictions if item.get("category_status") == "fallback"),
        "average_score": round(float(np.mean(score_values)), 6),
        "average_estimated_spend": round(float(np.mean(spend_values)), 2),
        "average_expected_spend": round(float(np.mean(expected_spend_values)), 2),
    }


def _build_v3_predictions(
    bundle: ModelBundle,
    user_row: pd.Series,
    scored_predictions_by_category: dict[str, dict[str, Any]],
    categories: Sequence[str] | None,
    top_n: int | None = None,
) -> list[dict[str, Any]]:
    if categories:
        requested_categories = [_normalize_category(category) for category in categories if _normalize_category(category)]
    else:
        requested_categories = _resolve_categories(bundle, user_row, None, bundle.default_top_n)

    prediction_rows: list[dict[str, Any]] = []
    for requested_category in dict.fromkeys(requested_categories):
        registry_row = _get_registry_row(bundle, requested_category)
        canonical_category = registry_row.get("canonical_category")
        if pd.isna(canonical_category):
            canonical_category = None
        category_status = str(registry_row.get("category_status", "fallback"))
        mapping_source = str(registry_row.get("mapping_source", "fallback"))
        mapping_confidence = float(pd.to_numeric(registry_row.get("mapping_confidence"), errors="coerce") or 0.0)
        nearest_model_category = registry_row.get("nearest_model_category")
        nearest_model_similarity = float(pd.to_numeric(registry_row.get("nearest_model_similarity"), errors="coerce") or 0.0)

        if canonical_category and canonical_category in scored_predictions_by_category:
            base_prediction = scored_predictions_by_category[canonical_category]
            penalty_key = "supported" if category_status == "supported" else mapping_source
            penalty = CATEGORY_MAPPING_PENALTIES.get(penalty_key, 0.9)
            score = float(base_prediction["score"]) * penalty
            estimated_spend = float(base_prediction["estimated_spend"])
            expected_spend = score * estimated_spend
            reasons = list(base_prediction["reasons"])
            if category_status == "mapped":
                reasons.append(f"Категория сопоставлена с модельной категорией '{canonical_category}'")
                reasons.append(f"Источник нормализации категории: {mapping_source}")
                if mapping_source == "llm":
                    reasons.append("Для сопоставления была использована локальная LLM для подбора ближайшей канонической категории")
            else:
                reasons = reasons[:3]
        else:
            neighbor_prediction = None
            if nearest_model_category and nearest_model_category in scored_predictions_by_category:
                neighbor_prediction = scored_predictions_by_category[str(nearest_model_category)]
            if _is_hard_unknown_category(registry_row):
                score = 0.0
                estimated_spend = 0.0
                expected_spend = 0.0
                reasons = [
                    "Категория слишком непонятная для надежного сопоставления и поэтому получила score=0",
                    "Ни alias, ни LLM, ни embedding similarity не дали достаточно уверенного соответствия",
                ]
                if requested_category:
                    reasons.append(f"Backend может безопасно обработать категорию '{requested_category}' как отказ ML-слоя")
            else:
                score, estimated_spend = _estimate_non_model_category_score(bundle, user_row, registry_row, neighbor_prediction)
                expected_spend = score * estimated_spend
                if category_status == "novel":
                    reasons = [
                        "Категория новая для основной модели и оценена через low-level novel-category логику",
                        "Для оценки использованы история клиента и ближайшая каноническая категория в embedding-пространстве",
                    ]
                    if nearest_model_category:
                        reasons.append(
                            f"Ближайшая каноническая категория: '{nearest_model_category}' (similarity={nearest_model_similarity:.3f})"
                        )
                else:
                    reasons = [
                        "Категория отсутствует в тренировочном словаре модели и оценена через консервативную fallback-логику",
                        "Во fallback использованы общая склонность клиента к активации и слабый embedding-сосед",
                    ]
                    if nearest_model_category:
                        reasons.append(
                            f"Слабый ближайший сосед в embedding-пространстве: '{nearest_model_category}' (similarity={nearest_model_similarity:.3f})"
                        )

        prediction_rows.append(
            {
                "category": requested_category,
                "canonical_category": canonical_category,
                "category_status": category_status,
                "mapping_source": mapping_source,
                "mapping_confidence": round(mapping_confidence, 6),
                "score": round(max(score, 0.0), 6),
                "estimated_spend": round(max(estimated_spend, 0.0), 2),
                "expected_spend": round(max(expected_spend, 0.0), 2),
                "reasons": reasons[:4],
            }
        )

    sorted_rows = sorted(prediction_rows, key=lambda item: item["score"], reverse=True)
    if top_n is None:
        return sorted_rows
    return sorted_rows[: max(int(top_n), 0)]


def predict(
    *,
    client_id: str,
    categories: Sequence[str] | None = None,
    top_n: int | None = None,
) -> dict[str, Any]:
    metadata = read_model_metadata() or {}
    bundle: ModelBundle | None = None
    effective_top_n = int(top_n or DEFAULT_TOP_N)

    try:
        bundle = get_bundle()
        effective_top_n = int(top_n or bundle.default_top_n)
    except Exception as exc:
        _ensure_client_known_for_fallback(client_id)
        fallback_response = _build_popular_fallback_response(
            metadata=metadata,
            categories=categories,
            top_n=effective_top_n,
            failure_reason=str(exc),
            bundle=None,
        )
        if fallback_response is not None:
            return fallback_response
        raise RuntimeError(f"Model artifacts are not ready and no popular fallback is available: {exc}") from exc

    try:
        user_frame = _resolve_user_frame(bundle, client_id=client_id)
        user_row = user_frame.iloc[0]
        if categories:
            requested_categories = [_normalize_category(category) for category in categories if _normalize_category(category)]
            resolved_categories = []
            for requested_category in requested_categories:
                registry_row = _get_registry_row(bundle, requested_category)
                canonical_category = registry_row.get("canonical_category")
                if canonical_category and canonical_category not in resolved_categories:
                    resolved_categories.append(str(canonical_category))
            if not resolved_categories:
                for category in _resolve_categories(bundle, user_row, None, effective_top_n):
                    if category not in resolved_categories:
                        resolved_categories.append(category)
        else:
            resolved_categories = _resolve_categories(bundle, user_row, categories, effective_top_n)
        candidate_frame = _build_candidate_frame(bundle, user_row, resolved_categories)
        feature_frame = build_feature_frame(candidate_frame, user_frame, bundle.inference_context)
        aligned = _align_feature_frame(feature_frame, bundle)

        activation_scores = bundle.classifier.predict_proba(aligned[bundle.feature_columns])[:, 1]
        raw_spend_predictions = _inverse_log_predictions(bundle.regressor.predict(aligned[bundle.feature_columns]))
        category_priors = feature_frame["history_category_activation_rate"].fillna(0.0).to_numpy(dtype=float)
        user_history_series = pd.to_numeric(feature_frame["user_category_history_activation_rate"], errors="coerce")
        segment_series = pd.to_numeric(feature_frame["segment_activation_rate"], errors="coerce")
        user_priors = np.where(user_history_series.notna().to_numpy(), user_history_series.fillna(0.0).to_numpy(dtype=float), category_priors)
        segment_priors = np.where(segment_series.notna().to_numpy(), segment_series.fillna(0.0).to_numpy(dtype=float), category_priors)
        history_flags = feature_frame["user_history_known"].fillna(0.0).to_numpy(dtype=float)

        final_scores = np.where(
            history_flags > 0,
            0.60 * activation_scores + 0.25 * user_priors + 0.10 * segment_priors + 0.05 * category_priors,
            0.70 * activation_scores + 0.20 * segment_priors + 0.10 * category_priors,
        )
        conditional_spend = _blend_spend_estimate(feature_frame, raw_spend_predictions, spend_cap=bundle.spend_cap)
        expected_spend = final_scores * conditional_spend

        scored = feature_frame[[CATEGORY_COL]].copy()
        scored["score"] = final_scores
        scored["estimated_spend"] = _clip_non_negative(conditional_spend)
        scored["expected_spend"] = _clip_non_negative(expected_spend)
        scored["reasons"] = feature_frame.apply(_build_reasons, axis=1)
        scored = scored.sort_values("score", ascending=False)

        full_predictions = [
            {
                "category": str(row[CATEGORY_COL]),
                "score": round(float(row["score"]), 6),
                "estimated_spend": round(float(row["estimated_spend"]), 2),
                "expected_spend": round(float(row["expected_spend"]), 2),
                "reasons": row["reasons"],
            }
            for _, row in scored.iterrows()
        ]
        predictions = _build_v3_predictions(
            bundle,
            user_row,
            {item["category"]: item for item in full_predictions},
            categories,
            effective_top_n,
        )
        response: dict[str, Any] = {
            "predictions": predictions,
            "category_metrics": _build_v3_metrics(
                predictions,
                requested_category_count=len(categories) if categories else len(resolved_categories),
            ),
        }
        return response
    except ValueError:
        raise
    except Exception as exc:
        fallback_response = _build_popular_fallback_response(
            metadata=metadata,
            categories=categories,
            top_n=effective_top_n,
            failure_reason=str(exc),
            bundle=bundle,
        )
        if fallback_response is not None:
            return fallback_response
        raise RuntimeError(f"Prediction failed and no popular fallback is available: {exc}") from exc


def _classification_metrics_to_dict(metrics: ClassificationMetrics) -> dict[str, float]:
    return {
        "roc_auc": metrics.roc_auc,
        "precision_at_3": metrics.precision_at_3,
        "recall_at_3": metrics.recall_at_3,
        "precision_at_5": metrics.precision_at_5,
        "recall_at_5": metrics.recall_at_5,
        "ndcg_at_5": metrics.ndcg_at_5,
    }


def _regression_metrics_to_dict(metrics: RegressionMetrics) -> dict[str, float]:
    return {
        "rmse": metrics.rmse,
        "mae": metrics.mae,
        "r2": metrics.r2,
    }


def _build_similarity_metrics(bundle: ModelBundle) -> dict[str, Any] | None:
    if bundle.category_registry.empty:
        return None

    similarities = pd.to_numeric(bundle.category_registry["nearest_model_similarity"], errors="coerce").fillna(0.0)
    return {
        "average_similarity": round(float(similarities.mean()), 6),
        "strong_match_count": int((similarities >= EMBEDDING_MATCH_THRESHOLD).sum()),
        "borderline_match_count": int(((similarities >= EMBEDDING_NOVEL_THRESHOLD) & (similarities < EMBEDDING_MATCH_THRESHOLD)).sum()),
        "weak_match_count": int((similarities < EMBEDDING_NOVEL_THRESHOLD).sum()),
        "hard_unknown_count": int(bundle.category_registry.apply(lambda row: _is_hard_unknown_category(row.to_dict()), axis=1).sum()),
    }


def _build_popular_fallback_catalog(bundle: ModelBundle) -> dict[str, Any] | None:
    category_history = bundle.inference_context.get("category_history")
    if not isinstance(category_history, pd.DataFrame) or category_history.empty:
        return None

    ranked = category_history.copy()
    ranked[CATEGORY_COL] = ranked[CATEGORY_COL].astype(str)
    ranked["history_category_activation_rate"] = pd.to_numeric(
        ranked["history_category_activation_rate"],
        errors="coerce",
    ).fillna(0.0)
    ranked["history_category_offer_count"] = pd.to_numeric(
        ranked["history_category_offer_count"],
        errors="coerce",
    ).fillna(0.0)
    ranked["history_category_mean_gmv_prev_3m"] = pd.to_numeric(
        ranked["history_category_mean_gmv_prev_3m"],
        errors="coerce",
    ).fillna(0.0)
    ranked = ranked.sort_values(
        ["history_category_activation_rate", "history_category_offer_count", "history_category_mean_gmv_prev_3m"],
        ascending=[False, False, False],
    ).drop_duplicates(CATEGORY_COL)

    max_offer_count = max(float(ranked["history_category_offer_count"].max()), 1.0)
    categories: list[dict[str, Any]] = []
    for _, row in ranked.head(POPULAR_FALLBACK_CATEGORY_LIMIT).iterrows():
        activation_rate = float(row["history_category_activation_rate"])
        offer_share = float(row["history_category_offer_count"]) / max_offer_count
        popularity_score = max(0.0, min(1.0, 0.75 * activation_rate + 0.25 * offer_share))
        categories.append(
            {
                "category": str(row[CATEGORY_COL]),
                "popularity_score": round(popularity_score, 6),
                "activation_rate": round(activation_rate, 6),
                "offer_count": int(float(row["history_category_offer_count"])),
                "average_gmv_prev_3m": round(float(row["history_category_mean_gmv_prev_3m"]), 2),
            }
        )

    if not categories:
        return None

    return {
        "state": "ready",
        "source": "global_category_history",
        "generated_at_utc": _utc_now_iso(),
        "category_count": len(categories),
        "categories": categories,
    }


@lru_cache(maxsize=1)
def _build_raw_popular_fallback_catalog() -> dict[str, Any] | None:
    try:
        offers = load_default_offers_cached()
    except Exception:
        return None
    if offers.empty or CATEGORY_COL not in offers.columns:
        return None

    ranked = offers.groupby(CATEGORY_COL, as_index=False).agg(
        history_category_activation_rate=(CLASSIFICATION_TARGET, "mean"),
        history_category_offer_count=(CLASSIFICATION_TARGET, "size"),
        history_category_mean_gmv_prev_3m=("gmv_prev_3m", "mean"),
    )
    if ranked.empty:
        return None
    ranked[CATEGORY_COL] = ranked[CATEGORY_COL].map(_normalize_category)
    ranked = ranked.loc[ranked[CATEGORY_COL] != ""].copy()
    if ranked.empty:
        return None
    ranked["history_category_activation_rate"] = pd.to_numeric(
        ranked["history_category_activation_rate"],
        errors="coerce",
    ).fillna(0.0)
    ranked["history_category_offer_count"] = pd.to_numeric(
        ranked["history_category_offer_count"],
        errors="coerce",
    ).fillna(0.0)
    ranked["history_category_mean_gmv_prev_3m"] = pd.to_numeric(
        ranked["history_category_mean_gmv_prev_3m"],
        errors="coerce",
    ).fillna(0.0)
    ranked = ranked.sort_values(
        ["history_category_activation_rate", "history_category_offer_count", "history_category_mean_gmv_prev_3m"],
        ascending=[False, False, False],
    ).drop_duplicates(CATEGORY_COL)

    max_offer_count = max(float(ranked["history_category_offer_count"].max()), 1.0)
    categories: list[dict[str, Any]] = []
    for _, row in ranked.head(POPULAR_FALLBACK_CATEGORY_LIMIT).iterrows():
        activation_rate = float(row["history_category_activation_rate"])
        offer_share = float(row["history_category_offer_count"]) / max_offer_count
        popularity_score = max(0.0, min(1.0, 0.75 * activation_rate + 0.25 * offer_share))
        categories.append(
            {
                "category": str(row[CATEGORY_COL]),
                "popularity_score": round(popularity_score, 6),
                "activation_rate": round(activation_rate, 6),
                "offer_count": int(float(row["history_category_offer_count"])),
                "average_gmv_prev_3m": round(float(row["history_category_mean_gmv_prev_3m"]), 2),
            }
        )
    if not categories:
        return None
    return {
        "state": "ready",
        "source": "raw_offers_history",
        "generated_at_utc": _utc_now_iso(),
        "category_count": len(categories),
        "categories": categories,
    }


def _get_popular_fallback_catalog(
    metadata: dict[str, Any] | None = None,
    bundle: ModelBundle | None = None,
) -> dict[str, Any] | None:
    raw_catalog = (metadata or {}).get("popular_fallback")
    if isinstance(raw_catalog, dict) and isinstance(raw_catalog.get("categories"), list) and raw_catalog["categories"]:
        return raw_catalog
    if bundle is not None:
        return _build_popular_fallback_catalog(bundle)
    return _build_raw_popular_fallback_catalog()


def warm_popular_fallback_catalog() -> dict[str, Any] | None:
    return _get_popular_fallback_catalog(metadata=read_model_metadata() or {}, bundle=None)


def warm_reserve_mode_caches() -> dict[str, Any]:
    fallback_catalog = warm_popular_fallback_catalog()
    try:
        known_user_count = len(load_known_user_ids_cached())
    except Exception:
        known_user_count = 0
    return {
        "popular_fallback_ready": bool(fallback_catalog),
        "known_user_count": known_user_count,
    }


def _build_popular_fallback_response(
    *,
    metadata: dict[str, Any] | None,
    categories: Sequence[str] | None,
    top_n: int,
    failure_reason: str,
    bundle: ModelBundle | None = None,
) -> dict[str, Any] | None:
    catalog = _get_popular_fallback_catalog(metadata=metadata, bundle=bundle)
    if not catalog:
        return None

    catalog_items = [item for item in catalog.get("categories", []) if _normalize_category(item.get("category"))]
    if not catalog_items:
        return None

    normalized_requested = list(
        dict.fromkeys(_normalize_category(category) for category in (categories or []) if _normalize_category(category))
    )
    catalog_by_category = {
        _normalize_category(item["category"]): item
        for item in catalog_items
        if _normalize_category(item.get("category"))
    }

    selected_categories: list[str] = []
    for category in normalized_requested:
        if category in catalog_by_category and category not in selected_categories:
            selected_categories.append(category)
    for item in catalog_items:
        category = _normalize_category(item["category"])
        if category not in selected_categories:
            selected_categories.append(category)
        if len(selected_categories) >= max(int(top_n), 1):
            break

    predictions: list[dict[str, Any]] = []
    for category in selected_categories[: max(int(top_n), 1)]:
        item = catalog_by_category[category]
        score = float(pd.to_numeric(item.get("popularity_score"), errors="coerce") or 0.0)
        estimated_spend = float(pd.to_numeric(item.get("average_gmv_prev_3m"), errors="coerce") or 0.0)
        predictions.append(
            {
                "category": category,
                "canonical_category": None,
                "category_status": "fallback",
                "mapping_source": "fallback",
                "mapping_confidence": 0.0,
                "score": round(max(score, 0.0), 6),
                "estimated_spend": round(max(estimated_spend, 0.0), 2),
                "expected_spend": round(max(score, 0.0) * max(estimated_spend, 0.0), 2),
                "reasons": [
                    "Основная модель временно недоступна, поэтому сервис перешел в резервный режим с популярными категориями",
                    f"Категория выбрана из популярного fallback-каталога ({catalog.get('source', 'metadata')})",
                    f"Причина деградации: {failure_reason}",
                ],
            }
        )

    return {
        "predictions": predictions,
        "category_metrics": _build_v3_metrics(
            predictions,
            requested_category_count=len(normalized_requested) if normalized_requested else len(predictions),
        ),
        "serving_mode": "popular_fallback",
        "fallback_reason": failure_reason,
    }


def _ensure_client_known_for_fallback(client_id: str) -> None:
    try:
        known_user_ids = load_known_user_ids_cached()
    except Exception as exc:
        raise RuntimeError(f"Cannot validate client_id for reserve mode: {exc}") from exc
    normalized_client_id = str(client_id)
    if normalized_client_id not in known_user_ids:
        raise ValueError(
            f"Unknown client_id={normalized_client_id!r}. The service works only with users present in the internal dataset"
        )


def _js_divergence(left: pd.Series, right: pd.Series) -> float:
    union_index = sorted(set(left.index.astype(str)) | set(right.index.astype(str)))
    if not union_index:
        return 0.0
    left_values = left.reindex(union_index, fill_value=0.0).to_numpy(dtype=float)
    right_values = right.reindex(union_index, fill_value=0.0).to_numpy(dtype=float)
    left_values = left_values / max(left_values.sum(), 1.0)
    right_values = right_values / max(right_values.sum(), 1.0)
    midpoint = 0.5 * (left_values + right_values)

    def _safe_kl(values: np.ndarray, target: np.ndarray) -> float:
        mask = values > 0
        if not np.any(mask):
            return 0.0
        return float(np.sum(values[mask] * np.log2(values[mask] / np.clip(target[mask], 1e-12, None))))

    return 0.5 * _safe_kl(left_values, midpoint) + 0.5 * _safe_kl(right_values, midpoint)


@lru_cache(maxsize=8)
def _build_drift_metrics_cached(category_signature: str) -> dict[str, Any] | None:
    try:
        offers = load_default_offers_cached()
    except Exception as exc:
        return {"state": "unavailable", "error": str(exc)}

    if offers.empty or offers[MONTH_COL].nunique() < 2:
        return {"state": "unavailable", "error": "Need at least two months of offers to estimate drift"}

    latest_month = pd.Timestamp(offers[MONTH_COL].max())
    baseline = offers.loc[offers[MONTH_COL] < latest_month].copy()
    if baseline.empty:
        return {"state": "unavailable", "error": "Baseline window for drift is empty"}

    latest_frame = offers.loc[offers[MONTH_COL] == latest_month].copy()
    latest_distribution = latest_frame[CATEGORY_COL].value_counts(normalize=True)
    baseline_distribution = baseline[CATEGORY_COL].value_counts(normalize=True)
    category_js = _js_divergence(latest_distribution, baseline_distribution)
    latest_offer_score_mean = float(pd.to_numeric(latest_frame["offer_score"], errors="coerce").fillna(0.0).mean())
    baseline_offer_score_mean = float(pd.to_numeric(baseline["offer_score"], errors="coerce").fillna(0.0).mean())
    latest_gmv_mean = float(pd.to_numeric(latest_frame["gmv_prev_3m"], errors="coerce").fillna(0.0).mean())
    baseline_gmv_mean = float(pd.to_numeric(baseline["gmv_prev_3m"], errors="coerce").fillna(0.0).mean())
    unseen_category_share = 0.0
    known_categories = {category for category in category_signature.split("|") if category}
    if known_categories:
        unseen_category_share = float((~latest_frame[CATEGORY_COL].isin(known_categories)).mean())

    score_delta = latest_offer_score_mean - baseline_offer_score_mean
    state = "healthy"
    if (
        category_js >= DRIFT_JS_ALERT_THRESHOLD
        or unseen_category_share >= DRIFT_UNSEEN_ALERT_THRESHOLD
        or abs(score_delta) >= DRIFT_SCORE_DELTA_ALERT_THRESHOLD
    ):
        state = "alert"
    elif (
        category_js >= DRIFT_JS_HEALTHY_THRESHOLD
        or unseen_category_share >= DRIFT_UNSEEN_HEALTHY_THRESHOLD
        or abs(score_delta) >= DRIFT_SCORE_DELTA_HEALTHY_THRESHOLD
    ):
        state = "watch"

    return {
        "state": state,
        "latest_month": str(latest_month.date()),
        "baseline_month_count": int(baseline[MONTH_COL].nunique()),
        "category_js_divergence": round(category_js, 6),
        "offer_score_mean_delta": round(score_delta, 6),
        "gmv_prev_3m_mean_delta": round(latest_gmv_mean - baseline_gmv_mean, 6),
        "unseen_category_share": round(unseen_category_share, 6),
    }


def _build_drift_metrics(bundle: ModelBundle | None) -> dict[str, Any] | None:
    if bundle is None:
        return _build_drift_metrics_cached("")
    signature = "|".join(bundle.all_categories)
    return _build_drift_metrics_cached(signature)


def get_status() -> dict[str, Any]:
    bundle_path, _ = get_model_artifact_paths()
    artifact_state = get_model_artifact_state()
    metadata = read_model_metadata() or {}
    bundle_error = None if artifact_state["state"] == "ready" else f"Model artifact state is {artifact_state['state']}"
    validate_only_count = int(metadata.get("validate_only_category_count", 0) or 0)
    category_registry_metrics = metadata.get("category_registry_metrics")
    validate_taxonomy_metrics = metadata.get("validate_taxonomy_metrics")
    similarity_metrics = metadata.get("similarity_metrics")
    drift_metrics = metadata.get("drift_metrics")
    popular_fallback = metadata.get("popular_fallback")
    if not (isinstance(popular_fallback, dict) and popular_fallback.get("categories")):
        popular_fallback = _get_popular_fallback_catalog(metadata=metadata, bundle=None)
    popular_fallback_status = {
        "available": bool(isinstance(popular_fallback, dict) and popular_fallback.get("categories")),
        "source": popular_fallback.get("source") if isinstance(popular_fallback, dict) else None,
        "category_count": int(popular_fallback.get("category_count", 0) or 0) if isinstance(popular_fallback, dict) else 0,
        "generated_at_utc": popular_fallback.get("generated_at_utc") if isinstance(popular_fallback, dict) else None,
    }
    training_status = get_training_status()
    llm_status = get_llm_resolver_status()
    models_loaded = artifact_state["state"] == "ready" and bool(metadata)

    version = metadata.get("version")
    spend_model_type = metadata.get("spend_model_type")
    metric_source = metadata.get("metric_source")
    demo_data_source = metadata.get("demo_data_source")
    trained_at_utc = metadata.get("trained_at_utc")
    holdout_month = metadata.get("holdout_month")
    supported_category_count = int(metadata.get("supported_category_count", 0) or 0)
    registry_category_count = int(metadata.get("registry_category_count", 0) or 0)
    train_rows = metadata.get("train_rows")
    validation_rows = metadata.get("validation_rows")
    test_rows = metadata.get("test_rows")
    validation_classification_metrics = metadata.get("validation_classification")
    dummy_validation_classification_metrics = metadata.get("dummy_validation_classification")
    validation_regression_metrics = metadata.get("validation_regression")
    dummy_validation_regression_metrics = metadata.get("dummy_validation_regression")
    classification_metrics = metadata.get("classification")
    dummy_classification_metrics = metadata.get("dummy_classification")
    regression_metrics = metadata.get("regression")
    dummy_regression_metrics = metadata.get("dummy_regression")

    return {
        "models_loaded": models_loaded,
        "model_ready": artifact_state["state"] == "ready" and models_loaded,
        "model_artifact_state": artifact_state["state"],
        "model_load_error": bundle_error,
        "model_bundle_path": str(bundle_path),
        "version": version,
        "spend_model_type": spend_model_type,
        "metric_source": metric_source,
        "demo_data_source": demo_data_source,
        "trained_at_utc": trained_at_utc,
        "holdout_month": holdout_month,
        "supported_category_count": supported_category_count,
        "registry_category_count": registry_category_count,
        "validate_only_category_count": validate_only_count,
        "category_registry_metrics": category_registry_metrics,
        "validate_taxonomy_metrics": validate_taxonomy_metrics,
        "similarity_metrics": similarity_metrics,
        "drift_metrics": drift_metrics,
        "popular_fallback_status": popular_fallback_status,
        "llm_resolver_status": llm_status,
        "training_status": training_status,
        "train_rows": train_rows,
        "validation_rows": validation_rows,
        "test_rows": test_rows,
        "validation_classification_metrics": validation_classification_metrics,
        "dummy_validation_classification_metrics": dummy_validation_classification_metrics,
        "validation_regression_metrics": validation_regression_metrics,
        "dummy_validation_regression_metrics": dummy_validation_regression_metrics,
        "classification_metrics": classification_metrics,
        "dummy_classification_metrics": dummy_classification_metrics,
        "regression_metrics": regression_metrics,
        "dummy_regression_metrics": dummy_regression_metrics,
    }
