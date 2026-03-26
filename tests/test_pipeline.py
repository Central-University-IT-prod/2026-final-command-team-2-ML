from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import pipeline
from pipeline import (
    CATEGORY_COL,
    MONTH_COL,
    USER_ID_COL,
    ClassificationMetrics,
    ModelBundle,
    RegressionMetrics,
    TrainingMetadata,
    _resolve_categories,
    build_feature_frame,
    build_history_context,
    get_model_artifact_state,
    get_status,
    load_or_train_bundle,
    predict,
    prepare_users,
    read_model_metadata,
)


class FakeClassifier:
    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        scores = frame["offer_score"].fillna(0.0).to_numpy(dtype=float)
        scores = np.clip(scores, 0.0, 1.0)
        return np.column_stack([1.0 - scores, scores])


class FakeRegressor:
    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.clip(frame["gmv_prev_3m"].fillna(0.0).to_numpy(dtype=float) / 2.0, 0.0, None)


def _build_test_bundle() -> ModelBundle:
    raw_users = pd.DataFrame(
        [
            {
                USER_ID_COL: "u1",
                MONTH_COL: "2027-06-01",
                "soc_dem___gender_cd": "g1",
                "soc_dem___education_level_cd": "edu1",
                "soc_dem___marital_status_cd": "m1",
                "soc_dem___foreign_flg": "0",
                "soc_dem___age_bucket": "25-34",
                "soc_dem___income_bucket": "high",
                "lifestyle___super_cnt_90": 3,
                "mb_session___cnt_90": 10,
                "loyalty_cashback_category_nm_arr": "['Рестораны', 'Аптеки', 'Пятерочка']",
            }
        ]
    )
    users = prepare_users(raw_users)

    history_offers = pd.DataFrame(
        [
            {
                USER_ID_COL: "u1",
                MONTH_COL: pd.Timestamp("2027-04-01"),
                CATEGORY_COL: "Рестораны",
                "date_first_trnx_prev_3m": pd.Timestamp("2027-03-15"),
                "gmv_prev_3m": 900.0,
                "num_trnx_prev_3m": 3.0,
                "hcash_cashback_prev_3m": 45.0,
                "gmv_with_cb_prev_3m": 500.0,
                "offer_score": 0.85,
                "active_flg": 1.0,
                "gmv": 300.0,
                "cashback": 30.0,
            },
            {
                USER_ID_COL: "u1",
                MONTH_COL: pd.Timestamp("2027-05-01"),
                CATEGORY_COL: "Аптеки",
                "date_first_trnx_prev_3m": pd.Timestamp("2027-04-10"),
                "gmv_prev_3m": 300.0,
                "num_trnx_prev_3m": 2.0,
                "hcash_cashback_prev_3m": 15.0,
                "gmv_with_cb_prev_3m": 150.0,
                "offer_score": 0.45,
                "active_flg": 0.0,
                "gmv": 100.0,
                "cashback": 10.0,
            },
            {
                USER_ID_COL: "u2",
                MONTH_COL: pd.Timestamp("2027-05-01"),
                CATEGORY_COL: "Рестораны",
                "date_first_trnx_prev_3m": pd.Timestamp("2027-04-01"),
                "gmv_prev_3m": 600.0,
                "num_trnx_prev_3m": 2.0,
                "hcash_cashback_prev_3m": 30.0,
                "gmv_with_cb_prev_3m": 220.0,
                "offer_score": 0.60,
                "active_flg": 1.0,
                "gmv": 250.0,
                "cashback": 25.0,
            },
        ]
    )
    context = build_history_context(history_offers, users)

    latest_offer_rows = pd.DataFrame(
        [
            {
                USER_ID_COL: "u1",
                MONTH_COL: pd.Timestamp("2027-06-01"),
                CATEGORY_COL: "Рестораны",
                "offer_snapshot_month": pd.Timestamp("2027-05-01"),
                "date_first_trnx_prev_3m": pd.Timestamp("2027-05-01"),
                "gmv_prev_3m": 1200.0,
                "num_trnx_prev_3m": 4.0,
                "hcash_cashback_prev_3m": 60.0,
                "gmv_with_cb_prev_3m": 700.0,
                "offer_score": 0.90,
                "active_flg": np.nan,
                "gmv": np.nan,
                "cashback": np.nan,
            },
            {
                USER_ID_COL: "u1",
                MONTH_COL: pd.Timestamp("2027-06-01"),
                CATEGORY_COL: "Аптеки",
                "offer_snapshot_month": pd.Timestamp("2027-05-01"),
                "date_first_trnx_prev_3m": pd.Timestamp("2027-05-05"),
                "gmv_prev_3m": 200.0,
                "num_trnx_prev_3m": 1.0,
                "hcash_cashback_prev_3m": 5.0,
                "gmv_with_cb_prev_3m": 80.0,
                "offer_score": 0.30,
                "active_flg": np.nan,
                "gmv": np.nan,
                "cashback": np.nan,
            },
            {
                USER_ID_COL: "u1",
                MONTH_COL: pd.Timestamp("2027-06-01"),
                CATEGORY_COL: "Супермаркеты",
                "offer_snapshot_month": pd.Timestamp("2027-05-01"),
                "date_first_trnx_prev_3m": pd.Timestamp("2027-05-03"),
                "gmv_prev_3m": 500.0,
                "num_trnx_prev_3m": 5.0,
                "hcash_cashback_prev_3m": 20.0,
                "gmv_with_cb_prev_3m": 250.0,
                "offer_score": 0.70,
                "active_flg": np.nan,
                "gmv": np.nan,
                "cashback": np.nan,
            },
        ]
    ).set_index([USER_ID_COL, CATEGORY_COL], drop=False)

    metadata = TrainingMetadata(
        version="test-version",
        trained_at_utc="2026-01-01T00:00:00+00:00",
        holdout_month="2027-07-01",
        train_rows=100,
        validation_rows=20,
        test_rows=10,
        validation_classification=ClassificationMetrics(roc_auc=0.88, precision_at_3=0.35, recall_at_3=0.42, precision_at_5=0.3, recall_at_5=0.5, ndcg_at_5=0.55),
        validation_regression=RegressionMetrics(rmse=110.0, mae=60.0, r2=0.22),
        dummy_validation_classification=ClassificationMetrics(roc_auc=0.5, precision_at_3=0.2, recall_at_3=0.3, precision_at_5=0.18, recall_at_5=0.34, ndcg_at_5=0.3),
        dummy_validation_regression=RegressionMetrics(rmse=130.0, mae=75.0, r2=-0.1),
        classification=ClassificationMetrics(roc_auc=0.9, precision_at_3=0.4, recall_at_3=0.5, precision_at_5=0.36, recall_at_5=0.6, ndcg_at_5=0.6),
        regression=RegressionMetrics(rmse=100.0, mae=50.0, r2=0.28),
        dummy_classification=ClassificationMetrics(roc_auc=0.5, precision_at_3=0.2, recall_at_3=0.3, precision_at_5=0.18, recall_at_5=0.34, ndcg_at_5=0.3),
        dummy_regression=RegressionMetrics(rmse=120.0, mae=70.0, r2=-0.08),
    )

    feature_seed = build_feature_frame(
        latest_offer_rows.reset_index(drop=True),
        users,
        context,
    )
    categorical_features = [
        CATEGORY_COL,
        "user_soc_dem___gender_cd",
        "user_soc_dem___education_level_cd",
        "user_soc_dem___marital_status_cd",
        "user_soc_dem___foreign_flg",
        "user_soc_dem___age_bucket",
        "user_soc_dem___income_bucket",
    ]
    excluded = {
        USER_ID_COL,
        MONTH_COL,
        "offer_snapshot_month",
        "date_first_trnx_prev_3m",
        "active_flg",
        "cashback",
        "gmv",
        "candidate_categories",
        "validate_target",
        "validate_gmv",
    }
    feature_columns = [column for column in feature_seed.columns if column not in excluded]
    numeric_fill_values: dict[str, float] = {}
    for column in feature_columns:
        if column not in categorical_features:
            series = pd.to_numeric(feature_seed[column], errors="coerce")
            numeric_fill_values[column] = float(series.median()) if series.notna().any() else 0.0

    return ModelBundle(
        classifier=FakeClassifier(),
        regressor=FakeRegressor(),
        category_embedding_index=None,
        feature_columns=feature_columns,
        categorical_features=categorical_features,
        numeric_fill_values=numeric_fill_values,
        inference_users=users.set_index(USER_ID_COL, drop=False),
        inference_context=context,
        latest_offer_rows=latest_offer_rows,
        category_registry=pd.DataFrame(
            [
                {
                    CATEGORY_COL: "Рестораны",
                    "canonical_category": "Рестораны",
                    "category_status": "supported",
                    "mapping_source": "supported",
                    "mapping_confidence": 1.0,
                    "nearest_model_category": "Рестораны",
                    "nearest_model_similarity": 1.0,
                    "validate_event_count": 10.0,
                    "mean_validate_gmv": 900.0,
                    "validate_popularity": 1.0,
                },
                {
                    CATEGORY_COL: "Супермаркеты",
                    "canonical_category": "Супермаркеты",
                    "category_status": "supported",
                    "mapping_source": "supported",
                    "mapping_confidence": 1.0,
                    "nearest_model_category": "Супермаркеты",
                    "nearest_model_similarity": 1.0,
                    "validate_event_count": 12.0,
                    "mean_validate_gmv": 2500.0,
                    "validate_popularity": 1.0,
                },
                {
                    CATEGORY_COL: "Медицина",
                    "canonical_category": "Аптеки",
                    "category_status": "mapped",
                    "mapping_source": "alias",
                    "mapping_confidence": 1.0,
                    "nearest_model_category": "Аптеки",
                    "nearest_model_similarity": 1.0,
                    "validate_event_count": 8.0,
                    "mean_validate_gmv": 700.0,
                    "validate_popularity": 0.7,
                },
                {
                    CATEGORY_COL: "Маркетплейсы",
                    "canonical_category": None,
                    "category_status": "novel",
                    "mapping_source": "fallback",
                    "mapping_confidence": 0.0,
                    "nearest_model_category": "Супермаркеты",
                    "nearest_model_similarity": 0.31,
                    "validate_event_count": 15.0,
                    "mean_validate_gmv": 1500.0,
                    "validate_popularity": 1.0,
                },
            ]
        ),
        spend_cap=5000.0,
        metadata=metadata,
        all_categories=["Рестораны", "Аптеки", "Супермаркеты", "Такси"],
        default_top_n=10,
    )


def test_prepare_users_parses_candidate_categories() -> None:
    raw_users = pd.DataFrame(
        [
            {
                USER_ID_COL: "u1",
                MONTH_COL: "2027-06-01",
                "soc_dem___gender_cd": "g1",
                "soc_dem___age_bucket": "25-34",
                "loyalty_cashback_category_nm_arr": "[' Рестораны ', 'Аптеки', '']",
            }
        ]
    )

    prepared = prepare_users(raw_users)

    assert prepared.loc[0, USER_ID_COL] == "u1"
    assert prepared.loc[0, "candidate_categories"] == ["Рестораны", "Аптеки"]
    assert prepared.loc[0, "user_candidate_category_count"] == 2.0
    assert prepared.loc[0, "user_has_known_candidates"] == 1.0


def test_build_feature_frame_creates_expected_engineered_columns() -> None:
    bundle = _build_test_bundle()
    user_frame = bundle.inference_users.loc[["u1"]].reset_index(drop=True)
    candidates = bundle.latest_offer_rows.reset_index(drop=True)

    feature_frame = build_feature_frame(candidates, user_frame, bundle.inference_context)

    expected_columns = {
        "offer_avg_check_prev_3m",
        "offer_cashback_ratio_prev_3m",
        "with_cb_share_prev_3m",
        "user_gmv_share_prev_3m",
        "offer_score_rank_pct",
        "user_history_known",
        "segment_history_known",
        "snapshot_recency_months",
    }
    assert expected_columns.issubset(set(feature_frame.columns))
    assert feature_frame["offer_avg_check_prev_3m"].notna().all()
    assert feature_frame["user_history_known"].max() == 1.0


def test_internal_training_frame_uses_only_past_months_for_history() -> None:
    raw_users = pd.DataFrame(
        [
            {
                USER_ID_COL: "u1",
                MONTH_COL: "2027-04-01",
                "soc_dem___gender_cd": "g1",
                "soc_dem___age_bucket": "25-34",
                "loyalty_cashback_category_nm_arr": "['Рестораны']",
            },
            {
                USER_ID_COL: "u1",
                MONTH_COL: "2027-05-01",
                "soc_dem___gender_cd": "g1",
                "soc_dem___age_bucket": "25-34",
                "loyalty_cashback_category_nm_arr": "['Рестораны']",
            },
        ]
    )
    users = prepare_users(raw_users)
    offers = pd.DataFrame(
        [
            {
                USER_ID_COL: "u1",
                MONTH_COL: "2027-04-01",
                CATEGORY_COL: "Рестораны",
                "date_first_trnx_prev_3m": "2027-03-01",
                "gmv_prev_3m": 100.0,
                "num_trnx_prev_3m": 1.0,
                "hcash_cashback_prev_3m": 5.0,
                "gmv_with_cb_prev_3m": 80.0,
                "offer_score": 0.2,
                "active_flg": 0.0,
                "gmv": 50.0,
                "cashback": 5.0,
            },
            {
                USER_ID_COL: "u1",
                MONTH_COL: "2027-05-01",
                CATEGORY_COL: "Рестораны",
                "date_first_trnx_prev_3m": "2027-04-01",
                "gmv_prev_3m": 120.0,
                "num_trnx_prev_3m": 1.0,
                "hcash_cashback_prev_3m": 6.0,
                "gmv_with_cb_prev_3m": 90.0,
                "offer_score": 0.8,
                "active_flg": 1.0,
                "gmv": 70.0,
                "cashback": 7.0,
            },
        ]
    )
    offers[MONTH_COL] = pd.to_datetime(offers[MONTH_COL])

    training_frame, latest_month = pipeline._build_internal_training_frame(offers, users)

    assert str(latest_month.date()) == "2027-05-01"
    assert len(training_frame) == 1
    assert float(training_frame.iloc[0]["history_category_activation_rate"]) == 0.0
    assert float(training_frame.iloc[0]["user_category_history_activation_rate"]) == 0.0


def test_resolve_categories_maps_dirty_labels_and_backfills_to_default_top_n() -> None:
    bundle = _build_test_bundle()
    user_row = bundle.inference_users.loc["u1"]

    resolved = _resolve_categories(
        bundle,
        user_row,
        explicit_categories=["Пятерочка cashback", "Tanuki special", "Unknown merchant"],
        top_n=3,
    )

    assert len(resolved) >= 3
    assert "Супермаркеты" in resolved
    assert "Рестораны" in resolved


def test_predict_returns_extended_category_contract(monkeypatch) -> None:
    bundle = _build_test_bundle()
    monkeypatch.setattr(pipeline, "get_bundle", lambda: bundle)

    result = predict(client_id="u1", categories=["Медицина", "Маркетплейсы", "Супермаркеты"])

    predictions = {item["category"]: item for item in result["predictions"]}
    assert predictions["Супермаркеты"]["category_status"] == "supported"
    assert predictions["Медицина"]["canonical_category"] == "Аптеки"
    assert predictions["Медицина"]["category_status"] == "mapped"
    assert predictions["Маркетплейсы"]["category_status"] == "novel"
    assert predictions["Маркетплейсы"]["canonical_category"] is None
    assert predictions["Супермаркеты"]["estimated_spend"] >= predictions["Супермаркеты"]["expected_spend"]
    assert result["category_metrics"]["requested_category_count"] == 3
    assert result["category_metrics"]["novel_count"] == 1


def test_predict_returns_conditional_spend_without_probability_weighting(monkeypatch) -> None:
    bundle = _build_test_bundle()
    monkeypatch.setattr(pipeline, "get_bundle", lambda: bundle)

    user_frame = pipeline._resolve_user_frame(bundle, client_id="u1")
    user_row = user_frame.iloc[0]
    categories = ["Супермаркеты", "Рестораны"]
    candidate_frame = pipeline._build_candidate_frame(bundle, user_row, categories)
    feature_frame = build_feature_frame(candidate_frame, user_frame, bundle.inference_context)
    aligned = pipeline._align_feature_frame(feature_frame, bundle)
    raw_spend_predictions = pipeline._inverse_log_predictions(
        bundle.regressor.predict(aligned[bundle.feature_columns])
    )
    conditional_spend = pipeline._blend_spend_estimate(
        feature_frame,
        raw_spend_predictions,
        spend_cap=bundle.spend_cap,
    )
    expected_by_category = {
        str(feature_frame.iloc[idx][CATEGORY_COL]): round(float(conditional_spend[idx]), 2)
        for idx in range(len(feature_frame))
    }

    result = predict(client_id="u1", categories=categories)

    predictions = {item["category"]: item for item in result["predictions"]}
    for category in categories:
        assert predictions[category]["estimated_spend"] == expected_by_category[category]
        assert predictions[category]["expected_spend"] == round(
            predictions[category]["score"] * predictions[category]["estimated_spend"],
            2,
        )


def test_predict_applies_top_n_after_scoring(monkeypatch) -> None:
    bundle = _build_test_bundle()
    monkeypatch.setattr(pipeline, "get_bundle", lambda: bundle)

    result = predict(
        client_id="u1",
        categories=["Медицина", "Маркетплейсы", "Супермаркеты"],
        top_n=2,
    )

    assert len(result["predictions"]) == 2
    assert result["category_metrics"]["requested_category_count"] == 3
    assert result["category_metrics"]["returned_category_count"] == 2
    assert "average_expected_spend" in result["category_metrics"]


def test_blend_spend_uses_user_history_for_sparse_categories() -> None:
    feature_frame = pd.DataFrame(
        [
            {
                "user_history_known": 1.0,
                "has_recent_category_history": 0.0,
                "gmv_prev_3m": np.nan,
                "user_category_mean_gmv_prev_3m": np.nan,
                "history_category_mean_gmv_prev_3m": 9000.0,
                "user_history_total_gmv_prev_3m": 24000.0,
                "user_history_offer_count": 4.0,
            }
        ]
    )

    result = pipeline._blend_spend_estimate(feature_frame, np.array([1800.0]), spend_cap=None)

    assert result.shape == (1,)
    assert float(result[0]) == 2090.0


def test_predict_without_categories_uses_known_user_categories(monkeypatch) -> None:
    bundle = _build_test_bundle()
    monkeypatch.setattr(pipeline, "get_bundle", lambda: bundle)

    result = predict(client_id="u1")

    assert result["predictions"]
    assert result["category_metrics"]["returned_category_count"] == len(result["predictions"])


def test_predict_uses_popular_fallback_when_bundle_is_unavailable(monkeypatch) -> None:
    monkeypatch.setattr(pipeline, "get_bundle", lambda: (_ for _ in ()).throw(RuntimeError("pickle is broken")))
    monkeypatch.setattr(pipeline, "load_known_user_ids_cached", lambda: frozenset({"u1"}))
    monkeypatch.setattr(
        pipeline,
        "read_model_metadata",
        lambda: {
            "popular_fallback": {
                "state": "ready",
                "source": "global_category_history",
                "generated_at_utc": "2026-03-16T00:00:00+00:00",
                "category_count": 2,
                "categories": [
                    {
                        "category": "Супермаркеты",
                        "popularity_score": 0.61,
                        "activation_rate": 0.55,
                        "offer_count": 120,
                        "average_gmv_prev_3m": 1800.0,
                    },
                    {
                        "category": "Рестораны",
                        "popularity_score": 0.52,
                        "activation_rate": 0.49,
                        "offer_count": 98,
                        "average_gmv_prev_3m": 1500.0,
                    },
                ],
            }
        },
    )

    result = predict(client_id="u1", categories=["Супермаркеты"], top_n=2)

    assert result["category_metrics"]["returned_category_count"] == 2
    assert result["predictions"][0]["category"] == "Супермаркеты"
    assert result["predictions"][0]["category_status"] == "fallback"
    assert "резервный режим" in " ".join(result["predictions"][0]["reasons"]).lower()


def test_predict_keeps_unknown_client_validation_in_reserve_mode(monkeypatch) -> None:
    monkeypatch.setattr(pipeline, "get_bundle", lambda: (_ for _ in ()).throw(RuntimeError("pickle is broken")))
    monkeypatch.setattr(pipeline, "load_known_user_ids_cached", lambda: frozenset({"u1"}))
    monkeypatch.setattr(
        pipeline,
        "read_model_metadata",
        lambda: {
            "popular_fallback": {
                "state": "ready",
                "source": "global_category_history",
                "generated_at_utc": "2026-03-16T00:00:00+00:00",
                "category_count": 1,
                "categories": [{"category": "Супермаркеты", "popularity_score": 0.61, "average_gmv_prev_3m": 1800.0}],
            }
        },
    )

    try:
        predict(client_id="missing-user", categories=["Супермаркеты"], top_n=1)
    except ValueError as exc:
        assert "Unknown client_id" in str(exc)
    else:
        raise AssertionError("Expected reserve mode to preserve unknown client validation")


def test_predict_uses_raw_offers_fallback_while_training_without_model(monkeypatch) -> None:
    monkeypatch.setattr(pipeline, "get_bundle", lambda: (_ for _ in ()).throw(RuntimeError("artifacts missing")))
    monkeypatch.setattr(pipeline, "read_model_metadata", lambda: {})
    monkeypatch.setattr(pipeline, "load_known_user_ids_cached", lambda: frozenset({"u1"}))
    monkeypatch.setattr(
        pipeline,
        "load_default_offers_cached",
        lambda: pd.DataFrame(
                [
                    {
                        USER_ID_COL: "u1",
                        MONTH_COL: pd.Timestamp("2027-04-01"),
                        CATEGORY_COL: "Супермаркеты",
                        "active_flg": 1.0,
                        "gmv_prev_3m": 1800.0,
                    },
                    {
                        USER_ID_COL: "u2",
                        MONTH_COL: pd.Timestamp("2027-05-01"),
                        CATEGORY_COL: "Рестораны",
                        "active_flg": 1.0,
                        "gmv_prev_3m": 1500.0,
                    },
                    {
                        USER_ID_COL: "u3",
                        MONTH_COL: pd.Timestamp("2027-05-01"),
                        CATEGORY_COL: "Супермаркеты",
                        "active_flg": 0.0,
                        "gmv_prev_3m": 900.0,
                    },
                ]
            ),
    )

    result = predict(client_id="u1", categories=["Супермаркеты"], top_n=2)

    assert result["category_metrics"]["returned_category_count"] == 2
    assert result["predictions"][0]["category"] == "Супермаркеты"
    assert any("резервный режим" in reason.lower() for reason in result["predictions"][0]["reasons"])
    assert any("raw_offers_history" in reason for reason in result["predictions"][0]["reasons"])


def test_get_status_exposes_registry_and_metric_fields(monkeypatch) -> None:
    monkeypatch.setattr(
        pipeline,
        "get_model_artifact_state",
        lambda: {
            "state": "ready",
            "expected_version": pipeline.MODEL_VERSION,
            "actual_version": pipeline.MODEL_VERSION,
        },
    )
    monkeypatch.setattr(
        pipeline,
        "read_model_metadata",
        lambda: {
            "version": "test-version",
            "spend_model_type": "FakeRegressor",
            "metric_source": "cb.csv_offline_split",
            "demo_data_source": "validate.csv",
            "trained_at_utc": "2026-01-01T00:00:00+00:00",
            "holdout_month": "2027-07-01",
            "supported_category_count": 4,
            "registry_category_count": 4,
            "validate_only_category_count": 2,
            "category_registry_metrics": {"supported_count": 2, "mapped_count": 1, "novel_count": 1, "fallback_count": 0},
            "validate_taxonomy_metrics": {"validate_category_count": 4, "supported_count": 2, "mapped_count": 1, "novel_count": 1, "fallback_count": 0, "average_embedding_similarity": 0.7},
            "similarity_metrics": {"average_similarity": 0.7, "strong_match_count": 2, "borderline_match_count": 1, "weak_match_count": 1, "hard_unknown_count": 0},
            "drift_metrics": {"state": "healthy", "latest_month": "2027-07-01", "baseline_month_count": 3, "category_js_divergence": 0.01, "offer_score_mean_delta": 0.02, "gmv_prev_3m_mean_delta": 10.0, "unseen_category_share": 0.0},
            "popular_fallback": {"state": "ready", "source": "global_category_history", "generated_at_utc": "2026-03-16T00:00:00+00:00", "category_count": 3, "categories": [{"category": "Супермаркеты"}]},
            "train_rows": 100,
            "validation_rows": 20,
            "test_rows": 10,
            "validation_classification": {"roc_auc": 0.88, "precision_at_3": 0.35, "recall_at_3": 0.42, "precision_at_5": 0.3, "recall_at_5": 0.5, "ndcg_at_5": 0.55},
            "dummy_validation_classification": {"roc_auc": 0.5, "precision_at_3": 0.2, "recall_at_3": 0.3, "precision_at_5": 0.18, "recall_at_5": 0.34, "ndcg_at_5": 0.3},
            "validation_regression": {"rmse": 110.0, "mae": 60.0, "r2": 0.22},
            "dummy_validation_regression": {"rmse": 130.0, "mae": 75.0, "r2": -0.1},
            "classification": {"roc_auc": 0.9, "precision_at_3": 0.4, "recall_at_3": 0.5, "precision_at_5": 0.36, "recall_at_5": 0.6, "ndcg_at_5": 0.6},
            "dummy_classification": {"roc_auc": 0.5, "precision_at_3": 0.2, "recall_at_3": 0.3, "precision_at_5": 0.18, "recall_at_5": 0.34, "ndcg_at_5": 0.3},
            "regression": {"rmse": 100.0, "mae": 50.0, "r2": 0.28},
            "dummy_regression": {"rmse": 120.0, "mae": 70.0, "r2": -0.08},
        },
    )
    monkeypatch.setattr(
        pipeline,
        "get_llm_resolver_status",
        lambda: {"enabled": False, "provider": "ollama", "endpoint": "http://127.0.0.1:11434", "model": "qwen2.5:1.5b", "available": False, "error": None},
    )

    status = get_status()

    assert status["models_loaded"] is True
    assert status["model_ready"] is True
    assert status["metric_source"] == "cb.csv_offline_split"
    assert status["demo_data_source"] == "validate.csv"
    assert status["supported_category_count"] == 4
    assert status["category_registry_metrics"] == {
        "supported_count": 2,
        "mapped_count": 1,
        "novel_count": 1,
        "fallback_count": 0,
    }
    assert status["validate_taxonomy_metrics"]["novel_count"] == 1
    assert status["classification_metrics"]["precision_at_3"] == 0.4
    assert status["classification_metrics"]["recall_at_5"] == 0.6
    assert status["classification_metrics"]["ndcg_at_5"] == 0.6
    assert status["regression_metrics"]["r2"] == 0.28
    assert status["similarity_metrics"]["weak_match_count"] >= 0
    assert status["drift_metrics"]["state"] in {"healthy", "watch", "alert"}
    assert status["popular_fallback_status"]["available"] is True


def test_get_status_uses_raw_popular_fallback_when_metadata_is_missing(monkeypatch) -> None:
    monkeypatch.setattr(
        pipeline,
        "get_model_artifact_state",
        lambda: {
            "state": "missing",
            "expected_version": pipeline.MODEL_VERSION,
            "actual_version": None,
        },
    )
    monkeypatch.setattr(pipeline, "read_model_metadata", lambda: {})
    monkeypatch.setattr(
        pipeline,
        "_get_popular_fallback_catalog",
        lambda metadata=None, bundle=None: {
            "state": "ready",
            "source": "raw_offers_history",
            "generated_at_utc": "2026-03-17T00:00:00+00:00",
            "category_count": 2,
            "categories": [{"category": "Супермаркеты"}, {"category": "Рестораны"}],
        },
    )
    monkeypatch.setattr(
        pipeline,
        "get_llm_resolver_status",
        lambda: {"enabled": False, "provider": "ollama", "endpoint": "http://127.0.0.1:11434", "model": "qwen2.5:1.5b", "available": False, "error": None},
    )

    status = get_status()

    assert status["model_ready"] is False
    assert status["popular_fallback_status"]["available"] is True
    assert status["popular_fallback_status"]["source"] == "raw_offers_history"
    assert status["popular_fallback_status"]["category_count"] == 2


def test_save_bundle_writes_provenance_and_drift_metadata(monkeypatch) -> None:
    bundle = _build_test_bundle()
    local_tmp = Path("tests") / "_tmp_bundle_metadata"
    local_tmp.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(pipeline, "MODEL_BUNDLE_PATH", local_tmp / "bundle.pkl")
    monkeypatch.setattr(pipeline, "MODEL_METADATA_PATH", local_tmp / "metadata.json")
    monkeypatch.setattr(
        pipeline,
        "load_default_offers_cached",
        lambda: pd.DataFrame(
            [
                {MONTH_COL: pd.Timestamp("2027-04-01"), CATEGORY_COL: "Рестораны", "offer_score": 0.3, "gmv_prev_3m": 100.0},
                {MONTH_COL: pd.Timestamp("2027-05-01"), CATEGORY_COL: "Супермаркеты", "offer_score": 0.4, "gmv_prev_3m": 120.0},
            ]
        ),
    )
    bundle.training_config = {"offline_split_strategy": "history_only_by_month_then_user_split"}
    bundle.data_sources = {"offers": {"path": "cb.csv", "exists": True}}

    pipeline.save_bundle(bundle)
    metadata = read_model_metadata()

    assert metadata is not None
    assert metadata["training_config"]["offline_split_strategy"] == "history_only_by_month_then_user_split"
    assert metadata["data_sources"]["offers"]["path"] == "cb.csv"
    assert metadata["drift_metrics"]["state"] in {"healthy", "watch", "alert"}


def test_load_or_train_bundle_requires_ready_artifacts(monkeypatch) -> None:
    captured: dict[str, object] = {}

    monkeypatch.setattr(
        pipeline,
        "get_model_artifact_state",
        lambda: {
            "state": "missing",
            "expected_version": pipeline.MODEL_VERSION,
            "actual_version": None,
        },
    )

    try:
        load_or_train_bundle(force_retrain=False)
    except RuntimeError as exc:
        assert "Trigger training explicitly" in str(exc)
    else:
        raise AssertionError("Expected RuntimeError when artifacts are missing")


def test_start_training_job_uses_quick_mode(monkeypatch) -> None:
    bundle = _build_test_bundle()
    captured: dict[str, object] = {}

    def _fake_train_and_save_models(**kwargs):
        captured.update(kwargs)
        return bundle

    class InlineThread:
        def __init__(self, target, kwargs, daemon, name):
            self._target = target
            self._kwargs = kwargs

        def start(self) -> None:
            self._target(**self._kwargs)

    monkeypatch.setattr(pipeline, "train_and_save_models", _fake_train_and_save_models)
    monkeypatch.setattr(pipeline.threading, "Thread", InlineThread)

    status = pipeline.start_training_job(quick=True)

    assert status["state"] == "succeeded"
    assert captured["classifier_iterations"] == pipeline.RUNTIME_QUICK_CLASSIFIER_ITERATIONS
    assert captured["regressor_iterations"] == pipeline.RUNTIME_QUICK_REGRESSOR_ITERATIONS
    assert captured["early_stopping_rounds"] == pipeline.RUNTIME_QUICK_EARLY_STOPPING_ROUNDS


def test_get_model_artifact_state_reports_ready(monkeypatch) -> None:
    local_tmp = Path("tests") / "_tmp_ready"
    local_tmp.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(pipeline, "MODEL_BUNDLE_PATH", local_tmp / "bundle.pkl")
    monkeypatch.setattr(pipeline, "MODEL_METADATA_PATH", local_tmp / "metadata.json")
    (local_tmp / "bundle.pkl").write_bytes(b"ok")
    (local_tmp / "metadata.json").write_text(
        '{"version":"' + pipeline.MODEL_VERSION + '"}',
        encoding="utf-8",
    )

    metadata = read_model_metadata()
    state = get_model_artifact_state()

    assert metadata is not None
    assert state["state"] == "ready"
    assert state["actual_version"] == pipeline.MODEL_VERSION


def test_get_model_artifact_state_reports_outdated(monkeypatch) -> None:
    local_tmp = Path("tests") / "_tmp_outdated"
    local_tmp.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(pipeline, "MODEL_BUNDLE_PATH", local_tmp / "bundle.pkl")
    monkeypatch.setattr(pipeline, "MODEL_METADATA_PATH", local_tmp / "metadata.json")
    (local_tmp / "bundle.pkl").write_bytes(b"ok")
    (local_tmp / "metadata.json").write_text(
        '{"version":"old-version"}',
        encoding="utf-8",
    )

    state = get_model_artifact_state()

    assert state["state"] == "outdated"
    assert state["actual_version"] == "old-version"
