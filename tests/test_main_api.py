from __future__ import annotations

from fastapi.testclient import TestClient

import main


client = TestClient(main.app)


def test_ping_endpoint_returns_pong() -> None:
    response = client.get("/ping")

    assert response.status_code == 200
    assert response.json() == {"message": "pong"}


def test_ensure_model_bundle_loads_bundle_when_artifacts_are_ready(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        main,
        "get_model_artifact_state",
        lambda: {
            "state": "ready",
            "expected_version": "2.7.0-v3",
            "actual_version": "2.7.0-v3",
        },
    )
    main.ensure_model_bundle()

    captured = capsys.readouterr()
    assert "Model artifacts ready." in captured.out


def test_status_endpoint_uses_service_status(monkeypatch) -> None:
    monkeypatch.setattr(
        main,
        "get_status",
        lambda: {
            "models_loaded": True,
            "model_ready": True,
            "model_artifact_state": "ready",
            "model_load_error": None,
            "model_bundle_path": "/tmp/model_bundle.pkl",
            "version": "2.7.0-v3",
            "spend_model_type": "Pipeline",
            "trained_at_utc": "2026-03-15T00:00:00+00:00",
            "holdout_month": "2027-07-01",
            "supported_category_count": 21,
            "registry_category_count": 59,
            "validate_only_category_count": 38,
            "category_registry_metrics": {"supported_count": 21, "mapped_count": 9, "novel_count": 6, "fallback_count": 23},
            "validate_taxonomy_metrics": {
                "validate_category_count": 59,
                "supported_count": 21,
                "mapped_count": 9,
                "novel_count": 6,
                "fallback_count": 23,
                "average_embedding_similarity": 0.318,
            },
            "similarity_metrics": {"average_similarity": 0.318, "strong_match_count": 20, "borderline_match_count": 10, "weak_match_count": 29, "hard_unknown_count": 2},
            "drift_metrics": {"state": "watch", "latest_month": "2027-07-01", "category_js_divergence": 0.11, "offer_score_mean_delta": 0.04, "gmv_prev_3m_mean_delta": 12.0, "unseen_category_share": 0.01, "baseline_month_count": 6},
            "llm_resolver_status": {"enabled": False, "provider": "ollama", "endpoint": "http://127.0.0.1:11434", "model": "qwen2.5:1.5b", "available": False, "error": None},
            "training_status": {"state": "idle", "job_id": None, "started_at_utc": None, "finished_at_utc": None, "last_success_at_utc": None, "last_error": None},
            "train_rows": 100,
            "validation_rows": 20,
            "test_rows": 10,
            "validation_classification_metrics": {"roc_auc": 0.86, "precision_at_3": 0.31, "recall_at_3": 0.4, "precision_at_5": 0.28, "recall_at_5": 0.5, "ndcg_at_5": 0.45},
            "dummy_validation_classification_metrics": {"roc_auc": 0.5, "precision_at_3": 0.2, "recall_at_3": 0.3, "precision_at_5": 0.18, "recall_at_5": 0.35, "ndcg_at_5": 0.2},
            "validation_regression_metrics": {"rmse": 102.0, "mae": 52.0, "r2": 0.22},
            "dummy_validation_regression_metrics": {"rmse": 122.0, "mae": 72.0, "r2": -0.05},
            "classification_metrics": {"roc_auc": 0.9, "precision_at_3": 0.4, "recall_at_3": 0.48, "precision_at_5": 0.35, "recall_at_5": 0.58, "ndcg_at_5": 0.5},
            "dummy_classification_metrics": {"roc_auc": 0.5, "precision_at_3": 0.2, "recall_at_3": 0.3, "precision_at_5": 0.18, "recall_at_5": 0.33, "ndcg_at_5": 0.2},
            "regression_metrics": {"rmse": 100.0, "mae": 50.0, "r2": 0.28},
            "dummy_regression_metrics": {"rmse": 120.0, "mae": 70.0, "r2": -0.08},
        },
    )

    response = client.get("/status")

    assert response.status_code == 200
    body = response.json()
    assert body["models_loaded"] is True
    assert body["model_ready"] is True
    assert body["version"] == "2.7.0-v3"
    assert body["category_registry_metrics"]["novel_count"] == 6
    assert body["training_status"]["state"] == "idle"


def test_predict_endpoint_returns_expected_contract(monkeypatch) -> None:
    monkeypatch.setattr(
        main,
        "predict",
        lambda client_id, categories, top_n=None: {
            "predictions": [
                {
                    "category": "Медицина",
                    "canonical_category": "Аптеки",
                    "category_status": "mapped",
                    "mapping_source": "alias",
                    "mapping_confidence": 1.0,
                    "score": 0.41,
                    "estimated_spend": 220.0,
                    "expected_spend": 90.2,
                    "reasons": ["mapped"],
                },
                {
                    "category": "Маркетплейсы",
                    "canonical_category": None,
                    "category_status": "fallback",
                    "mapping_source": "fallback",
                    "mapping_confidence": 0.0,
                    "score": 0.18,
                    "estimated_spend": 540.0,
                    "expected_spend": 97.2,
                    "reasons": ["fallback"],
                },
            ],
            "category_metrics": {
                "requested_category_count": 3,
                "returned_category_count": 2,
                "supported_count": 0,
                "mapped_count": 1,
                "novel_count": 0,
                "fallback_count": 1,
                "average_score": 0.295,
                "average_estimated_spend": 380.0,
                "average_expected_spend": 93.7,
            },
        },
    )

    response = client.post(
        "/predict",
        json={
            "client_id": "31471",
            "top_n": 2,
            "categories": ["Медицина", "Маркетплейсы"],
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["predictions"][0]["category_status"] == "mapped"
    assert body["predictions"][1]["category_status"] == "fallback"
    assert "expected_spend" in body["predictions"][0]
    assert body["category_metrics"]["returned_category_count"] == 2
    assert body["category_metrics"]["fallback_count"] == 1


def test_predict_endpoint_returns_422_for_unknown_client(monkeypatch) -> None:
    def _raise(*, client_id, categories, top_n=None):
        raise ValueError(f"Unknown client_id={client_id!r}")

    monkeypatch.setattr(main, "predict", _raise)

    response = client.post("/predict", json={"client_id": "missing-user", "categories": ["Супермаркеты"]})

    assert response.status_code == 422
    assert "Unknown client_id" in response.json()["detail"]


def test_lifespan_warms_reserve_mode_when_model_is_missing(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        main,
        "get_model_artifact_state",
        lambda: {
            "state": "missing",
            "expected_version": "2.7.0-v3",
            "actual_version": None,
        },
    )
    monkeypatch.setattr(
        main,
        "warm_reserve_mode_caches",
        lambda: {"popular_fallback_ready": True, "known_user_count": 123},
    )

    with TestClient(main.app):
        pass

    captured = capsys.readouterr()
    assert "Reserve mode warmup finished. popular_fallback=ready, known_user_count=123" in captured.out


def test_train_endpoint_returns_started_job(monkeypatch) -> None:
    monkeypatch.setattr(main, "_read_train_password", lambda: None)
    monkeypatch.setattr(
        main,
        "start_training_job",
        lambda **_: {
            "state": "queued",
            "job_id": "job-1",
            "started_at_utc": None,
            "finished_at_utc": None,
            "last_success_at_utc": None,
            "last_error": None,
        },
    )

    response = client.post("/train", json={"quick": True})

    assert response.status_code == 202
    assert response.json()["state"] == "queued"
    assert response.json()["job_id"] == "job-1"


def test_train_endpoint_returns_403_when_password_is_wrong(monkeypatch) -> None:
    monkeypatch.setattr(main, "_read_train_password", lambda: "secret")

    response = client.post("/train", json={"quick": True, "password": "wrong"})

    assert response.status_code == 403
    assert "Training endpoint is protected" in response.json()["detail"]
