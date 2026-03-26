from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import optuna
from catboost import CatBoostClassifier
import numpy as np

import pipeline


def _build_search_data(
    *,
    random_state: int,
    max_train_rows: int | None,
    max_validation_rows: int | None,
) -> dict[str, Any]:
    print("Loading offers data once for Optuna study...")
    offers = pipeline.load_offers()
    print(f"Offers loaded: {len(offers)} rows")

    print("Loading user profiles once for Optuna study...")
    users = pipeline.load_users()
    print(f"User snapshots loaded: {len(users)} rows")

    print("Loading external validation events once for Optuna study...")
    validate_events = pipeline.load_validate_events()
    print(f"Validation events loaded: {len(validate_events)} rows")

    candidate_frame, holdout_month = pipeline._build_external_validation_frame(offers, users, validate_events)
    train_frame, validation_frame, test_frame = pipeline._split_users_for_train_validation_test(
        candidate_frame,
        random_state=random_state,
    )
    if max_train_rows is not None and len(train_frame) > max_train_rows:
        train_frame = train_frame.sample(max_train_rows, random_state=random_state)
    if max_validation_rows is not None and len(validation_frame) > max_validation_rows:
        validation_frame = validation_frame.sample(max_validation_rows, random_state=random_state)

    feature_columns, categorical_features, numeric_fill_values, train_frame, validation_frame = pipeline._prepare_model_matrices(
        train_frame,
        validation_frame,
    )
    numeric_columns = [column for column in feature_columns if column not in categorical_features]
    test_frame = pipeline._apply_feature_schema(test_frame.copy(), categorical_features, numeric_columns, numeric_fill_values)

    regression_train = train_frame.loc[train_frame["validate_target"] == 1].copy()
    regression_validation = validation_frame.loc[validation_frame["validate_target"] == 1].copy()
    regression_test = test_frame.loc[test_frame["validate_target"] == 1].copy()
    if regression_train.empty or regression_validation.empty or regression_test.empty:
        raise ValueError("Regression training requires positive rows in train, validation and test splits")

    spend_cap = float(regression_train[pipeline.EXTERNAL_GMV_TARGET].quantile(0.99))
    dummy_constant_score = float(train_frame["validate_target"].mean())
    dummy_regression_value = float(train_frame[pipeline.EXTERNAL_GMV_TARGET].mean())

    print(f"Prepared holdout month: {holdout_month.date()}")
    print(f"Train rows: {len(train_frame)}, validation rows: {len(validation_frame)}, test rows: {len(test_frame)}")
    print(f"Feature columns: {len(feature_columns)}")

    return {
        "holdout_month": str(holdout_month.date()),
        "feature_columns": feature_columns,
        "categorical_features": categorical_features,
        "train_frame": train_frame,
        "validation_frame": validation_frame,
        "test_frame": test_frame,
        "regression_train": regression_train,
        "spend_cap": spend_cap,
        "dummy_constant_score": dummy_constant_score,
        "dummy_regression_value": dummy_regression_value,
    }


def _evaluate_trial(
    trial: optuna.Trial,
    data: dict[str, Any],
    *,
    random_state: int,
    quick: bool,
) -> float:
    if quick:
        classifier_iterations = trial.suggest_int("classifier_iterations", 80, 300, step=20)
        regressor_iterations = trial.suggest_int("regressor_iterations", 80, 300, step=20)
        early_stopping_rounds = trial.suggest_int("early_stopping_rounds", 20, 50, step=10)
    else:
        classifier_iterations = trial.suggest_int("classifier_iterations", 200, 1400, step=50)
        regressor_iterations = trial.suggest_int("regressor_iterations", 200, 1400, step=50)
        early_stopping_rounds = trial.suggest_int("early_stopping_rounds", 30, 120, step=10)

    params = {
        "classifier_iterations": classifier_iterations,
        "classifier_depth": trial.suggest_int("classifier_depth", 4, 9),
        "classifier_learning_rate": trial.suggest_float("classifier_learning_rate", 0.01, 0.10, log=True),
        "classifier_l2_leaf_reg": trial.suggest_float("classifier_l2_leaf_reg", 2.0, 25.0, log=True),
        "classifier_random_strength": trial.suggest_float("classifier_random_strength", 0.1, 4.0, log=True),
        "classifier_subsample": trial.suggest_float("classifier_subsample", 0.6, 0.95),
        "classifier_rsm": trial.suggest_float("classifier_rsm", 0.6, 0.95),
        "regressor_iterations": regressor_iterations,
        "regressor_depth": trial.suggest_int("regressor_depth", 4, 8),
        "regressor_learning_rate": trial.suggest_float("regressor_learning_rate", 0.02, 0.10, log=True),
        "regressor_l2_leaf_reg": trial.suggest_float("regressor_l2_leaf_reg", 2.0, 20.0, log=True),
        "regressor_random_strength": trial.suggest_float("regressor_random_strength", 0.1, 3.0, log=True),
        "regressor_subsample": trial.suggest_float("regressor_subsample", 0.6, 0.95),
        "regressor_rsm": trial.suggest_float("regressor_rsm", 0.6, 0.95),
        "early_stopping_rounds": early_stopping_rounds,
    }

    classifier = CatBoostClassifier(
        iterations=params["classifier_iterations"],
        depth=params["classifier_depth"],
        learning_rate=params["classifier_learning_rate"],
        loss_function="Logloss",
        eval_metric="AUC",
        auto_class_weights="Balanced",
        random_seed=random_state,
        l2_leaf_reg=params["classifier_l2_leaf_reg"],
        random_strength=params["classifier_random_strength"],
        bootstrap_type="Bernoulli",
        subsample=params["classifier_subsample"],
        rsm=params["classifier_rsm"],
        od_type="Iter",
        verbose=False,
        allow_writing_files=False,
    )
    classifier.fit(
        data["train_frame"][data["feature_columns"]],
        data["train_frame"]["validate_target"].astype(int),
        cat_features=data["categorical_features"],
        eval_set=(
            data["validation_frame"][data["feature_columns"]],
            data["validation_frame"]["validate_target"].astype(int),
        ),
        use_best_model=True,
        early_stopping_rounds=params["early_stopping_rounds"],
    )

    regressor = pipeline._build_spend_regressor(
        iterations=params["regressor_iterations"],
        depth=params["regressor_depth"],
        learning_rate=params["regressor_learning_rate"],
        l2_leaf_reg=params["regressor_l2_leaf_reg"],
        random_strength=params["regressor_random_strength"],
        subsample=params["regressor_subsample"],
        rsm=params["regressor_rsm"],
        random_state=random_state,
    )
    regressor.fit(
        data["regression_train"][data["feature_columns"]],
        np.log1p(data["regression_train"][pipeline.EXTERNAL_GMV_TARGET].astype(float)),
        cat_features=data["categorical_features"],
        eval_set=(
            data["validation_frame"].loc[data["validation_frame"]["validate_target"] == 1, data["feature_columns"]],
            np.log1p(
                data["validation_frame"]
                .loc[data["validation_frame"]["validate_target"] == 1, pipeline.EXTERNAL_GMV_TARGET]
                .astype(float)
            ),
        ),
        use_best_model=True,
        early_stopping_rounds=params["early_stopping_rounds"],
    )

    validation_scores = classifier.predict_proba(data["validation_frame"][data["feature_columns"]])[:, 1]
    raw_validation_spend = pipeline._inverse_log_predictions(regressor.predict(data["validation_frame"][data["feature_columns"]]))
    conditional_validation_spend = pipeline._blend_spend_estimate(
        data["validation_frame"],
        raw_validation_spend,
        spend_cap=data["spend_cap"],
    )
    validation_expected_spend = validation_scores * conditional_validation_spend

    validation_classification_metrics, validation_regression_metrics, _, _ = pipeline._evaluate_model_outputs(
        data["validation_frame"],
        validation_scores,
        validation_expected_spend,
        dummy_constant_score=data["dummy_constant_score"],
        dummy_regression_value=data["dummy_regression_value"],
    )

    objective = (
        validation_classification_metrics.roc_auc
        + 0.20 * validation_classification_metrics.precision_at_3
        + 0.10 * validation_classification_metrics.ndcg_at_5
        - 0.00001 * validation_regression_metrics.mae
    )

    trial.set_user_attr("validation_roc_auc", validation_classification_metrics.roc_auc)
    trial.set_user_attr("validation_precision_at_3", validation_classification_metrics.precision_at_3)
    trial.set_user_attr("validation_ndcg_at_5", validation_classification_metrics.ndcg_at_5)
    trial.set_user_attr("validation_rmse", validation_regression_metrics.rmse)
    trial.set_user_attr("validation_mae", validation_regression_metrics.mae)
    trial.set_user_attr("objective", objective)
    return objective


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Optuna hyperparameter search for the cashback ranking models.")
    parser.add_argument("--n-trials", type=int, default=25, help="Number of Optuna trials.")
    parser.add_argument("--timeout", type=int, default=None, help="Optional Optuna timeout in seconds.")
    parser.add_argument("--study-name", type=str, default="cashback-optuna", help="Optuna study name.")
    parser.add_argument("--storage", type=str, default=None, help="Optional Optuna storage URL, e.g. sqlite:///optuna.db.")
    parser.add_argument("--random-state", type=int, default=42, help="Random state for split and model reproducibility.")
    parser.add_argument("--max-train-rows", type=int, default=None, help="Optional cap for train rows.")
    parser.add_argument("--max-validation-rows", type=int, default=None, help="Optional cap for validation rows.")
    parser.add_argument("--quick", action="store_true", help="Use a lighter search space with lower iteration ranges.")
    parser.add_argument("--retrain-best", action="store_true", help="Retrain and save the final bundle with best Optuna params.")
    parser.add_argument(
        "--output-json",
        type=str,
        default="optuna_best_params.json",
        help="Where to save best params and metrics summary.",
    )
    args = parser.parse_args()

    data = _build_search_data(
        random_state=args.random_state,
        max_train_rows=args.max_train_rows,
        max_validation_rows=args.max_validation_rows,
    )

    study = optuna.create_study(
        study_name=args.study_name,
        storage=args.storage,
        load_if_exists=bool(args.storage),
        direction="maximize",
    )
    study.optimize(
        lambda trial: _evaluate_trial(
            trial,
            data,
            random_state=args.random_state,
            quick=args.quick,
        ),
        n_trials=args.n_trials,
        timeout=args.timeout,
    )

    best_trial = study.best_trial
    best_payload = {
        "study_name": study.study_name,
        "holdout_month": data["holdout_month"],
        "best_value": best_trial.value,
        "best_params": best_trial.params,
        "best_metrics": best_trial.user_attrs,
        "n_trials": len(study.trials),
    }
    output_path = Path(args.output_json)
    output_path.write_text(json.dumps(best_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 80)
    print("Optuna search completed")
    print(json.dumps(best_payload, ensure_ascii=False, indent=2))
    print(f"Best params saved to: {output_path}")

    if args.retrain_best:
        print("Retraining final bundle with best Optuna params...")
        bundle = pipeline.train_and_save_models(
            random_state=args.random_state,
            classifier_iterations=int(best_trial.params["classifier_iterations"]),
            classifier_depth=int(best_trial.params["classifier_depth"]),
            classifier_learning_rate=float(best_trial.params["classifier_learning_rate"]),
            classifier_l2_leaf_reg=float(best_trial.params["classifier_l2_leaf_reg"]),
            classifier_random_strength=float(best_trial.params["classifier_random_strength"]),
            classifier_subsample=float(best_trial.params["classifier_subsample"]),
            classifier_rsm=float(best_trial.params["classifier_rsm"]),
            regressor_iterations=int(best_trial.params["regressor_iterations"]),
            regressor_depth=int(best_trial.params["regressor_depth"]),
            regressor_learning_rate=float(best_trial.params["regressor_learning_rate"]),
            regressor_l2_leaf_reg=float(best_trial.params["regressor_l2_leaf_reg"]),
            regressor_random_strength=float(best_trial.params["regressor_random_strength"]),
            regressor_subsample=float(best_trial.params["regressor_subsample"]),
            regressor_rsm=float(best_trial.params["regressor_rsm"]),
            early_stopping_rounds=int(best_trial.params["early_stopping_rounds"]),
            max_train_rows=args.max_train_rows,
            max_validation_rows=args.max_validation_rows,
            save_artifacts=True,
        )
        print(f"Saved bundle version: {bundle.metadata.version}")


if __name__ == "__main__":
    main()
