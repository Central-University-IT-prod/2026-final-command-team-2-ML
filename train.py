from __future__ import annotations

import argparse

from pipeline import train_and_save_models


def _print_bundle_summary(bundle) -> None:
    registry = bundle.category_registry
    registry_counts = registry["category_status"].value_counts().to_dict() if not registry.empty else {}
    validate_registry = registry.loc[registry["validate_event_count"] > 0].copy() if not registry.empty else registry
    validate_counts = validate_registry["category_status"].value_counts().to_dict() if not validate_registry.empty else {}
    classifier_type = type(bundle.classifier).__name__
    regressor_type = type(bundle.regressor).__name__

    def _format_metrics(label: str, classification, regression) -> str:
        return (
            f"{label:<17}"
            f"ROC-AUC={classification.roc_auc:.6f} | "
            f"Precision@3={classification.precision_at_3:.6f} | "
            f"Recall@3={classification.recall_at_3:.6f} | "
            f"Precision@5={classification.precision_at_5:.6f} | "
            f"Recall@5={classification.recall_at_5:.6f} | "
            f"NDCG@5={classification.ndcg_at_5:.6f} | "
            f"RMSE={regression.rmse:.6f} | "
            f"MAE={regression.mae:.6f} | "
            f"R2={regression.r2:.6f}"
        )

    print("Training completed")
    print(f"Model version: {bundle.metadata.version}")
    print(f"Model types: classifier={classifier_type}, regressor={regressor_type}")
    print(f"Demo month: {bundle.metadata.holdout_month}")
    print(f"Trained at UTC: {bundle.metadata.trained_at_utc}")
    print(f"Rows: train={bundle.metadata.train_rows}, validation={bundle.metadata.validation_rows}, test={bundle.metadata.test_rows}")
    print(f"Supported model categories: {len(bundle.all_categories)}")
    print(f"Extended category registry size: {len(bundle.category_registry)}")
    print(f"Registry status counts: {registry_counts}")
    print(f"Demo taxonomy status counts: {validate_counts}")
    print("=" * 80)
    print("Primary metrics")
    print(_format_metrics("Validation", bundle.metadata.validation_classification, bundle.metadata.validation_regression))
    print(_format_metrics("Test", bundle.metadata.classification, bundle.metadata.regression))
    print("-" * 80)
    print("Dummy baseline")
    print(_format_metrics("Validation dummy", bundle.metadata.dummy_validation_classification, bundle.metadata.dummy_validation_regression))
    print(_format_metrics("Test dummy", bundle.metadata.dummy_classification, bundle.metadata.dummy_regression))
    print("=" * 80)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the cashback recommendation models.")
    parser.add_argument(
        "--classifier-iterations",
        type=int,
        default=None,
        help="Override CatBoost classifier iterations.",
    )
    parser.add_argument(
        "--regressor-iterations",
        type=int,
        default=None,
        help="Override CatBoost regressor iterations.",
    )
    parser.add_argument(
        "--early-stopping-rounds",
        type=int,
        default=100,
        help="Early stopping rounds for classifier training.",
    )
    parser.add_argument(
        "--max-train-rows",
        type=int,
        default=None,
        help="Optional cap for train rows to run a lighter smoke training.",
    )
    parser.add_argument(
        "--max-validation-rows",
        type=int,
        default=None,
        help="Optional cap for validation rows to run a lighter smoke training.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a lightweight smoke training preset with fewer iterations but the same dataset split.",
    )
    args = parser.parse_args()

    classifier_iterations = args.classifier_iterations
    regressor_iterations = args.regressor_iterations
    early_stopping_rounds = args.early_stopping_rounds

    if args.quick:
        classifier_iterations = classifier_iterations or 150
        regressor_iterations = regressor_iterations or 150
        early_stopping_rounds = min(early_stopping_rounds, 30)

    bundle = train_and_save_models(
        classifier_iterations=classifier_iterations,
        regressor_iterations=regressor_iterations,
        early_stopping_rounds=early_stopping_rounds,
        max_train_rows=args.max_train_rows,
        max_validation_rows=args.max_validation_rows,
    )
    _print_bundle_summary(bundle)


if __name__ == "__main__":
    main()
