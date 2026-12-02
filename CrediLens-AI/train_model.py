"""Train and save the CrediLens AI model.

Usage
-----
    python train_model.py                                  # synthetic demo data
    python train_model.py --data my_loans.csv              # your CSV (target column: default)
    python train_model.py --data my.csv --target status --positive bad
"""
import argparse
import sys

from src import config, data_loader, evaluation, prediction
from src.model_training import train_and_evaluate


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the CrediLens AI credit risk model.")
    parser.add_argument("--data", help="Path to a CSV file. Omit to use the synthetic demo dataset.")
    parser.add_argument("--target", default=config.TARGET_COL, help="Target column name (default: default)")
    parser.add_argument("--positive", default=None, help="Target value meaning default / high risk")
    parser.add_argument("--rows", type=int, default=config.DEMO_ROWS, help="Rows for the synthetic dataset")
    args = parser.parse_args()

    if args.data:
        try:
            raw = data_loader.read_uploaded_csv(args.data)
        except (ValueError, OSError) as exc:
            print(f"Error: {exc}")
            return 1
        report = data_loader.validate_dataset(raw, args.target, args.positive)
        for w in report.warnings:
            print(f"Warning: {w}")
        if not report.ok:
            for e in report.errors:
                print(f"Error: {e}")
            return 1
        df = report.cleaned
        info = {
            "name": f"Dataset: {args.data}", "source": "User-provided CSV", "is_synthetic": False,
            "license": "Provided by the user", "target": args.target,
            "target_meaning": f"{config.TARGET_COL} = 1 when '{report.info['positive_label']}' in '{args.target}'",
        }
    else:
        df = data_loader.generate_synthetic_dataset(args.rows)
        info = data_loader.SYNTHETIC_INFO

    print(f"Training on {len(df):,} rows ...")
    bundle = train_and_evaluate(df, info)

    print("\nModel comparison (cross-validated ROC-AUC on the training split):")
    for c in bundle["comparison"]:
        print(f"  {c['model']:<22} {c['cv_auc_mean']:.3f} (+/- {c['cv_auc_std']:.3f})")
    print(f"\nSelected: {bundle['model_name']}\n  {bundle['selection_reason']}")

    m = evaluation.classification_metrics(
        bundle["y_test"], bundle["test_probs"][bundle["model_name"]], config.DEFAULT_HIGH_THRESHOLD
    )
    print(f"\nHeld-out test metrics at threshold {m['threshold']:.2f}:")
    for k in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        print(f"  {k:<10} {m[k]:.3f}")

    if prediction.save_bundle(bundle):
        print(f"\nSaved model to {config.MODEL_PATH}")
    else:
        print("\nCould not save the model (folder not writable).")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
