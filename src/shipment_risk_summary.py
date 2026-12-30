"""Create a concise late-delivery risk report from a prediction CSV file.

Expected columns:
    shipment_id, late_delivery_probability

Example:
    python src/shipment_risk_summary.py predictions.csv --threshold 0.65
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def load_probabilities(csv_path: Path) -> list[tuple[str, float]]:
    """Read shipment IDs and risk probabilities from a CSV file."""
    with csv_path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        required_columns = {"shipment_id", "late_delivery_probability"}

        if reader.fieldnames is None or not required_columns.issubset(reader.fieldnames):
            raise ValueError(
                "CSV must contain 'shipment_id' and 'late_delivery_probability' columns."
            )

        rows: list[tuple[str, float]] = []
        for row_number, row in enumerate(reader, start=2):
            try:
                probability = float(row["late_delivery_probability"])
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid probability on row {row_number}.") from error

            if not 0 <= probability <= 1:
                raise ValueError(f"Probability on row {row_number} must be between 0 and 1.")

            rows.append((row["shipment_id"], probability))

    if not rows:
        raise ValueError("CSV has no prediction rows.")
    return rows


def print_report(predictions: list[tuple[str, float]], threshold: float, top_n: int) -> None:
    """Print portfolio-level risk information and highest-risk shipments."""
    high_risk = [(shipment_id, risk) for shipment_id, risk in predictions if risk >= threshold]
    average_risk = sum(risk for _, risk in predictions) / len(predictions)
    sorted_predictions = sorted(predictions, key=lambda item: item[1], reverse=True)

    print("Shipment late-delivery risk report")
    print("-" * 35)
    print(f"Shipments analyzed: {len(predictions)}")
    print(f"Average late-delivery probability: {average_risk:.1%}")
    print(f"High-risk threshold: {threshold:.0%}")
    print(f"High-risk shipments: {len(high_risk)} ({len(high_risk) / len(predictions):.1%})")
    print("\nHighest-risk shipments:")
    for shipment_id, risk in sorted_predictions[:top_n]:
        print(f"  {shipment_id}: {risk:.1%}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize shipment late-delivery predictions.")
    parser.add_argument("csv_file", type=Path, help="CSV containing model predictions")
    parser.add_argument("--threshold", type=float, default=0.65, help="Risk threshold (default: 0.65)")
    parser.add_argument("--top", type=int, default=5, help="Number of high-risk shipments to display")
    args = parser.parse_args()

    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1.")
    if args.top < 1:
        parser.error("--top must be at least 1.")

    print_report(load_probabilities(args.csv_file), args.threshold, args.top)


if __name__ == "__main__":
    main()
