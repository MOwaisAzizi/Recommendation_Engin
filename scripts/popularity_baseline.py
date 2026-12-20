"""Build and evaluate a popularity baseline on the shared temporal split."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from content_based.evaluation import (
    chronological_split,
    evaluate_rankings,
    relevant_items_by_user,
)


INTERACTIONS_PATH = PROJECT_ROOT / "data" / "processed" / "user_restaurant_interactions.csv"
OUTPUT_DIRECTORY = PROJECT_ROOT / "data" / "processed"
POPULARITY_RANKING_OUTPUT_PATH = OUTPUT_DIRECTORY / "restaurant_popularity_baseline.csv"
USER_RECOMMENDATIONS_OUTPUT_PATH = OUTPUT_DIRECTORY / "restaurant_recommendations_baseline.csv"
METRICS_OUTPUT_PATH = OUTPUT_DIRECTORY / "popularity_baseline_metrics.json"
K = 5


def load_interactions() -> pd.DataFrame:
    """Load the exact interaction table used by the two-tower model."""
    interactions = pd.read_csv(INTERACTIONS_PATH)
    interactions["last_order_at"] = pd.to_datetime(
        interactions["last_order_at"], utc=True, errors="coerce"
    )
    return interactions.dropna(
        subset=["user_id", "restaurant_id", "last_order_at"]
    ).copy()


def build_rankings(
    train: pd.DataFrame, relevant: dict[str, set[str]]
) -> tuple[pd.DataFrame, dict[str, list[str]], pd.DataFrame]:
    """Rank train-period restaurants by popularity and exclude seen items."""
    popularity = (
        train.groupby("restaurant_id")
        .agg(
            completed_orders=("completed_order_count", "sum"),
            unique_users=("user_id", "nunique"),
        )
        .reset_index()
        .sort_values(
            ["completed_orders", "unique_users", "restaurant_id"],
            ascending=[False, False, True],
        )
        .reset_index(drop=True)
    )
    order_counts = popularity.set_index("restaurant_id")["completed_orders"]
    ordered_ids = popularity["restaurant_id"].tolist()
    seen = train.groupby("user_id")["restaurant_id"].agg(set).to_dict()
    rankings: dict[str, list[str]] = {}
    rows: list[dict[str, object]] = []

    for user_id in relevant:
        recommendations = [
            item for item in ordered_ids if item not in seen.get(user_id, set())
        ][:K]
        rankings[user_id] = recommendations
        rows.extend(
            {
                "user_id": user_id,
                "rank": rank,
                "restaurant_id": item,
                "training_completed_orders": int(order_counts[item]),
            }
            for rank, item in enumerate(recommendations, start=1)
        )

    return popularity, rankings, pd.DataFrame(rows)


def main() -> None:
    interactions = load_interactions()
    train, test = chronological_split(interactions, "last_order_at")
    relevant = relevant_items_by_user(train, test)
    popularity, rankings, recommendations = build_rankings(train, relevant)
    metrics = evaluate_rankings(rankings, relevant, K)

    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    popularity.to_csv(POPULARITY_RANKING_OUTPUT_PATH, index=False)
    recommendations.to_csv(USER_RECOMMENDATIONS_OUTPUT_PATH, index=False)
    METRICS_OUTPUT_PATH.write_text(
        json.dumps(metrics.to_dict(), indent=2), encoding="utf-8"
    )

    print("Restaurant popularity baseline (shared temporal split)")
    print(f"Precision@{K}: {metrics.precision_at_k:.3f}")
    print(f"Recall@{K}: {metrics.recall_at_k:.3f}")
    print(f"NDCG@{K}: {metrics.ndcg_at_k:.3f}")
    print(f"Evaluated users: {metrics.evaluated_users}")
    print(f"Saved metrics to: {METRICS_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
