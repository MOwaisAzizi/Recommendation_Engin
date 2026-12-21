"""Combine orders, favorites, and restaurant reviews into training feedback."""

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = PROJECT_ROOT / "data" / "processed"
OUTPUT_PATH = PROCESSED / "user_restaurant_feedback.csv"


def review_points(rating: pd.Series) -> pd.Series:
    """Map a restaurant rating to the agreed implicit-feedback points."""
    numeric = pd.to_numeric(rating, errors="coerce")
    return pd.Series(
        np.select(
            [numeric >= 4.5, numeric >= 3.5, numeric >= 2.5,
             numeric >= 1.5, numeric.notna()],
            [5, 3, 1, -3, -5],
            default=0,
        ),
        index=rating.index,
        dtype="int64",
    )


def main() -> None:
    orders = pd.read_csv(PROCESSED / "user_restaurant_interactions.csv")
    favorites = pd.read_csv(PROCESSED / "user_restaurant_favorites.csv")
    reviews = pd.read_csv(PROCESSED / "user_restaurant_reviews.csv")

    orders = orders[["user_id", "restaurant_id", "completed_order_count", "last_order_at"]].copy()
    orders["order_score"] = pd.to_numeric(
        #return the value of completed count and delete the column name
        orders.pop("completed_order_count"), errors="coerce"
    ).fillna(0)

    favorites = favorites.drop_duplicates(["user_id", "restaurant_id"]).copy()
    favorites["favorite_score"] = 3

    reviews["review_score"] = review_points(reviews["rating"])
    reviews["createdAt"] = pd.to_datetime(reviews["createdAt"], utc=True, errors="coerce")
    reviews = reviews.groupby(["user_id", "restaurant_id"], as_index=False).agg(
        review_score=("review_score", "sum"),
        review_count=("review_score", "size"),
        last_review_at=("createdAt", "max"),
    )

# Combines orders, favorites, and reviews into one DataFrame (feedback), matching records by user_id and restaurant_id, while keeping all interactions even when some column name is missing.
    feedback = orders.merge(
        favorites[["user_id", "restaurant_id", "favorite_score"]],
        on=["user_id", "restaurant_id"], how="outer",
    ).merge(
        reviews, on=["user_id", "restaurant_id"], how="outer",
    )
    for column in ("order_score", "favorite_score", "review_score", "review_count"):
        feedback[column] = feedback[column].fillna(0)

    feedback["total_score"] = (
        feedback["order_score"] + feedback["favorite_score"]
        + feedback["review_score"]
    )
    feedback = feedback.loc[feedback["total_score"] != 0].copy()
    feedback["label"] = (feedback["total_score"] > 0).astype("int8")
    feedback["sample_weight"] = feedback["total_score"].abs().astype(float)
    feedback = feedback[[
        "user_id", "restaurant_id", "order_score", "favorite_score",
        "review_score", "review_count", "total_score", "label",
        "sample_weight", "last_order_at", "last_review_at",
    ]].sort_values(["user_id", "restaurant_id"])
    feedback.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {len(feedback)} feedback relationships to: {OUTPUT_PATH}")
    print(feedback["label"].value_counts().rename({1: "positive", 0: "negative"}))


if __name__ == "__main__":
    main()
