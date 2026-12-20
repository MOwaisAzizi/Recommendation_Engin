"""Reusable, leakage-safe offline metrics for restaurant recommenders."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import log2
from typing import Iterable, Mapping
import pandas as pd


@dataclass(frozen=True)
class RankingMetrics:
    """Macro-averaged ranking metrics over users with a future interaction."""

    precision_at_k: float
    recall_at_k: float
    ndcg_at_k: float
    evaluated_users: int
    k: int

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def chronological_split(
    interactions: pd.DataFrame,
    timestamp_column: str,
    train_fraction: float = 0.8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split interactions by time, keeping the newest fraction for evaluation."""

    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between zero and one.")
    if interactions.empty:
        raise ValueError("Cannot split an empty interaction table.")

#Meaning: Finds the timestamp that divides the data into training and testing periods.
    split_time = interactions[timestamp_column].quantile(train_fraction)
    train = interactions.loc[interactions[timestamp_column] < split_time].copy()
    test = interactions.loc[interactions[timestamp_column] >= split_time].copy()
    if train.empty or test.empty:
        raise ValueError("Temporal split produced an empty train or test set.")
    return train, test


def relevant_items_by_user(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> dict[str, set[str]]:
    """Return future *new* items, excluding a user's training history."""

    seen = train.groupby("user_id")["restaurant_id"].agg(set).to_dict()
    future = test.groupby("user_id")["restaurant_id"].agg(set).to_dict()
    result = {}

#find the 
    for user_id, items in future.items():
        new_items = items - seen.get(user_id, set())

        if new_items:
            result[user_id] = new_items
        return result

def evaluate_rankings(
    rankings: Mapping[str, Iterable[str]],
    relevant: Mapping[str, set[str]],
    k: int,
) -> RankingMetrics:
    """Calculate macro Precision@K, Recall@K, and binary-relevance NDCG@K."""

    if k < 1:
        raise ValueError("k must be at least one.")

    precision_scores: list[float] = []
    recall_scores: list[float] = []
    ndcg_scores: list[float] = []

    for user_id, expected in relevant.items():
        recommendations = list(rankings.get(user_id, []))[:k]
        hits = sum(item in expected for item in recommendations)
        dcg = sum(
            1 / log2(rank + 1)
            for rank, item in enumerate(recommendations, start=1)
            if item in expected
        )
        ideal_dcg = sum(
            1 / log2(rank + 1)
            for rank in range(1, min(len(expected), k) + 1)
        )
        precision_scores.append(hits / k)
        recall_scores.append(hits / len(expected))
        ndcg_scores.append(dcg / ideal_dcg if ideal_dcg else 0.0)

    count = len(precision_scores)
    return RankingMetrics(
        precision_at_k=sum(precision_scores) / count if count else 0.0,
        recall_at_k=sum(recall_scores) / count if count else 0.0,
        ndcg_at_k=sum(ndcg_scores) / count if count else 0.0,
        evaluated_users=count,
        k=k,
    )
