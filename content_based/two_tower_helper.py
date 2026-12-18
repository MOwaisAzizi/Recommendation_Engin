
"""Shared model and feature-preprocessing utilities for the two-tower scripts."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn


DEFAULT_MODEL_CONFIG = {
    "embedding_size": 16,
    "hidden_size": 32,
}


def fit_preprocessor(
    frame: pd.DataFrame,
    id_column: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit column-wise standardization and return the transformed feature matrix."""

    columns = [
        column
        for column in frame.columns
        if column != id_column
    ]

    if not columns:
        raise ValueError(
            f"{id_column} is the only column; no features are available."
        )

    values = frame.loc[:, columns].to_numpy(dtype=np.float64)

    mean = values.mean(axis=0)
    std = values.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)

    return ((values - mean) / std).astype(np.float32), {
        "feature_columns": columns,
        "mean": mean.tolist(),
        "std": std.tolist(),
    }


def transform_features(
    frame: pd.DataFrame,
    id_column: str,
    parameters: dict[str, Any],
) -> np.ndarray:
    """Apply training statistics after strictly validating the saved feature schema."""

    columns = parameters["feature_columns"]

    actual_columns = [
        column
        for column in frame.columns
        if column != id_column
    ]

    missing = [
        column
        for column in columns
        if column not in frame.columns
    ]

    unexpected = [
        column
        for column in actual_columns
        if column not in columns
    ]

    if missing or unexpected:
        raise ValueError(
            f"Feature schema for {id_column} does not match training. "
            f"Missing: {missing or 'none'}; "
            f"unexpected: {unexpected or 'none'}."
        )

    mean = np.asarray(parameters["mean"], dtype=np.float64)
    std = np.asarray(parameters["std"], dtype=np.float64)

    if len(columns) != len(mean) or len(columns) != len(std):
        raise ValueError(
            f"Saved preprocessing parameters for {id_column} are invalid."
        )

    values = frame.loc[:, columns].to_numpy(dtype=np.float64)

    return ((values - mean) / std).astype(np.float32)


class TwoTowerModel(nn.Module):
    """Separate user and restaurant encoders with dot-product scoring."""

    def __init__(
        self,
        user_dim: int,
        restaurant_dim: int,
        *,
        hidden_size: int = 32,
        embedding_size: int = 16,
    ):
        super().__init__()

        self.user_tower = nn.Sequential(
            nn.Linear(user_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, embedding_size),
        )

        self.restaurant_tower = nn.Sequential(
            nn.Linear(restaurant_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, embedding_size),
        )

        for tower, input_dim in (
            (self.user_tower, user_dim),
            (self.restaurant_tower, restaurant_dim),
        ):
            nn.init.normal_(
                tower[0].weight,
                mean=0.0,
                std=np.sqrt(2 / input_dim),
            )
            nn.init.zeros_(tower[0].bias)

            nn.init.normal_(
                tower[2].weight,
                mean=0.0,
                std=np.sqrt(2 / hidden_size),
            )
            nn.init.zeros_(tower[2].bias)

    def forward(
        self,
        user_features: torch.Tensor,
        restaurant_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        return (
            self.user_tower(user_features),
            self.restaurant_tower(restaurant_features),
        )

    def encode_users(self, features: torch.Tensor) -> torch.Tensor:
        return self.user_tower(features)

    def encode_restaurants(self, features: torch.Tensor) -> torch.Tensor:
        return self.restaurant_tower(features)


def get_embeddings(
    model: TwoTowerModel,
    user_matrix: np.ndarray,
    restaurant_matrix: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate user and restaurant embeddings."""

    model.eval()

    with torch.no_grad():
        users = torch.tensor(
            user_matrix,
            dtype=torch.float32,
            device=device,
        )

        restaurants = torch.tensor(
            restaurant_matrix,
            dtype=torch.float32,
            device=device,
        )

        user_embeddings = model.encode_users(users).cpu().numpy()
        restaurant_embeddings = (
            model.encode_restaurants(restaurants).cpu().numpy()
        )

    return user_embeddings, restaurant_embeddings


def export_top_five(
    model: TwoTowerModel,
    users: pd.DataFrame,
    restaurants: pd.DataFrame,
    user_matrix: np.ndarray,
    restaurant_matrix: np.ndarray,
    seen_interactions: pd.DataFrame,
    output_path: str,
    device: torch.device,
) -> None:
    """Score every restaurant for every user and export their top five unseen ones."""

    user_embeddings, restaurant_embeddings = get_embeddings(
        model,
        user_matrix,
        restaurant_matrix,
        device,
    )

    seen = (
        seen_interactions.groupby("user_id")["restaurant_id"]
        .agg(set)
        .to_dict()
    )

    results: list[dict[str, object]] = []

    for index, user_id in enumerate(users["user_id"]):

        scores = user_embeddings[index] @ restaurant_embeddings.T

        allowed = [
            i
            for i, restaurant_id in enumerate(restaurants["restaurant_id"])
            if restaurant_id not in seen.get(user_id, set())
        ]

        top_indices = sorted(
            allowed,
            key=lambda i: scores[i],
            reverse=True,
        )[:5]

        for rank, restaurant_index in enumerate(
            top_indices,
            start=1,
        ):
            results.append(
                {
                    "user_id": user_id,
                    "rank": rank,
                    "restaurant_id": restaurants.iloc[
                        restaurant_index
                    ]["restaurant_id"],
                    "relevance_score": float(scores[restaurant_index]),
                }
            )

    pd.DataFrame(
        results,
        columns=[
            "user_id",
            "rank",
            "restaurant_id",
            "relevance_score",
        ],
    ).to_csv(output_path, index=False)
