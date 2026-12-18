
"""Generate recommendations from a trained two-tower model; this script never trains."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch

from content_based.two_tower_helper import (
    TwoTowerModel,
    export_top_five,
    transform_features,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONTENT_DIR = Path(__file__).resolve().parent

USER_FEATURES_PATH = CONTENT_DIR / "data" / "user_Feature-data.csv"
RESTAURANT_FEATURES_PATH = CONTENT_DIR / "data" / "restaunt_feature_data.csv"
INTERACTIONS_PATH = (
    PROJECT_ROOT / "data" / "processed" / "user_restaurant_interactions.csv"
)

MODEL_PATH = CONTENT_DIR / "artifacts" / "two_tower_model.pt"
PREPROCESSING_PATH = CONTENT_DIR / "artifacts" / "two_tower_preprocessing.json"
OUTPUT_PATH = CONTENT_DIR / "data" / "two_tower_top5.csv"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def require_file(path: Path, description: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {description}: {path}. "
            "Run train_two_tower_pytorch.py first."
        )


def main() -> None:
    require_file(MODEL_PATH, "trained model weights")
    require_file(PREPROCESSING_PATH, "preprocessing artifact")

    try:
        parameters = json.loads(
            PREPROCESSING_PATH.read_text(encoding="utf-8")
        )
    except (json.JSONDecodeError, OSError) as error:
        raise RuntimeError(
            f"Cannot read preprocessing artifact "
            f"{PREPROCESSING_PATH}: {error}"
        ) from error

    for key in ("user", "restaurant", "model_config"):
        if key not in parameters:
            raise ValueError(
                f"Preprocessing artifact is missing '{key}'. "
                "Retrain the model."
            )

    users = pd.read_csv(USER_FEATURES_PATH)
    restaurants = pd.read_csv(RESTAURANT_FEATURES_PATH)
    interactions = pd.read_csv(INTERACTIONS_PATH)

    if (
        "user_id" not in users
        or "restaurant_id" not in restaurants
        or not {"user_id", "restaurant_id"}.issubset(interactions)
    ):
        raise ValueError(
            "Latest input files are missing required ID columns."
        )

    user_matrix = transform_features(
        users, "user_id", parameters["user"]
    )

    restaurant_matrix = transform_features(
        restaurants, "restaurant_id", parameters["restaurant"]
    )

    model = TwoTowerModel(
        user_matrix.shape[1],
        restaurant_matrix.shape[1],
        **parameters["model_config"],
    ).to(DEVICE)

    try:
        model.load_state_dict(
            torch.load(
                MODEL_PATH,
                map_location=DEVICE,
                weights_only=True,
            )
        )
    except (RuntimeError, OSError) as error:
        raise RuntimeError(
            f"Cannot load model weights from {MODEL_PATH}: "
            f"{error}. Retrain the model."
        ) from error

    export_top_five(
        model,
        users,
        restaurants,
        user_matrix,
        restaurant_matrix,
        interactions,
        str(OUTPUT_PATH),
        DEVICE,
    )

    print(
        f"Generated recommendations without training: {OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()
