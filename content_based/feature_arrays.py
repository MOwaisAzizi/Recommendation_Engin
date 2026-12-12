"""Load initial user and restaurant feature matrices for a neural recommender.

This is the first preparation step: it deliberately keeps IDs separate from
features.  IDs are used later to join interactions/labels; they must not be
passed into a neural-network layer as numeric features.
"""

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
USER_FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "user_feature.csv"
RESTAURANT_FEATURES_PATH = (
    PROJECT_ROOT / "data" / "processed" / "restaurant_features.csv"
)

# Start with the feature already engineered for each user.  Add compatible
# preference features here later (for example cuisine/category preferences).
USER_FEATURE_COLUMNS = ["average_order_value"]

# These restaurant columns describe content available before a user interacts
# with an item.  The categorical city/type/tag/order-type columns are selected
# automatically because they are one-/multi-hot encoded by restaurant_feature.py.
RESTAURANT_NUMERIC_FEATURE_COLUMNS = ["popularity", "average_dish_price"]
RESTAURANT_CATEGORICAL_PREFIXES = (
    "city_",
    "typeV2_",
    "tags_",
    "supportedOrderTypes_",
)


def selected_restaurant_columns(frame: pd.DataFrame) -> list[str]:
    """Return numeric plus already encoded restaurant-content columns."""

    encoded_columns = [
        column
        for column in frame.columns
        if column.startswith(RESTAURANT_CATEGORICAL_PREFIXES)
    ]
    return RESTAURANT_NUMERIC_FEATURE_COLUMNS + encoded_columns


def require_columns(frame: pd.DataFrame, columns: list[str], source: Path) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing columns in {source.name}: {', '.join(missing)}")


def main() -> None:
    user_frame = pd.read_csv(USER_FEATURES_PATH)
    restaurant_frame = pd.read_csv(RESTAURANT_FEATURES_PATH)

    restaurant_feature_columns = selected_restaurant_columns(restaurant_frame)
    require_columns(user_frame, ["user_id", *USER_FEATURE_COLUMNS], USER_FEATURES_PATH)
    require_columns(
        restaurant_frame,
        ["restaurant_id", *restaurant_feature_columns],
        RESTAURANT_FEATURES_PATH,
    )

    # float32 is a standard compact input dtype for neural-network libraries.
    user_ids = user_frame["user_id"].to_numpy()
    user_features = (
        user_frame[USER_FEATURE_COLUMNS].fillna(0).to_numpy(dtype=np.float32)
    )
    restaurant_ids = restaurant_frame["restaurant_id"].to_numpy()
    restaurant_features = (
        restaurant_frame[restaurant_feature_columns]
        .fillna(0)
        .to_numpy(dtype=np.float32)
    )

    print("User feature columns:", USER_FEATURE_COLUMNS)
    print("User IDs shape:", user_ids.shape)
    print("User features shape:", user_features.shape)
    print("User features (first 5 rows):\n", user_features[:5])
    print()
    print("Restaurant feature columns:", restaurant_feature_columns)
    print("Restaurant IDs shape:", restaurant_ids.shape)
    print("Restaurant features shape:", restaurant_features.shape)
    print("Restaurant features (first 5 rows):\n", restaurant_features[:5])


if __name__ == "__main__":
    main()
