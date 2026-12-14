
"""Build neural-network-ready user and restaurant feature arrays.

IDs and interaction targets stay outside feature arrays. For unbiased model
evaluation, rebuild history-based features using only data before a split date.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = Path(__file__).resolve().parent / "data"
USER_FEATURE_OUTPUT = OUTPUT_DIR / "user_Feature-data.csv"
RESTAURANT_FEATURE_OUTPUT = OUTPUT_DIR / "restaunt_feature_data.csv"


def read_csv(name: str) -> pd.DataFrame:
    path = PROCESSED / name

    if not path.exists():
        raise FileNotFoundError(
            f"Create this input feature file first: {path}"
        )

    return pd.read_csv(path)


def build_restaurant_features() -> tuple[
    np.ndarray, np.ndarray, list[str], pd.DataFrame
]:
    """Merge restaurant restaurant_features, quality, location, and menu-summary features."""

    restaurant_features = read_csv("restaurant_features.csv")
    metadata = read_csv("restaurant_metadata.csv").copy()
    dishes = read_csv("dishes_features.csv").copy()

    def parse_coordinates(value: object) -> tuple[float, float]:
        try:
            longitude, latitude = json.loads(value)
            return float(longitude), float(latitude)

        except (TypeError, ValueError, json.JSONDecodeError):
            return np.nan, np.nan

    metadata[
        ["restaurant_longitude", "restaurant_latitude"]
    ] = metadata["coordinates"].apply(
        lambda value: pd.Series(parse_coordinates(value))
    )

    # deliveryZoneId is an identifier, requiring a separate embedding/one-hot step.
    metadata = metadata.drop(
        columns=["coordinates", "deliveryZoneId"]
    )

    dish_columns = [
        "min_price",
        "max_price",
        "averageRating",
        "price_options_count",
        "popularity",
    ]

    dishes[dish_columns] = dishes[dish_columns].apply(
        pd.to_numeric,
        errors="coerce",
    )

    menu = (
        dishes.groupby("restaurantId", as_index=False)
        .agg(
            menu_dish_count=("dish_id", "nunique"),
            menu_mean_min_price=("min_price", "mean"),
            menu_mean_max_price=("max_price", "mean"),
            menu_mean_rating=("averageRating", "mean"),
            menu_mean_price_options=("price_options_count", "mean"),
            menu_total_dish_popularity=("popularity", "sum"),
        )
        .rename(columns={"restaurantId": "restaurant_id"})
    )

    restaurants = (
        restaurant_features.merge(metadata, on="restaurant_id", how="left")
        .merge(menu, on="restaurant_id", how="left")
    )

    columns = [column for column in restaurants.columns if column != "restaurant_id"
    ]

    matrix = (
        restaurants[columns]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
        .to_numpy(dtype=np.float32)
    )

    return (
        restaurants["restaurant_id"].to_numpy(),
        matrix,
        columns,
        restaurants,
    )


def build_user_features(
    restaurants: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Aggregate behavioral and preference information into one row per user."""

    base = read_csv("user_feature.csv")
    activity = read_csv("user_activity.csv")
    restaurant_favorites = read_csv("user_restaurant_favorites.csv")
    dish_favorites = read_csv("user_dish_favorites.csv")
    restaurant_interactions = read_csv(
        "user_restaurant_interactions.csv"
    )
    dish_interactions = read_csv("user_dish_interactions.csv")
    restaurant_reviews = read_csv("user_restaurant_reviews.csv")
    dish_reviews = read_csv("user_dish_reviews.csv")

    sources = [
        base,
        activity[
            [
                "user_id",
                "completed_orders",
                "unique_restaurants_count",
                "unique_dishes_count",
                "total_dish_quantity",
            ]
        ],
        restaurant_favorites.groupby("user_id", as_index=False).agg(
            favorite_restaurant_count=("restaurant_id", "nunique")
        ),
        dish_favorites.groupby("user_id", as_index=False).agg(
            favorite_dish_count=("dish_id", "nunique")
        ),
        restaurant_interactions.groupby(
            "user_id",
            as_index=False,
        ).agg(
            interaction_restaurant_count=("restaurant_id", "nunique"),
            interaction_completed_orders=("completed_order_count", "sum"),
        ),
        dish_interactions.groupby("user_id", as_index=False).agg(
            interaction_dish_count=("dish_id", "nunique"),
            interaction_dish_orders=("completed_order_count", "sum"),
            interaction_dish_quantity=("total_quantity", "sum"),
        ),
        restaurant_reviews.groupby("user_id", as_index=False).agg(
            restaurant_review_count=("review_id", "count"),
            restaurant_review_mean_rating=("rating", "mean"),
        ),
        dish_reviews.groupby("user_id", as_index=False).agg(
            dish_review_count=("review_id", "count"),
            dish_review_mean_rating=("rating", "mean"),
        ),
    ]

    users = (
        pd.concat(
            [source[["user_id"]] for source in sources],
            ignore_index=True,
        )
        .drop_duplicates()
    )

    for source in sources:
        users = users.merge(
            source,
            on="user_id",
            how="left",
        )

    # Weighted restaurant_features profile of restaurants the user ordered from/favorited.
    profile_columns = [
        column for column in restaurants.columns if column.startswith(
            (
                "city_",
                "typeV2_",
                "tags_",
                "supportedOrderTypes_",
            )
        )
        or column
        in {
            "average_dish_price",
            "rating",
            "wilsonScore",
        }
    ]

    ordered = restaurant_interactions[
        ["user_id", "restaurant_id", "completed_order_count"]
    ].rename(
        columns={"completed_order_count": "weight"}
    )

    favorites = restaurant_favorites.assign(
        weight=2.0
    )[["user_id", "restaurant_id", "weight"]]

    preferences = pd.concat(
        [ordered, favorites],
        ignore_index=True,
    )

    preferences["weight"] = pd.to_numeric(
        preferences["weight"],
        errors="coerce",
    ).fillna(0)

    preferences = preferences.merge(
        restaurants[["restaurant_id", *profile_columns]], # unpack restaurant_features and combine it with restaurant_id and merge it with preferences dataframe
        on="restaurant_id",
        how="inner",
    )

    weighted = preferences[profile_columns].multiply(
        preferences["weight"],
        axis=0,
    )

    weighted["user_id"] = preferences["user_id"].to_numpy()

    profiles = weighted.groupby(
        "user_id",
        as_index=False,
    ).sum()

    weights = preferences.groupby(
        "user_id",
        as_index=False,
    )["weight"].sum()

    profiles = profiles.merge(
        weights,
        on="user_id",
        how="left",
    )

    profiles[profile_columns] = profiles[profile_columns].div(
        profiles["weight"],
        axis=0,
    )

    profiles = (
        profiles.drop(columns="weight")
        .rename(
            columns={
                column: f"preference_{column}"
                for column in profile_columns
            }
        )
    )

    users = users.merge(
        profiles,
        on="user_id",
        how="left",
    )

    columns = [
        column
        for column in users.columns
        if column != "user_id"
    ]

    matrix = (
        users[columns]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
        .to_numpy(dtype=np.float32)
    )

    return users["user_id"].to_numpy(), matrix, columns


def main() -> None:
    (
        restaurant_ids,
        restaurant_matrix,
        restaurant_columns,
        restaurants,
    ) = build_restaurant_features()

    user_ids, user_matrix, user_columns = build_user_features(
        restaurants
    )

    # Keep the identifier alongside the numeric array so the exported files
    # can be joined to interactions or recommendation results later.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    user_feature_data = pd.DataFrame(
        user_matrix,
        columns=user_columns,
    )
    user_feature_data.insert(0, "user_id", user_ids)
    user_feature_data.to_csv(USER_FEATURE_OUTPUT, index=False)

    restaurant_feature_data = pd.DataFrame(
        restaurant_matrix,
        columns=restaurant_columns,
    )
    restaurant_feature_data.insert(0, "restaurant_id", restaurant_ids)
    restaurant_feature_data.to_csv(RESTAURANT_FEATURE_OUTPUT, index=False)

    print(f"User IDs shape: {user_ids.shape}")
    print(f"User feature matrix shape: {user_matrix.shape}")
    print("User feature columns:", user_columns)
    print("User features (first 5 rows):\n", user_matrix[:5])

    print()

    print(f"Restaurant IDs shape: {restaurant_ids.shape}")
    print(f"Restaurant feature matrix shape: {restaurant_matrix.shape}")
    print("Restaurant feature columns:", restaurant_columns)
    print(
        "Restaurant features (first 5 rows):\n",
        restaurant_matrix[:5],
    )
    print(f"Saved user feature data to: {USER_FEATURE_OUTPUT}")
    print(
        "Saved restaurant feature data to: "
        f"{RESTAURANT_FEATURE_OUTPUT}"
    )


if __name__ == "__main__":
    main()
