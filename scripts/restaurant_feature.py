
import pandas as pd
import json
from pathlib import Path

# File paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "data/raw/restaurants.csv"
ORDERS_PATH = PROJECT_ROOT / "data/raw/orders.csv"
ORDER_ITEMS_PATH = PROJECT_ROOT / "data/raw/order_items.csv"
DISHES_PATH = PROJECT_ROOT / "data/processed/dishes_cleaned.csv"

OUTPUT_DIR = PROJECT_ROOT / "data/processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

restaurants = pd.read_csv(INPUT_PATH)
orders = pd.read_csv(ORDERS_PATH)
order_items = pd.read_csv(ORDER_ITEMS_PATH)
dishes = pd.read_csv(DISHES_PATH)

# --------------------------------------------------
# 3. Parse JSON list columns
# --------------------------------------------------

list_columns = [
    "typeV2",
    "tags",
    "supportedOrderTypes"
]

for column in list_columns:
    restaurants[column] = restaurants[column].apply(
        lambda value: json.loads(value) if pd.notna(value) else []
    )

restaurants["city"] = (
    restaurants["city"]
    .fillna("unknown")
    .str.strip()
    .str.lower()
)

for column in list_columns:
    restaurants[column] = restaurants[column].apply(
        lambda values: sorted({
            value.strip().lower()
            for value in values
            if isinstance(value, str) and value.strip()
        })
    )

# --------------------------------------------------
# 5. One-hot encode city
# --------------------------------------------------

city_features = pd.get_dummies(
    restaurants["city"],
    prefix="city",
    dtype=int
)

# --------------------------------------------------
# 6. Multi-hot encode list columns
# --------------------------------------------------

feature_frames = []

for column in list_columns:
    exploded = restaurants[column].explode().dropna()
    encoded_df = pd.crosstab(exploded.index, exploded).reindex(
        restaurants.index,
        fill_value=0
    )
    encoded_df = encoded_df.reindex(sorted(encoded_df.columns), axis=1)
    encoded_df.columns = [f"{column}_{category}" for category in encoded_df.columns]

    feature_frames.append(encoded_df)

# --------------------------------------------------
# 7. Calculate restaurant popularity
# --------------------------------------------------

# Identify order ID column
order_id_column = ("order_id" if "order_id" in orders.columns else "_id")

# Keep completed orders only
completed_orders = orders[orders["status"].astype(str).str.lower().eq("completed")].copy()
completed_order_ids = set(
    completed_orders[order_id_column].dropna()
)

# Match order items with completed orders
completed_items = order_items[
    order_items["order_id"].isin(completed_order_ids)
].copy()

# Count each order only once per restaurant
restaurant_popularity = (
    completed_items[
        ["order_id", "restaurant_id"]
    ]
    .drop_duplicates()
    .groupby("restaurant_id")
    .size()
    .reset_index(name="popularity")
)

# --------------------------------------------------
# 8. Calculate average dish price per restaurant
# --------------------------------------------------

import ast

# Extract all individual prices from each dish option.
dishes["all_prices"] = dishes["price_options"].apply(
    lambda value: [
        float(option["amount"]) for option in ast.literal_eval(value) if option.get("amount") is not None
    ] if pd.notna(value) else []
)

# Calculate average price for each restaurant
restaurant_average_price = (
    dishes[["restaurantId", "all_prices"]]
    .explode("all_prices")
    .dropna(subset=["all_prices"])
    .groupby("restaurantId")["all_prices"]
    .mean()
    .reset_index()
    .rename(columns={
        "restaurantId": "restaurant_id",
        "all_prices": "average_dish_price"
    })
)
# --------------------------------------------------
# 9. Combine new features
# --------------------------------------------------

new_features = (
    restaurant_popularity
    .merge(
        restaurant_average_price,
        on="restaurant_id",
        how="outer"
    )
)

new_features["popularity"] = (
    new_features["popularity"].fillna(0).astype(int)
)

# --------------------------------------------------
# 10. Combine categorical and numerical features
# --------------------------------------------------

categorical_features = pd.concat(
    [city_features] + feature_frames,
    axis=1
)

categorical_features.insert(
    0,
    "restaurant_id",
    restaurants["restaurant_id"]
)

categorical_features = categorical_features.merge(
    new_features,
    on="restaurant_id",
    how="left"
)

categorical_features["popularity"] = (
    categorical_features["popularity"]
    .fillna(0)
    .astype(int)
)

# --------------------------------------------------
# 11. Keep metadata separately
# --------------------------------------------------

restaurant_metadata = restaurants[
    [
        "restaurant_id",
        "rating",
        "wilsonScore",
        "coordinates",
        "deliveryZoneId"
    ]
].copy()

# --------------------------------------------------
# 12. Save outputs
# --------------------------------------------------

categorical_features.to_csv(
    OUTPUT_DIR / "restaurant_features.csv",
    index=False
)

restaurant_metadata.to_csv(
    OUTPUT_DIR / "restaurant_metadata.csv",
    index=False
)

# --------------------------------------------------
# 13. Report
# --------------------------------------------------

print("----------------------------------")
print("Restaurant Feature Engineering")
print("----------------------------------")

print("Online-ordering restaurants:", len(restaurants))
print("Completed orders:", len(completed_orders))
print("Categorical feature columns:", len(city_features.columns) + sum(
    len(frame.columns) for frame in feature_frames
))
print("Feature matrix shape:", categorical_features.shape)
print("Metadata shape:", restaurant_metadata.shape)

print("\nNew features:")
print("Popularity:", categorical_features["popularity"].describe())
print("Average dish price:", categorical_features["average_dish_price"].describe())

print("\nGenerated files:")
print("data/processed/restaurant_features.csv")
print("data/processed/restaurant_metadata.csv")
