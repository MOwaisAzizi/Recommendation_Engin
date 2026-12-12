
import pandas as pd
import json
from pathlib import Path

# File paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "data/raw/dishes.csv"
ORDERS_PATH = PROJECT_ROOT / "data/raw/orders.csv"
ORDER_ITEMS_PATH = PROJECT_ROOT / "data/raw/order_items.csv"
OUTPUT_PATH = PROJECT_ROOT / "data/processed/dishes_features.csv"

# Load original dataset
dishes = pd.read_csv(INPUT_PATH)
orders = pd.read_csv(ORDERS_PATH)
order_items = pd.read_csv(ORDER_ITEMS_PATH)

original_count = len(dishes)


def clean_prices(value):
    """Keep only price options with positive amounts."""
    options = json.loads(value)

    return [
        option for option in options
        if option.get("amount") is not None
        and option["amount"] > 0
    ]


# Clean price options
dishes["price_options"] = dishes["priceV2"].apply(clean_prices)

# Remove dishes without valid price options
dishes = dishes[
    dishes["price_options"].apply(len) > 0
].copy()

# Extract numerical price features
dishes["min_price"] = dishes["price_options"].apply(
    lambda options: min(option["amount"] for option in options)
)

dishes["max_price"] = dishes["price_options"].apply(
    lambda options: max(option["amount"] for option in options)
)

dishes["price_range"] = (
    dishes["max_price"] - dishes["min_price"]
)

dishes["price_options_count"] = dishes["price_options"].apply(len)

# Dish popularity is the number of completed orders that included the dish.
# Multiple entries for the same dish in one order count only once, matching
# the restaurant-popularity definition in restaurant_feature.py.
order_id_column = "order_id" if "order_id" in orders.columns else "_id"
completed_order_ids = set(
    orders.loc[
        orders["status"].astype(str).str.lower().eq("completed"),
        order_id_column,
    ].dropna()
)

dish_popularity = (
    order_items.loc[
        order_items["order_id"].isin(completed_order_ids),
        ["order_id", "dish_id"],
    ]
    .dropna(subset=["dish_id"])
    .drop_duplicates()
    .groupby("dish_id")
    .size()
    .rename("popularity")
)

dishes = dishes.merge(
    dish_popularity,
    left_on="dish_id",
    right_index=True,
    how="left",
)
dishes["popularity"] = dishes["popularity"].fillna(0).astype(int)

# Save processed dataset
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

dishes.to_csv(OUTPUT_PATH, index=False)

# Report
print("----------------------------------")
print("Dish Price Cleaning Completed")
print("----------------------------------")
print(f"Original dishes: {original_count}")
print(f"Remaining dishes: {len(dishes)}")
print(f"Removed dishes: {original_count - len(dishes)}")
print(f"Completed orders: {len(completed_order_ids)}")
print("Dish popularity:")
print(dishes["popularity"].describe())
print(f"Saved to: {OUTPUT_PATH}")
print("----------------------------------")
