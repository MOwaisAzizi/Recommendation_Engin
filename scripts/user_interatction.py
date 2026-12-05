
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/raw")
OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load data
orders = pd.read_csv(DATA_DIR / "orders.csv")
order_items = pd.read_csv(DATA_DIR / "order_items.csv")

# Normalize IDs
for df, columns in [
    (orders, ["order_id", "user_id", "restaurant_id"]),
    (order_items, ["order_id", "dish_id"])
]:
    for column in columns:
        df[column] = df[column].astype("string").str.strip()

# Keep completed orders only
completed_orders = orders[
    orders["status"].astype("string").str.lower().str.strip()
    == "completed"
].copy()

completed_orders = completed_orders.dropna(
    subset=["order_id", "user_id", "restaurant_id"]
)

completed_orders["createdAt"] = pd.to_datetime(
    completed_orders["createdAt"],
    errors="coerce",
    utc=True
)

print("Completed orders:", len(completed_orders))

# ---------------------------------------
# 1. USER-RESTAURANT INTERACTIONS
# ---------------------------------------

user_restaurant = (
    completed_orders
    .groupby(["user_id", "restaurant_id"])
    .agg(
        completed_order_count=("order_id", "nunique"),
        first_order_at=("createdAt", "min"),
        last_order_at=("createdAt", "max")
    )
    .reset_index()
)

user_restaurant.to_csv(
    OUTPUT_DIR / "user_restaurant_interactions.csv",
    index=False,
    encoding="utf-8-sig"
)

# ---------------------------------------
# 2. USER-DISH INTERACTIONS
# ---------------------------------------

# Select only the required columns from each dataset
order_info = completed_orders[
    ["order_id", "user_id", "restaurant_id", "createdAt"]
].copy()

item_info = order_items[
    ["order_id", "dish_id", "quantity"]
].copy()

# Normalize IDs
for column in ["order_id", "dish_id"]:
    item_info[column] = (
        item_info[column].astype("string").str.strip()
    )

# Join order items with their parent orders
completed_items = item_info.merge(
    order_info,
    on="order_id",
    how="inner",
    validate="many_to_one"
)

# Remove incomplete records
completed_items = completed_items.dropna(
    subset=["user_id", "restaurant_id", "dish_id"]
)

# Ensure quantity is numeric
completed_items["quantity"] = pd.to_numeric(
    completed_items["quantity"],
    errors="coerce"
).fillna(0)

# Aggregate user-dish interactions
user_dish = (
    completed_items
    .groupby(["user_id", "dish_id", "restaurant_id"])
    .agg(
        completed_order_count_with_dish_exists=("order_id", "nunique"),
        total_quantity=("quantity", "sum"),
        first_order_at=("createdAt", "min"),
        last_order_at=("createdAt", "max")
    )
    .reset_index()
)

user_dish.to_csv(
    OUTPUT_DIR / "user_dish_interactions.csv",
    index=False,
    encoding="utf-8-sig"
)

# ---------------------------------------
# SUMMARY
# ---------------------------------------

print("\n========== INTERACTION DATASETS ==========")

print("\nUSER-RESTAURANT")
print("Interactions:", len(user_restaurant))
print("Unique users:", user_restaurant["user_id"].nunique())
print("Unique restaurants:", user_restaurant["restaurant_id"].nunique())

print("\nUSER-DISH")
print("Interactions:", len(user_dish))
print("Unique users:", user_dish["user_id"].nunique())
print("Unique dishes:", user_dish["dish_id"].nunique())

print("\nFiles created:")
print(OUTPUT_DIR / "user_restaurant_interactions.csv")
print(OUTPUT_DIR / "user_dish_interactions.csv")
