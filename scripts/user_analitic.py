
import pandas as pd
import json
from pathlib import Path

# ==========================================
# 1. CONFIGURATION
# ==========================================

DATA_DIR = Path("data/raw")
OUTPUT_DIR = Path("data/processed")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. LOAD DATA
# ==========================================

orders = pd.read_csv(DATA_DIR / "orders.csv")
order_items = pd.read_csv(DATA_DIR / "order_items.csv")

# ==========================================
# 3. FILTER COMPLETED ORDERS
# ==========================================

completed_orders = orders[
    orders["status"].str.lower() == "completed"
].copy()

print("Completed orders:", len(completed_orders))

# Keep only items belonging to completed orders
completed_items = order_items[
    order_items["order_id"].isin(
        completed_orders["order_id"]
    )
].copy()

# ==========================================
# 4. USER ORDER STATISTICS
# ==========================================

# Number of completed orders per user
user_order_counts = (
    completed_orders
    .groupby("user_id")
    .agg(
        completed_orders=("order_id", "nunique")
    )
    .reset_index()
)

# ==========================================
# 5. USER RESTAURANT STATISTICS
# ==========================================

user_restaurants = (
    completed_orders
    .groupby("user_id")
    .agg(
        unique_restaurants_count=("restaurant_id", "nunique"),
        restaurant_ids=(
            "restaurant_id",
            lambda x: json.dumps(sorted(set(x.dropna())))
        )
    )
    .reset_index()
)

# ==========================================
# 6. USER DISH STATISTICS
# ==========================================

user_dishes = (
    completed_items
    .groupby("user_id")
    .agg(
        unique_dishes_count=("dish_id", "nunique"),
        dish_ids=(
            "dish_id",
            lambda x: json.dumps(sorted(set(x.dropna())))
        ),
        total_dish_quantity=("quantity", "sum")
    )
    .reset_index()
)

# ==========================================
# 7. COMBINE STATISTICS
# ==========================================

user_activity = (
    user_order_counts
    .merge(user_restaurants, on="user_id", how="left")
    .merge(user_dishes, on="user_id", how="left")
)

user_activity["unique_restaurants_count"] = (
    user_activity["unique_restaurants_count"].fillna(0).astype(int)
)

user_activity["unique_dishes_count"] = (
    user_activity["unique_dishes_count"].fillna(0).astype(int)
)

user_activity["total_dish_quantity"] = (
    user_activity["total_dish_quantity"].fillna(0)
)

# ==========================================
# 8. EXPORT
# ==========================================

output_file = OUTPUT_DIR / "user_activity.csv"

user_activity.to_csv(
    output_file,
    index=False,
    encoding="utf-8-sig"
)

print("\n========== USER ACTIVITY SUMMARY ==========")
print("Users analyzed:", len(user_activity))
print("Output:", output_file.resolve())
print("\nStatistics:")
print(user_activity.describe(include="all"))

print("\nExport completed successfully!")
