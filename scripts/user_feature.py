"""Create a user preference feature from completed order values."""

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ORDERS_PATH = PROJECT_ROOT / "data/raw/orders.csv"
ORDER_ITEMS_PATH = PROJECT_ROOT / "data/raw/order_items.csv"
OUTPUT_PATH = PROJECT_ROOT / "data/processed/user_feature.csv"


orders = pd.read_csv(ORDERS_PATH)
order_items = pd.read_csv(ORDER_ITEMS_PATH)

# Use only completed orders, because cancelled orders do not represent a user's
# actual ordering preference.
completed_orders = orders.loc[
    orders["status"].astype("string").str.strip().str.lower().eq("completed"),
    ["order_id", "user_id"],
].dropna(subset=["order_id", "user_id"])

# The order-items table contains one row per dish.  Price multiplied by quantity
# gives each dish line value; summing those values gives an order total.
items = order_items[["order_id", "price", "quantity"]].copy()
items["price"] = pd.to_numeric(items["price"], errors="coerce")
items["quantity"] = pd.to_numeric(items["quantity"], errors="coerce")
items = items.dropna(subset=["order_id", "price", "quantity"])
items = items[items["quantity"] >= 0]
items["line_value"] = items["price"] * items["quantity"]

order_values = (
    items.groupby("order_id", as_index=False)["line_value"]
    .sum()
    .rename(columns={"line_value": "order_value"})
)

completed_order_values = completed_orders.merge(
    order_values,
    on="order_id",
    how="inner",
    validate="one_to_one",
)

user_feature = (
    completed_order_values.groupby("user_id", as_index=False)["order_value"]
    .mean()
    .rename(columns={"order_value": "average_order_value"})
)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
user_feature.to_csv(OUTPUT_PATH, index=False)

print("User order-value feature engineering")
print("Completed orders with item values:", len(completed_order_values))
print("Users with an average order value:", len(user_feature))
print("Output:", OUTPUT_PATH)

