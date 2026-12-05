
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/processed")

datasets = {
    "Restaurant interactions": {
        "file": "user_restaurant_interactions.csv",
        "user": "user_id",
        "item": "restaurant_id",
    },
    "Dish interactions": {
        "file": "user_dish_interactions.csv",
        "user": "user_id",
        "item": "dish_id",
    },
    "Restaurant reviews": {
        "file": "user_restaurant_reviews.csv",
        "user": "user_id",
        "item": "restaurant_id",
    },
    "Dish reviews": {
        "file": "user_dish_reviews.csv",
        "user": "user_id",
        "item": "dish_id",
    },
    "Restaurant favorites": {
        "file": "user_restaurant_favorites.csv",
        "user": "user_id",
        "item": "restaurant_id",
    },
    "Dish favorites": {
        "file": "user_dish_favorites.csv",
        "user": "user_id",
        "item": "dish_id",
    },
}

for name, config in datasets.items():
    print(f"\n{'=' * 55}")
    print(name)
    print("=" * 55)

    df = pd.read_csv(DATA_DIR / config["file"])

    user_col = config["user"]
    item_col = config["item"]

    print(f"Total rows: {len(df)}")
    print(f"Unique users: {df[user_col].nunique()}")
    print(f"Unique items: {df[item_col].nunique()}")

    print("\nMissing values:")
    print(df.isna().sum())

    duplicate_count = df.duplicated(
        subset=[user_col, item_col]
    ).sum()

    print(f"\nDuplicate user-item pairs: {duplicate_count}")

    if "completed_order_count" in df.columns:
        print("\nCompleted order count statistics:")
        print(df["completed_order_count"].describe())

    if "total_quantity" in df.columns:
        print("\nTotal quantity statistics:")
        print(df["total_quantity"].describe())

    if "rating" in df.columns:
        print("\nRating statistics:")
        print(df["rating"].describe())
