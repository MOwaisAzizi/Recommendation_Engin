
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/processed")

datasets = {
    "Restaurants": {
        "file": "user_restaurant_interactions.csv",
        "item": "restaurant_id",
        "count": "completed_order_count",
    },
    "Dishes": {
        "file": "user_dish_interactions.csv",
        "item": "dish_id",
        "count": "completed_order_count",
    },
}

for name, config in datasets.items():

    df = pd.read_csv(DATA_DIR / config["file"])

    item_popularity = (
        df.groupby(config["item"])
        .agg(
            unique_users=("user_id", "nunique"),
            total_completed_orders=(config["count"], "sum"),
        )
        .sort_values(
            "total_completed_orders",
            ascending=False
        )
    )

    print(f"\n{'=' * 55}")
    print(f"{name} Popularity Analysis")
    print("=" * 55)

    print(f"Total items: {len(item_popularity)}")

    print("\nPopularity statistics:")
    print(item_popularity["total_completed_orders"].describe())

    print("\nTop 10 popular items:")
    print(item_popularity.head(10).to_string())

    print("\nBottom 10 least popular items:")
    print(item_popularity.tail(10).to_string())

    print("\nUsers per item statistics:")
    print(item_popularity["unique_users"].describe())
