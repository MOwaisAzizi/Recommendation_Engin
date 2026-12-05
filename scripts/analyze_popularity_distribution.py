
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/processed")

datasets = {
    "Restaurants": {
        "file": "user_restaurant_interactions.csv",
        "item": "restaurant_id",
    },
    "Dishes": {
        "file": "user_dish_interactions.csv",
        "item": "dish_id",
    },
}

for name, config in datasets.items():

    df = pd.read_csv(DATA_DIR / config["file"])

    # Calculate total completed orders per item
    popularity = (
        df.groupby(config["item"])["completed_order_count"]
        .sum()
    )

    print(f"\n{'=' * 50}")
    print(f"{name} Head and Tail Analysis")
    print("=" * 50)

    # Group items by popularity
    groups = {
        "Very low (1 order)": (popularity == 1),
        "Low (2-5 orders)": popularity.between(2, 5),
        "Medium (6-10 orders)": popularity.between(6, 10),
        "High (more than 10)": (popularity > 10),
    }

    print("\nPopularity groups:")

    for group_name, condition in groups.items():

        count = condition.sum()
        percentage = count / len(popularity) * 100

        print(
            f"{group_name}: {count} items "
            f"({percentage:.2f}%)"
        )

    # Top 10 concentration
    top_10_orders = popularity.nlargest(10).sum()
    total_orders = popularity.sum()

    print("\nTop 10 concentration:")
    print(f"Total orders: {total_orders}")
    print(f"Top 10 orders: {top_10_orders}")
    print(
        f"Percentage: "
        f"{top_10_orders / total_orders * 100:.2f}%"
    )
