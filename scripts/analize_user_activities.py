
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

    user_activity = (
        df.groupby("user_id")[config["item"]]
        .nunique()
    )

    print(f"\n{'=' * 45}")
    print(f"{name} User Activity Distribution")
    print("=" * 45)

    print(user_activity.describe())

    print("\nInteraction distribution:")

    print(
        user_activity.value_counts()
        .sort_index()
        .to_string()
    )
