
import pandas as pd

DATA_DIR = "data/processed"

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

    df = pd.read_csv(f"{DATA_DIR}/{config['file']}")

    users = df["user_id"].nunique()
    items = df[config["item"]].nunique()
    interactions = len(df)

    possible = users * items
    density = interactions / possible
    sparsity = 1 - density

    print(f"\n{name}")
    print("-" * 35)
    print(f"Users: {users}")
    print(f"Items: {items}")
    print(f"Interactions: {interactions}")
    print(f"Possible interactions: {possible}")
    print(f"Density: {density:.4%}")
    print(f"Sparsity: {sparsity:.4%}")
