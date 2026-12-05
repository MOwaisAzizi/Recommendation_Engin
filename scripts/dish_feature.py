
import pandas as pd
import json
from pathlib import Path

# File paths
INPUT_PATH = Path("data/raw/dishes.csv")
OUTPUT_PATH = Path("data/processed/dishes_cleaned.csv")

# Load original dataset
dishes = pd.read_csv(INPUT_PATH)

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
print(f"Saved to: {OUTPUT_PATH}")
print("----------------------------------")
