
import pandas as pd
import json
from pathlib import Path
from sklearn.preprocessing import MultiLabelBinarizer

# File paths
INPUT_PATH = Path("data/raw/restaurants.csv")
OUTPUT_DIR = Path("data/processed")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load restaurants
restaurants = pd.read_csv(INPUT_PATH)

# Parse JSON list columns
list_columns = [
    "typeV2",
    "tags",
    "supportedOrderTypes"
]

for column in list_columns:
    restaurants[column] = restaurants[column].apply(
        lambda value: json.loads(value) if pd.notna(value) else []
    )

# Normalize categorical values
restaurants["city"] = (
    restaurants["city"]
    .fillna("unknown")
    .str.strip()
    .str.lower()
)

for column in list_columns:
    restaurants[column] = restaurants[column].apply(
        lambda values: sorted({
            value.strip().lower() for value in values if isinstance(value, str) and value.strip()
        })
    )

# One-hot encode city
city_features = pd.get_dummies(
    restaurants["city"],
    prefix="city",
    dtype=int
)

# Multi-hot encode list columns
feature_frames = []

for column in list_columns:
    encoder = MultiLabelBinarizer()

    encoded = encoder.fit_transform(restaurants[column])

    encoded_df = pd.DataFrame(
        encoded,
        columns=[
            f"{column}_{category}"
            for category in encoder.classes_
        ],
        index=restaurants.index
    )

    feature_frames.append(encoded_df)

# Combine categorical features
categorical_features = pd.concat(
    [city_features] + feature_frames,
    axis=1
)

# Keep identifiers and separate ranking/geographic signals
restaurant_metadata = restaurants[
    [
        "restaurant_id",
        "rating",
        "wilsonScore",
        "coordinates",
        "deliveryZoneId"
    ]
].copy()

# Save outputs
categorical_features.insert(
    0,
    "restaurant_id",
    restaurants["restaurant_id"]
)

categorical_features.to_csv(
    OUTPUT_DIR / "restaurant_features.csv",
    index=False
)

restaurant_metadata.to_csv(
    OUTPUT_DIR / "restaurant_metadata.csv",
    index=False
)

# Report
print("----------------------------------")
print("Restaurant Feature Engineering")
print("----------------------------------")
print("Restaurants:", len(restaurants))
print("Categorical feature columns:", len(categorical_features.columns) - 1)
print("Feature matrix shape:", categorical_features.shape)
print("Metadata shape:", restaurant_metadata.shape)

print("\nGenerated files:")
print("data/processed/restaurant_features.csv")
print("data/processed/restaurant_metadata.csv")
