
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/raw")
OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# =====================================
# 1. LOAD DATA
# =====================================

reviews = pd.read_csv(DATA_DIR / "reviews.csv")
favorites = pd.read_csv(DATA_DIR / "favorites.csv")

# =====================================
# 2. NORMALIZE IDS
# =====================================

for df, columns in [
    (reviews, [
        "review_id", "user_id",
        "restaurant_id", "dish_id"
    ]),
    (favorites, [
        "user_id", "entity_id"
    ])
]:
    for column in columns:
        df[column] = df[column].astype("string").str.strip()

# =====================================
# 3. RESTAURANT REVIEWS
# =====================================

restaurant_reviews = reviews[
    reviews["reviewType"].astype("string").str.lower() == "restaurant"
].copy()

restaurant_reviews = restaurant_reviews.dropna(
    subset=["user_id", "restaurant_id", "ratingAverage"]
)

restaurant_reviews = restaurant_reviews[
    [
        "review_id",
        "user_id",
        "restaurant_id",
        "ratingAverage",
        "createdAt"
    ]
]

restaurant_reviews = restaurant_reviews.rename(
    columns={"ratingAverage": "rating"}
)

restaurant_reviews.to_csv(
    OUTPUT_DIR / "user_restaurant_reviews.csv",
    index=False,
    encoding="utf-8-sig"
)

# =====================================
# 4. DISH REVIEWS
# =====================================

dish_reviews = reviews[
    reviews["reviewType"].astype("string").str.lower() == "dish"
].copy()

dish_reviews = dish_reviews.dropna(
    subset=["user_id", "dish_id", "dishRating"]
)

dish_reviews = dish_reviews[
    [
        "review_id",
        "user_id",
        "dish_id",
        "dishRating",
        "createdAt"
    ]
]

dish_reviews = dish_reviews.rename(
    columns={"dishRating": "rating"}
)

dish_reviews.to_csv(
    OUTPUT_DIR / "user_dish_reviews.csv",
    index=False,
    encoding="utf-8-sig"
)

# =====================================
# 5. RESTAURANT FAVORITES
# =====================================

restaurant_favorites = favorites[
    favorites["entity_type"].astype("string").str.lower()
    == "restaurant"
].copy()

restaurant_favorites = restaurant_favorites.dropna(
    subset=["user_id", "entity_id"]
)

restaurant_favorites = restaurant_favorites.rename(
    columns={"entity_id": "restaurant_id"}
)

restaurant_favorites = restaurant_favorites[
    ["user_id", "restaurant_id"]
].drop_duplicates()

restaurant_favorites.to_csv(
    OUTPUT_DIR / "user_restaurant_favorites.csv",
    index=False,
    encoding="utf-8-sig"
)

# =====================================
# 6. DISH FAVORITES
# =====================================

dish_favorites = favorites[
    favorites["entity_type"].astype("string").str.lower()
    == "dish"
].copy()

dish_favorites = dish_favorites.dropna(
    subset=["user_id", "entity_id"]
)

dish_favorites = dish_favorites.rename(
    columns={"entity_id": "dish_id"}
)

dish_favorites = dish_favorites[
    ["user_id", "dish_id"]
].drop_duplicates()

dish_favorites.to_csv(
    OUTPUT_DIR / "user_dish_favorites.csv",
    index=False,
    encoding="utf-8-sig"
)

# =====================================
# 7. SUMMARY
# =====================================

datasets = {
    "Restaurant reviews": restaurant_reviews,
    "Dish reviews": dish_reviews,
    "Restaurant favorites": restaurant_favorites,
    "Dish favorites": dish_favorites
}

print("\n========== FEEDBACK INTERACTIONS ==========")

for name, df in datasets.items():
    print(f"\n{name}")
    print("Records:", len(df))
    print("Unique users:", df["user_id"].nunique())

print("\nAll four datasets exported successfully!")
