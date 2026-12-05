# import pandas as pd
# from pathlib import Path

# DATA_DIR = Path("data/raw")

# for filename in ["restaurants.csv", "dishes.csv"]:
#     df = pd.read_csv(DATA_DIR / filename)

#     print(f"\n{'='*50}")
#     print(filename)
#     print("="*50)

#     print("Shape:", df.shape)
#     print("\nColumns:")
#     print(df.columns.tolist())

#     print("\nData types:")
#     print(df.dtypes)

#     print("\nMissing values:")
#     print(df.isna().sum())

#     print("\nSample records:")
#     print(df.head(5).to_string())


# import pandas as pd

# groups = pd.read_csv("data/raw/groups.csv")

# print("Shape:", groups.shape)
# print("\nColumns:", groups.columns.tolist())
# print("\nData types:\n", groups.dtypes)
# print("\nSample records:\n", groups.head(10).to_string())

# import pandas as pd
# import json

# restaurants = pd.read_csv("data/raw/restaurants.csv")
# dishes = pd.read_csv("data/raw/dishes.csv")

# print("RESTAURANT TYPES:")
# print(restaurants["typeV2"].value_counts())

# print("\nRESTAURANT TAGS:")
# tags = restaurants["tags"].dropna().apply(json.loads)
# print(sorted(set(tag for row in tags for tag in row)))

# print("\nSUPPORTED ORDER TYPES:")
# order_types = restaurants["supportedOrderTypes"].dropna().apply(json.loads)
# print(sorted(set(item for row in order_types for item in row)))

# print("\nDISH PRICE EXAMPLE:")
# print(dishes["priceV2"].head(10).to_string(index=False))

# print("\nUNIQUE DISH GROUPS:")
# print("Total groups:", dishes["group"].nunique())

# print("\nDISH RATINGS:")
# print(dishes["averageRating"].describe())

# import pandas as pd
# import json

# dishes = pd.read_csv("data/raw/dishes.csv")

# for i, value in enumerate(dishes["priceV2"].head(5)):
#     print(f"\nDish {i + 1}:")
#     print(json.dumps(json.loads(value), indent=2))

# import pandas as pd
# import json

# dishes = pd.read_csv("data/raw/dishes.csv")

# def extract_prices(value):
#     options = json.loads(value)
#     return [option["amount"] for option in options if option.get("amount") is not None]

# dishes["prices"] = dishes["priceV2"].apply(extract_prices)

# dishes["min_price"] = dishes["prices"].apply(
#     lambda x: min(x) if x else None
# )

# dishes["max_price"] = dishes["prices"].apply(
#     lambda x: max(x) if x else None
# )

# dishes["price_options_count"] = dishes["prices"].apply(len)

# print("Price options distribution:")
# print(dishes["price_options_count"].value_counts().sort_index())

# print("\nMinimum price statistics:")
# print(dishes["min_price"].describe())

# print("\nMaximum price statistics:")
# print(dishes["max_price"].describe())

# print("\nMultiple price examples:")
# print(
#     dishes[dishes["price_options_count"] > 1][
#         ["dish_id", "prices", "min_price", "max_price"]
#     ].head(10).to_string(index=False)
# )

# print("Zero minimum prices:")
# print((dishes["min_price"] == 0).sum())

# print("\nZero maximum prices:")
# print((dishes["max_price"] == 0).sum())

# print("\nDishes with prices above 5000:")
# print(
#     dishes[dishes["max_price"] > 5000][
#         ["dish_id", "prices", "min_price", "max_price"]
#     ].to_string(index=False)
# )



# print("\nDishes with prices below 0:----------------------------------")
# # Dishes with zero prices
# zero_price = dishes[
#     (dishes["min_price"] == 0) |
#     (dishes["max_price"] == 0)
# ]

# print("ZERO-PRICE DISHES:")
# print(
#     zero_price[
#         ["dish_id", "restaurantId", "group",
#          "prices", "min_price", "max_price"]
#     ].to_string(index=False)
# )

# # Dishes with prices above 5000
# high_price = dishes[dishes["max_price"] > 5000]

# print("\nHIGH-PRICE DISHES:")
# print(
#     high_price[
#         ["dish_id", "restaurantId", "group",
#          "prices", "min_price", "max_price"]
#     ].to_string(index=False)
# )

