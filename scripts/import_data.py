
import os
import csv
import json
from pathlib import Path
from datetime import datetime, date

from bson import ObjectId
from pymongo import MongoClient

# ==========================================
# 1. CONFIGURATION
# ==========================================

MONGODB_URI = "mongodb://prod_user:mizban_prod456456@46.202.178.59:27017?authSource=prod_mizban&readPreference=primary&appname=MongoDB%20Compass&directConnection=true&ssl=false"
DB_NAME = "prod_mizban"

if not MONGODB_URI:
    raise ValueError("MONGODB_URI is missing")

OUTPUT_DIR = Path("data/raw")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

COLLECTIONS = {
    "users": "users",
    "restaurants": "restaurants",
    "dishes": "dishes",
    "orders": "orders",
    "reviews": "reviews",
    "groups": "groups",
}

# ==========================================
# 2. DATABASE CONNECTION
# ==========================================

def get_collection(name):
    """Get a collection using the configured collection name."""

    return db[COLLECTIONS[name]]


client = MongoClient(MONGODB_URI)
db = client[DB_NAME]

client.admin.command("ping")

print(f"Connected to MongoDB database: {DB_NAME}")

print("\n========== DATABASE DIAGNOSTICS ==========")

users_collection = get_collection("users")

print("Database:", db.name)
print("Collection:", users_collection.full_name)

print("MongoDB user count:", users_collection.count_documents({}))

print(
    "User documents returned:",
    len(list(users_collection.find({}, {"_id": 1})))
)

print("==========================================\n")

# ==========================================
# 3. HELPER FUNCTIONS
# ==========================================

def get_value(document, path, default=None):
    """Get a nested MongoDB field using dot notation."""

    value = document

    for key in path.split("."):
        if not isinstance(value, dict):
            return default

        value = value.get(key)

        if value is None:
            return default

    return value


def serialize(value):
    """Convert MongoDB and Python values into CSV-safe values."""

    if isinstance(value, ObjectId):
        return str(value)

    if isinstance(value, (datetime, date)):
        return value.isoformat()

    if isinstance(value, dict):
        return json.dumps(
            value,
            default=serialize,
            ensure_ascii=False
        )

    if isinstance(value, (list, tuple)):
        return json.dumps(
            value,
            default=serialize,
            ensure_ascii=False
        )

    if value is None:
        return ""

    return value


def extract_fields(document, fields):
    """Extract selected fields, including nested fields."""

    result = {}

    for field in fields:
        result[field] = serialize(
            get_value(document, field)
        )

    return result


def export_csv(filename, rows, columns):
    """Write rows into a CSV file."""

    filepath = OUTPUT_DIR / filename

    with open(
        filepath,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=columns,
            extrasaction="ignore"
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"Exported {len(rows)} records: {filepath}")




def extract_coordinates(location):
    """Extract GeoJSON coordinates from a location object."""

    if not location:
        return None

    geo = location.get("coordinates")

    if not isinstance(geo, dict):
        return None

    return geo.get("coordinates")


# ==========================================
# 4. ONLINE ORDERING DATA FILTER
# ==========================================

def get_online_ordering_restaurant_ids():
    """Get IDs of restaurants with online ordering enabled."""

    return {
        restaurant["_id"]
        for restaurant in get_collection("restaurants").find(
            {"hasOnlineOrdering": True},
            {"_id": 1}
        )
    }


def get_online_ordering_dish_ids(restaurant_ids):
    """Get IDs of dishes belonging to online-ordering restaurants."""

    return {
        dish["_id"]
        for dish in get_collection("dishes").find(
            {"restaurantId": {"$in": list(restaurant_ids)}},
            {"_id": 1}
        )
    }


# ==========================================
# 5. EXPORT USERS
# ==========================================

def export_users(
    online_restaurant_ids,
    online_dish_ids
):

    fields = [
        "_id",
        "createdAt",
        "gender",
        "dateOfBirth",
    ]

    rows = []
    favorites = []
    user_addresses = []

    for user in get_collection("users").find({}):

        row = extract_fields(user, fields)
        row["user_id"] = row.pop("_id")
        rows.append(row)

        # Extract saved addresses
        for address in user.get("addresses", []):

            user_addresses.append({
                "user_id": str(user["_id"]),
                "address_id": serialize(address.get("_id")),
                "coordinates": serialize(
                    extract_coordinates(address)
                ),
            })

        # Extract favorite restaurants
        for restaurant_id in user.get("favoriteRestaurant", []):

            if restaurant_id in online_restaurant_ids:

                favorites.append({
                    "user_id": str(user["_id"]),
                    "entity_type": "restaurant",
                    "entity_id": serialize(restaurant_id),
                })

        # Extract favorite dishes
        for dish_id in user.get("favoriteDishes", []):

            if dish_id in online_dish_ids:

                favorites.append({
                    "user_id": str(user["_id"]),
                    "entity_type": "dish",
                    "entity_id": serialize(dish_id),
                })

    export_csv(
        "users.csv",
        rows,
        [
            "user_id",
            "createdAt",
            "gender",
            "dateOfBirth",
        ]
    )

    export_csv(
        "user_addresses.csv",
        user_addresses,
        ["user_id", "address_id", "coordinates"]
    )

    export_csv(
        "favorites.csv",
        favorites,
        ["user_id", "entity_type", "entity_id"]
    )


# ==========================================
# 6. EXPORT RESTAURANTS
# ==========================================

def export_restaurants():

    fields = [
        "_id",
        "city",
        "typeV2",
        "rating",
        "tags",
        "isFeatured",
        "supportedOrderTypes",
        "deliveryZoneId",
        "createdAt",
        "wilsonScore",
    ]

    rows = []

    for restaurant in get_collection("restaurants").find({
        "hasOnlineOrdering": True
    }):

        row = extract_fields(restaurant, fields)

        row["restaurant_id"] = row.pop("_id")

        row["coordinates"] = serialize(
            extract_coordinates(restaurant.get("location"))
        )

        rows.append(row)

    columns = [
        "restaurant_id",
        "city",
        "typeV2",
        "rating",
        "tags",
        "isFeatured",
        "supportedOrderTypes",
        "deliveryZoneId",
        "coordinates",
        "createdAt",
        "wilsonScore",
    ]

    export_csv("restaurants.csv", rows, columns)


# ==========================================
# 7. EXPORT DISHES
# ==========================================

def export_dishes(online_restaurant_ids):

    fields = [
        "_id",
        "restaurantId",
        "group",
        "priceV2",
        "averageRating",
        "createdAt",
    ]

    rows = []

    for dish in get_collection("dishes").find({
        "restaurantId": {"$in": list(online_restaurant_ids)}
    }):

        row = extract_fields(dish, fields)
        row["dish_id"] = row.pop("_id")

        rows.append(row)

    columns = [
        "dish_id",
        "restaurantId",
        "group",
        "priceV2",
        "averageRating",
        "createdAt",
    ]

    export_csv("dishes.csv", rows, columns)


# ==========================================
# 8. EXPORT ORDERS
# ==========================================

def export_orders(online_restaurant_ids):

    order_fields = [
        "_id",
        "user",
        "restaurant",
        "status",
        "orderType",
        "createdAt",
        "completedAt",
        "canceledAt",
        "confirmedAt",
        "isVirtual",
    ]

    order_rows = []
    item_rows = []

    for order in get_collection("orders").find({
        "restaurant": {"$in": list(online_restaurant_ids)}
    }):

        order_row = extract_fields(order, order_fields)

        order_row["order_id"] = order_row.pop("_id")
        order_row["user_id"] = order_row.pop("user")
        order_row["restaurant_id"] = order_row.pop("restaurant")

        order_rows.append(order_row)

        # Extract nested items into separate rows
        for item in order.get("items", []):

            item_rows.append({
                "order_id": str(order["_id"]),
                "user_id": serialize(order.get("user")),
                "restaurant_id": serialize(order.get("restaurant")),
                "dish_id": serialize(item.get("dish")),
                "quantity": serialize(item.get("quantity")),
                "price": serialize(item.get("price")),
            })

    export_csv(
        "orders.csv",
        order_rows,
        [
            "order_id",
            "user_id",
            "restaurant_id",
            "status",
            "orderType",
            "createdAt",
            "completedAt",
            "canceledAt",
            "confirmedAt",
            "isVirtual",
        ]
    )

    export_csv(
        "order_items.csv",
        item_rows,
        [
            "order_id",
            "user_id",
            "restaurant_id",
            "dish_id",
            "quantity",
            "price",
        ]
    )


# ==========================================
# 9. EXPORT REVIEWS
# ==========================================

def export_reviews(
    online_restaurant_ids,
    online_dish_ids
):

    fields = [
        "_id",
        "user",
        "restaurant",
        "dish",
        "reviewType",
        "ratingAverage",
        "dishRating",
        "createdAt",
    ]

    rows = []

    for review in get_collection("reviews").find({
        "$or": [
            {"restaurant": {"$in": list(online_restaurant_ids)}},
            {"dish": {"$in": list(online_dish_ids)}}
        ]
    }):

        row = extract_fields(review, fields)

        row["review_id"] = row.pop("_id")
        row["user_id"] = row.pop("user")
        row["restaurant_id"] = row.pop("restaurant")
        row["dish_id"] = row.pop("dish")

        rows.append(row)

    columns = [
        "review_id",
        "user_id",
        "restaurant_id",
        "dish_id",
        "reviewType",
        "ratingAverage",
        "dishRating",
        "createdAt",
    ]

    export_csv("reviews.csv", rows, columns)


# ==========================================
# 10. EXPORT GROUPS
# ==========================================

def export_groups(online_restaurant_ids):

    fields = [
        "_id",
        "restaurant",
        "createdAt",
    ]

    rows = []

    for group in get_collection("groups").find({
        "restaurant": {"$in": list(online_restaurant_ids)}
    }):

        row = extract_fields(group, fields)

        row["group_id"] = row.pop("_id")
        row["restaurant_id"] = row.pop("restaurant")

        rows.append(row)

    export_csv(
        "groups.csv",
        rows,
        [
            "group_id",
            "restaurant_id",
            "order",
            "createdAt",
        ]
    )


# ==========================================
# 11. RUN ALL EXPORTS
# ==========================================

def main():

    try:

        print("\nStarting Mizban data export...\n")

        online_restaurant_ids = get_online_ordering_restaurant_ids()

        online_dish_ids = get_online_ordering_dish_ids(
            online_restaurant_ids
        )

        print(
            f"Online-ordering restaurants: "
            f"{len(online_restaurant_ids)}"
        )

        print(
            f"Dishes belonging to those restaurants: "
            f"{len(online_dish_ids)}"
        )

        export_users(
            online_restaurant_ids,
            online_dish_ids
        )

        export_restaurants()
        export_dishes(online_restaurant_ids)
        export_orders(online_restaurant_ids)

        export_reviews(
            online_restaurant_ids,
            online_dish_ids
        )

        export_groups(online_restaurant_ids)

        print("\n================================")
        print("ALL EXPORTS COMPLETED")
        print("================================")

        print(f"Output directory: {OUTPUT_DIR.resolve()}")
        
        
        

    finally:
        client.close()


if __name__ == "__main__":
    main()
