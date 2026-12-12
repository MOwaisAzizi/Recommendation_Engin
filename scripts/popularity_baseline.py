
"""Build and evaluate a temporal restaurant-popularity recommendation baseline."""

from math import log2
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_ORDERS_CSV_PATH = PROJECT_ROOT / "data" / "raw" / "orders.csv"
PROCESSED_DATA_DIRECTORY = PROJECT_ROOT / "data" / "processed"

POPULARITY_RANKING_OUTPUT_PATH = (
    PROCESSED_DATA_DIRECTORY / "restaurant_popularity_baseline.csv"
)
USER_RECOMMENDATIONS_OUTPUT_PATH = (
    PROCESSED_DATA_DIRECTORY / "restaurant_recommendations_baseline.csv"
)

TRAINING_DATA_FRACTION = 0.8
NUMBER_OF_RECOMMENDATIONS = 10


def load_valid_completed_orders() -> pd.DataFrame:
    """Load completed orders and clean the fields required for recommendations."""

    orders_dataframe = pd.read_csv(
        RAW_ORDERS_CSV_PATH,
        usecols=[
            "order_id",
            "user_id",
            "restaurant_id",
            "status",
            "createdAt",
        ],
        dtype={
            "order_id": "string",
            "user_id": "string",
            "restaurant_id": "string",
            "status": "string",
        },
    )

    completed_orders_dataframe = orders_dataframe.loc[
        orders_dataframe["status"].str.strip().str.lower().eq("completed")
    ].copy()

    completed_orders_dataframe["createdAt"] = pd.to_datetime(
        completed_orders_dataframe["createdAt"],
        errors="coerce",
        utc=True,
    )

    completed_orders_dataframe = completed_orders_dataframe.dropna(
        subset=[
            "order_id",
            "user_id",
            "restaurant_id",
            "createdAt",
        ]
    )

    for identifier_column in ["order_id", "user_id", "restaurant_id"]:
        completed_orders_dataframe[identifier_column] = (
            completed_orders_dataframe[identifier_column].str.strip()
        )

    return completed_orders_dataframe


def main() -> None:

    completed_orders_dataframe = load_valid_completed_orders()

    completed_orders_dataframe = (
        completed_orders_dataframe.sort_values(
            ["createdAt", "order_id"],
            kind="mergesort",
        )
        .reset_index(drop=True)
    )

    training_split_index = int(
        len(completed_orders_dataframe) * TRAINING_DATA_FRACTION
    )

    if (
        training_split_index == 0
        or training_split_index == len(completed_orders_dataframe)
    ):
        raise ValueError(
            "At least two valid completed orders are required for an 80/20 split."
        )

    training_orders_dataframe = completed_orders_dataframe.iloc[
        :training_split_index
    ]

    testing_orders_dataframe = completed_orders_dataframe.iloc[
        training_split_index:
    ]

    # Section 1: Calculate restaurant popularity using training data.

    restaurant_popularity_dataframe = (
        training_orders_dataframe.groupby("restaurant_id")
        .agg(
            completed_orders=("order_id", "nunique"),
            unique_users=("user_id", "nunique"),
        )
        .reset_index()
        .sort_values(
            ["completed_orders", "unique_users", "restaurant_id"],
            ascending=[False, False, True],
        )
        .reset_index(drop=True)
    )

    # restaurant_popularity_dataframe.to_csv(
    #     POPULARITY_RANKING_OUTPUT_PATH,
    #     index=False,
    # )

    # Section 2: Prepare user history and testing data.

    restaurant_completed_order_counts = (
        restaurant_popularity_dataframe
        .set_index("restaurant_id")["completed_orders"]
        .to_dict()
    )

    restaurants_previously_ordered_by_user = (
        training_orders_dataframe
        .groupby("user_id")["restaurant_id"]
        .agg(set)
        .to_dict()
    )

    restaurants_ordered_by_user_in_test = (
        testing_orders_dataframe
        .groupby("user_id")["restaurant_id"]
        .agg(set)
        .to_dict()
    )

    restaurants_ranked_by_popularity = (
        restaurant_popularity_dataframe["restaurant_id"].tolist()
    )

    training_restaurant_catalog = set(
        restaurants_ranked_by_popularity
    )

    # Section 3: Initialize recommendation and evaluation results.

    user_recommendation_rows = []

    precision_at_k_scores = []
    recall_at_k_scores = []
    ndcg_at_k_scores = []

    restaurants_recommended_to_any_user = set()

    new_restaurants_ordered_in_test = set()

    new_test_restaurants_missing_from_training_catalog = set()

    # Section 4: Generate recommendations and evaluate each user.

    for user_id, test_restaurant_ids in (
        restaurants_ordered_by_user_in_test.items()
    ):

        previously_ordered_restaurant_ids = (
            restaurants_previously_ordered_by_user.get(user_id, set())
        )

        relevant_restaurant_ids = (
            test_restaurant_ids - previously_ordered_restaurant_ids
        )
        # {R1, R2, ...}
        #restaurant ids that ordered from the test set but not in the training set

        if not relevant_restaurant_ids:
            continue

        new_restaurants_ordered_in_test.update(
            relevant_restaurant_ids
        )

        new_test_restaurants_missing_from_training_catalog.update(
            relevant_restaurant_ids - training_restaurant_catalog
        )
        #restaurant ids that are in the test set but not in the training set(restaurants that have thier first order in test set )

        recommended_restaurant_ids = [
            restaurant_id for restaurant_id in restaurants_ranked_by_popularity
            if restaurant_id not in previously_ordered_restaurant_ids
        ][:NUMBER_OF_RECOMMENDATIONS]

        restaurants_recommended_to_any_user.update(
            recommended_restaurant_ids
        )

        # Calculate hits and discounted cumulative gain.

        relevant_recommendation_count = 0
        discounted_cumulative_gain = 0.0

        for recommendation_rank, restaurant_id in enumerate(
            recommended_restaurant_ids,
            start=1,
        ):

            is_relevant_recommendation = (
                restaurant_id in relevant_restaurant_ids
            )

            if is_relevant_recommendation:
                relevant_recommendation_count += 1

                discounted_cumulative_gain += (
                    1.0 / log2(recommendation_rank + 1)
                )

            user_recommendation_rows.append(
                {
                    "user_id": user_id,
                    "rank": recommendation_rank,
                    "restaurant_id": restaurant_id,
                    "training_completed_orders": int(
                        restaurant_completed_order_counts[restaurant_id]
                    ),
                }
            )

        # Calculate ideal DCG for this user.

        ideal_relevant_recommendation_count = min(
            len(relevant_restaurant_ids),
            NUMBER_OF_RECOMMENDATIONS,
        )

        ideal_discounted_cumulative_gain = sum(
            1.0 / log2(recommendation_rank + 1)
            for recommendation_rank in range(
                1,
                ideal_relevant_recommendation_count + 1,
            )
        )

        # Calculate evaluation metrics.
        precision_at_k_scores.append(
            relevant_recommendation_count / NUMBER_OF_RECOMMENDATIONS
        )

        recall_at_k_scores.append(
            relevant_recommendation_count / len(relevant_restaurant_ids)
        )

        ndcg_at_k_scores.append(
            discounted_cumulative_gain / ideal_discounted_cumulative_gain
            if ideal_discounted_cumulative_gain
            else 0.0
        )

    # Section 5: Save user recommendations.

    user_recommendations_dataframe = pd.DataFrame(
        user_recommendation_rows,
        columns=[
            "user_id",
            "rank",
            "restaurant_id",
            "training_completed_orders",
        ],
    )

    # user_recommendations_dataframe.to_csv(
    #     USER_RECOMMENDATIONS_OUTPUT_PATH,
    #     index=False,
    # )

    # Section 6: Print evaluation results.

    number_of_evaluated_users = len(precision_at_k_scores)

    print("Restaurant popularity baseline")
    print(f"Completed orders used: {len(completed_orders_dataframe)}")
    print(f"Training orders: {len(training_orders_dataframe)}")
    print(f"Test orders: {len(testing_orders_dataframe)}")
    print(
        "First test order date:",
        testing_orders_dataframe["createdAt"].min(),
    )
    print(f"Training restaurants: {len(training_restaurant_catalog)}")
    print(f"Users evaluated: {number_of_evaluated_users}")
    print(
        "Novel test restaurants:",
        len(new_restaurants_ordered_in_test),
    )
    print(
        "Novel test restaurants absent from training catalog:",
        len(new_test_restaurants_missing_from_training_catalog),
    )

    if number_of_evaluated_users:
        print(
            f"Precision@{NUMBER_OF_RECOMMENDATIONS}: "
            f"{sum(precision_at_k_scores) / number_of_evaluated_users:.4f}"
        )

        print(
            f"Recall@{NUMBER_OF_RECOMMENDATIONS}: "
            f"{sum(recall_at_k_scores) / number_of_evaluated_users:.4f}"
        )

        print(
            f"NDCG@{NUMBER_OF_RECOMMENDATIONS}: "
            f"{sum(ndcg_at_k_scores) / number_of_evaluated_users:.4f}"
        )

    else:
        print("No users had a novel restaurant in the test period.")

    recommendation_catalog_coverage = (
        len(restaurants_recommended_to_any_user)
        / len(training_restaurant_catalog)
        if training_restaurant_catalog
        else 0.0
    )

    print(f"Catalog coverage: {recommendation_catalog_coverage:.4f}")
    print(f"Popularity ranking: {POPULARITY_RANKING_OUTPUT_PATH}")
    print(f"User recommendations: {USER_RECOMMENDATIONS_OUTPUT_PATH}")


if __name__ == "__main__":
    PROCESSED_DATA_DIRECTORY.mkdir(parents=True, exist_ok=True)
    main()
