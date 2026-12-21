"""Evaluate the two-tower recommender over five reproducible random splits."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


CONTENT_DIR = Path(__file__).resolve().parent
OUTPUT_PATH = CONTENT_DIR / "artifacts" / "two_tower_random_split_metrics.csv"

TRAIN_FRACTION = 0.8
SPLIT_SEEDS = (42, 43, 44, 45, 46)


def random_split(
    interactions: pd.DataFrame,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return a reproducible 80/20 row-level random split."""

    if len(interactions) < 2:
        raise ValueError("At least two interactions are required to split.")

    shuffled = interactions.sample(frac=1.0, random_state=seed)
    split_index = int(len(shuffled) * TRAIN_FRACTION)
    split_index = min(max(split_index, 1), len(shuffled) - 1)

    return (
        shuffled.iloc[:split_index].copy(),
        shuffled.iloc[split_index:].copy(),
    )


def main() -> None:
    import torch

    from content_based.train_two_tower_pytorch import (
        DEVICE,
        DEFAULT_MODEL_CONFIG,
        TwoTowerModel,
        evaluate_model,
        fit_standard_scaler,
        load_data,
        make_examples,
        train_model,
    )

    users, restaurants, interactions = load_data()
    user_matrix, _ = fit_standard_scaler(users, "user_id")
    restaurant_matrix, _ = fit_standard_scaler(restaurants, "restaurant_id")

    user_index = {
        value: index for index, value in enumerate(users.user_id)
    }
    restaurant_index = {
        value: index
        for index, value in enumerate(restaurants.restaurant_id)
    }
    restaurant_ids = restaurants.restaurant_id.to_numpy()

    results: list[dict[str, float | int]] = []

    for split_number, seed in enumerate(SPLIT_SEEDS, start=1):
        np.random.seed(seed)
        torch.manual_seed(seed)
        train, test = random_split(interactions, seed)

        known_pairs = set(
            train[["user_id", "restaurant_id"]].itertuples(
                index=False,
                name=None,
            )
        )
        examples = make_examples(
            train,
            restaurant_ids,
            known_pairs,
            np.random.default_rng(seed),
        )

        model = TwoTowerModel(
            user_matrix.shape[1],
            restaurant_matrix.shape[1],
            **DEFAULT_MODEL_CONFIG,
        ).to(DEVICE)
        train_model(
            model,
            user_matrix,
            restaurant_matrix,
            np.array([user_index[value] for value in examples.user_id]),
            np.array([
                restaurant_index[value]
                for value in examples.restaurant_id
            ]),
            examples.label.to_numpy(dtype=np.float32),
        )

        metrics = evaluate_model(
            model,
            users,
            restaurants,
            user_matrix,
            restaurant_matrix,
            train,
            test,
        )
        result = {
            "split": split_number,
            "seed": seed,
            "train_interactions": len(train),
            "test_interactions": len(test),
            **metrics.to_dict(),
        }
        results.append(result)
        print(
            f"Split {split_number} (seed={seed}): "
            f"Precision@5={metrics.precision_at_k:.4f}, "
            f"Recall@5={metrics.recall_at_k:.4f}, "
            f"NDCG@5={metrics.ndcg_at_k:.4f}, "
            f"evaluated_users={metrics.evaluated_users}"
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(OUTPUT_PATH, index=False)

    result_frame = pd.DataFrame(results)
    print(
        "Mean across splits: "
        f"Precision@5={result_frame['precision_at_k'].mean():.4f}, "
        f"Recall@5={result_frame['recall_at_k'].mean():.4f}, "
        f"NDCG@5={result_frame['ndcg_at_k'].mean():.4f}"
    )
    print(f"Per-split metrics saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
