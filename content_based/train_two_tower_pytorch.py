
"""Train and evaluate the two-tower recommender, then save its reusable artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from content_based.two_tower_helper import (
    DEFAULT_MODEL_CONFIG,
    TwoTowerModel,
    export_top_five,
    fit_standard_scaler,
    get_embeddings,
)
from content_based.evaluation import (
    RankingMetrics,
    chronological_split,
    evaluate_rankings,
    relevant_items_by_user,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONTENT_DIR = Path(__file__).resolve().parent

USER_FEATURES_PATH = CONTENT_DIR / "data" / "user_Feature-data.csv"
RESTAURANT_FEATURES_PATH = CONTENT_DIR / "data" / "restaunt_feature_data.csv"
INTERACTIONS_PATH = (
    PROJECT_ROOT / "data" / "processed" / "user_restaurant_interactions.csv"
)
FEEDBACK_PATH = PROJECT_ROOT / "data" / "processed" / "user_restaurant_feedback.csv"

ARTIFACT_DIR = CONTENT_DIR / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "two_tower_model.pt"
PREPROCESSING_PATH = ARTIFACT_DIR / "two_tower_preprocessing.json"
OUTPUT_PATH = CONTENT_DIR / "data" / "two_tower_top5.csv"
METRICS_PATH = CONTENT_DIR / "artifacts" / "two_tower_metrics.json"

SEED = 42
EPOCHS = 80
BATCH_SIZE = 128
NEGATIVES_PER_POSITIVE = 3
LEARNING_RATE = 0.01
L2_PENALTY = 1e-4

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    users = pd.read_csv(USER_FEATURES_PATH)
    restaurants = pd.read_csv(RESTAURANT_FEATURES_PATH)
    interactions = pd.read_csv(INTERACTIONS_PATH)

    interactions["last_order_at"] = pd.to_datetime(
        interactions["last_order_at"],
        utc=True,
        errors="coerce",
    )

    interactions = interactions.dropna(subset=["last_order_at"])

    interactions = interactions[
        interactions.user_id.isin(users.user_id)
        & interactions.restaurant_id.isin(restaurants.restaurant_id)
    ].copy()

    return users, restaurants, interactions


def make_examples(
    positives: pd.DataFrame,
    restaurant_ids: np.ndarray,
    known_pairs: set[tuple[str, str]],
    rng: np.random.Generator,
    feedback: pd.DataFrame | None = None,
) -> pd.DataFrame:

    rows = []

    if feedback is None:
        training_rows = positives[["user_id", "restaurant_id"]].assign(
            label=1.0, sample_weight=1.0
        )
    else:
        training_rows = feedback

    for user_id, restaurant_id, label, weight in training_rows[
        ["user_id", "restaurant_id", "label", "sample_weight"]
    ].itertuples(index=False):

        rows.append((user_id, restaurant_id, float(label), float(weight)))

        candidates = [
            candidate
            for candidate in restaurant_ids
            if (user_id, candidate) not in known_pairs
        ]

        if candidates:
            negative_ids = rng.choice(
                candidates,
                size=min(NEGATIVES_PER_POSITIVE, len(candidates)),
                replace=False,
            )

            for negative_id in negative_ids:
                rows.append((user_id, negative_id, 0.0, 1.0))

    return pd.DataFrame(
        rows,
        columns=["user_id", "restaurant_id", "label", "sample_weight"],
    )


def train_model(
    model: TwoTowerModel,
    users: np.ndarray,
    restaurants: np.ndarray,
    example_users: np.ndarray,
    example_restaurants: np.ndarray,
    labels: np.ndarray,
    sample_weights: np.ndarray | None = None,
) -> None:

    dataset = TensorDataset(
        torch.tensor(example_users),
        torch.tensor(example_restaurants),
        torch.tensor(labels),
        torch.tensor(
            sample_weights if sample_weights is not None else np.ones(len(labels)),
        ),
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    loss_function = nn.BCEWithLogitsLoss(reduction="none")

    user_tensor = torch.tensor(users, device=DEVICE)
    restaurant_tensor = torch.tensor(restaurants, device=DEVICE)

    scale = np.sqrt(DEFAULT_MODEL_CONFIG["embedding_size"])

    for epoch in range(EPOCHS):
        model.train()
        losses = []

        for user_i, restaurant_i, labels_i, weights_i in loader:

            user_embedding, restaurant_embedding = model(
                user_tensor[user_i.to(DEVICE)],
                restaurant_tensor[restaurant_i.to(DEVICE)],
            )

            l2 = 0.5 * L2_PENALTY * sum(
                layer.weight.square().sum()
                for tower in (
                    model.user_tower,
                    model.restaurant_tower,
                )
                for layer in (tower[0], tower[2])
            )

            logits = (
                (user_embedding * restaurant_embedding).sum(dim=1)
                / scale
            )
#find the lost based on the label and prediction of model
            loss = (
                loss_function(
                logits,
                labels_i.to(DEVICE),
                ) * weights_i.to(DEVICE)
            ).mean() + l2

#backdrop evalute each effect of lost on the result and change the waigts
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            losses.append(loss.item())

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(
                f"Epoch {epoch + 1:>3}/{EPOCHS}: "
                f"loss={np.mean(losses):.4f}"
            )


def evaluate_model(
    model: TwoTowerModel,
    users: pd.DataFrame,
    restaurants: pd.DataFrame,
    user_matrix: np.ndarray,
    restaurant_matrix: np.ndarray,
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> RankingMetrics:

    user_embeddings, restaurant_embeddings = get_embeddings(
        model,
        user_matrix,
        restaurant_matrix,
        DEVICE,
    )

    user_index = {
        value: i
        for i, value in enumerate(users.user_id)
    }

    restaurant_index = {
        value: i
        for i, value in enumerate(restaurants.restaurant_id)
    }

    seen = (
        train.groupby("user_id")
        .restaurant_id.agg(set)
        .to_dict()
    )

    relevant = relevant_items_by_user(train, test)
    rankings: dict[str, list[str]] = {}

    for user_id in relevant:

        scores = (
            user_embeddings[user_index[user_id]]
            @ restaurant_embeddings.T
        )

        for restaurant_id in seen.get(user_id, set()):
            scores[restaurant_index[restaurant_id]] = -np.inf

        top_indices = np.argsort(scores)[-5:][::-1]
        rankings[user_id] = restaurants.iloc[top_indices].restaurant_id.tolist()

    return evaluate_rankings(rankings, relevant, k=5)


def main() -> None:
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    users, restaurants, interactions = load_data()

    train, test = chronological_split(interactions, "last_order_at")

    if not FEEDBACK_PATH.exists():
        raise FileNotFoundError(
            f"Build feedback first by running: python scripts/build_user_restaurant_feedback.py ({FEEDBACK_PATH})"
        )
    feedback = pd.read_csv(FEEDBACK_PATH)
    feedback = feedback[
        feedback.user_id.isin(users.user_id)
        & feedback.restaurant_id.isin(restaurants.restaurant_id)
    ].copy()
    train_pairs = train[["user_id", "restaurant_id"]].drop_duplicates()
    training_feedback = train_pairs.merge(
        feedback,
        on=["user_id", "restaurant_id"], how="left",
    )
    training_feedback["label"] = training_feedback["label"].fillna(1.0)
    training_feedback["sample_weight"] = training_feedback["sample_weight"].fillna(1.0)

    user_matrix, user_params = fit_standard_scaler(
        users,
        "user_id",
    )

    restaurant_matrix, restaurant_params = fit_standard_scaler(
        restaurants,
        "restaurant_id",
    )

    known_pairs = set(
        training_feedback[
            ["user_id", "restaurant_id"]
        ].itertuples(index=False, name=None)
    )

    examples = make_examples(
        training_feedback,
        restaurants.restaurant_id.to_numpy(),
        known_pairs,
        np.random.default_rng(SEED),
        training_feedback,
    )

    user_index = {
        value: i
        for i, value in enumerate(users.user_id)
    }

    restaurant_index = {
        value: i
        for i, value in enumerate(restaurants.restaurant_id)
    }

    model = TwoTowerModel(
        user_matrix.shape[1],
        restaurant_matrix.shape[1],
        **DEFAULT_MODEL_CONFIG,
    ).to(DEVICE)

    train_model(
        model,
        user_matrix,
        restaurant_matrix,
        np.array([
            user_index[value]
            for value in examples.user_id
        ]),
        np.array([
            restaurant_index[value]
            for value in examples.restaurant_id
        ]),
        examples.label.to_numpy(dtype=np.float32),
        examples.sample_weight.to_numpy(dtype=np.float32),
    )

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    torch.save(
        model.state_dict(),
        MODEL_PATH,
    )

    PREPROCESSING_PATH.write_text(
        json.dumps(
            {
                "user": user_params,
                "restaurant": restaurant_params,
                "model_config": DEFAULT_MODEL_CONFIG,
            },
            indent=2,
        ),
        encoding="utf-8",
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

    export_top_five(
        model,
        users,
        restaurants,
        user_matrix,
        restaurant_matrix,
        interactions,
        str(OUTPUT_PATH),
        DEVICE,
    )

    METRICS_PATH.write_text(
        json.dumps(metrics.to_dict(), indent=2), encoding="utf-8"
    )

    print(
        f"Precision@5: {metrics.precision_at_k:.3f}\n"
        f"Recall@5: {metrics.recall_at_k:.3f}\n"
        f"NDCG@5: {metrics.ndcg_at_k:.3f}\n"
        f"Evaluated users: {metrics.evaluated_users}\n"
        f"Saved model to: {MODEL_PATH}\n"
        f"Saved preprocessing to: {PREPROCESSING_PATH}\n"
        f"Saved recommendations to: {OUTPUT_PATH}\n"
        f"Saved metrics to: {METRICS_PATH}"
    )


if __name__ == "__main__":
    main()
