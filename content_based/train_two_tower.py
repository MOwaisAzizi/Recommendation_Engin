"""Train a small two-tower restaurant recommender with PyTorch and export top-5 results.

Run from the project root:
    python content_based/train_two_tower_pytorch.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONTENT_DIR = Path(__file__).resolve().parent
USER_FEATURES_PATH = CONTENT_DIR / "data" / "user_Feature-data.csv"
RESTAURANT_FEATURES_PATH = CONTENT_DIR / "data" / "restaunt_feature_data.csv"
INTERACTIONS_PATH = PROJECT_ROOT / "data" / "processed" / "user_restaurant_interactions.csv"
OUTPUT_PATH = CONTENT_DIR / "data" / "two_tower_top5.csv"

SEED = 42
EMBEDDING_SIZE = 16
HIDDEN_SIZE = 32
EPOCHS = 80
BATCH_SIZE = 128
NEGATIVES_PER_POSITIVE = 3
LEARNING_RATE = 0.01
L2_PENALTY = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def standardize(features: np.ndarray) -> np.ndarray:
    """Standardize each feature column so large count fields do not dominate."""

    mean = features.mean(axis=0, keepdims=True)
    std = features.std(axis=0, keepdims=True)
    return (features - mean) / np.where(std < 1e-8, 1.0, std)


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load model features and keep only interactions represented in both tables."""

    users = pd.read_csv(USER_FEATURES_PATH)
    restaurants = pd.read_csv(RESTAURANT_FEATURES_PATH)
    interactions = pd.read_csv(INTERACTIONS_PATH)
    interactions["last_order_at"] = pd.to_datetime(
        interactions["last_order_at"], utc=True, errors="coerce"
    )
    interactions = interactions.dropna(subset=["last_order_at"])
    interactions = interactions[
        interactions["user_id"].isin(users["user_id"])
        & interactions["restaurant_id"].isin(restaurants["restaurant_id"])
    ].copy()
    return users, restaurants, interactions


def chronological_split(
    interactions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reserve the newest 20% of interaction events as future labels."""

    split_time = interactions["last_order_at"].quantile(0.80)
    train = interactions[interactions["last_order_at"] < split_time].copy()
    test = interactions[interactions["last_order_at"] >= split_time].copy()
    return train, test


def make_examples(
    positives: pd.DataFrame,
    all_restaurant_ids: np.ndarray,
    all_known_pairs: set[tuple[str, str]],
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Create labelled pairs: observed orders are 1; sampled non-orders are 0."""

    rows: list[tuple[str, str, float]] = []
    restaurant_list = all_restaurant_ids.tolist()

    for row in positives[["user_id", "restaurant_id"]].itertuples(index=False):
        user_id, restaurant_id = row
        rows.append((user_id, restaurant_id, 1.0))
        candidates = [
            candidate
            for candidate in restaurant_list
            if (user_id, candidate) not in all_known_pairs
        ]
        if not candidates:
            continue
        count = min(NEGATIVES_PER_POSITIVE, len(candidates))
        for negative_id in rng.choice(candidates, size=count, replace=False):
            rows.append((user_id, negative_id, 0.0))

    return pd.DataFrame(rows, columns=["user_id", "restaurant_id", "label"])


class TwoTowerModel(nn.Module):
    """Learn separate user and restaurant encoders with a dot-product score."""

    def __init__(self, user_dim: int, restaurant_dim: int):
        super().__init__()
        self.user_tower = nn.Sequential(
            nn.Linear(user_dim, HIDDEN_SIZE),
            nn.ReLU(),
            nn.Linear(HIDDEN_SIZE, EMBEDDING_SIZE),
        )
        self.restaurant_tower = nn.Sequential(
            nn.Linear(restaurant_dim, HIDDEN_SIZE),
            nn.ReLU(),
            nn.Linear(HIDDEN_SIZE, EMBEDDING_SIZE),
        )

        # Match the original NumPy model's initialization as closely as possible.
        for tower, input_dim in (
            (self.user_tower, user_dim),
            (self.restaurant_tower, restaurant_dim),
        ):
            #replace the pytorch created waight to control the scal of our waights
            nn.init.normal_(tower[0].weight, mean=0.0, std=np.sqrt(2 / input_dim))
            nn.init.zeros_(tower[0].bias)
            nn.init.normal_(tower[2].weight, mean=0.0, std=np.sqrt(2 / HIDDEN_SIZE))
            nn.init.zeros_(tower[2].bias)

    def forward(
        self,
        user_features: torch.Tensor,
        restaurant_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        user_embedding = self.user_tower(user_features)
        restaurant_embedding = self.restaurant_tower(restaurant_features)
        return user_embedding, restaurant_embedding

    def encode_users(self, features: torch.Tensor) -> torch.Tensor:
        return self.user_tower(features)

    def encode_restaurants(self, features: torch.Tensor) -> torch.Tensor:
        return self.restaurant_tower(features)


def train_model(
    model: TwoTowerModel,
    user_matrix: np.ndarray,
    restaurant_matrix: np.ndarray,
    example_users: np.ndarray,
    example_restaurants: np.ndarray,
    labels: np.ndarray,
) -> None:
    """Train both towers using sampled positive and negative user-restaurant pairs."""

    user_tensor = torch.tensor(user_matrix, dtype=torch.float32, device=DEVICE)
    restaurant_tensor = torch.tensor(
        restaurant_matrix, dtype=torch.float32, device=DEVICE
    )
    dataset = TensorDataset(
        torch.tensor(example_users, dtype=torch.long),
        torch.tensor(example_restaurants, dtype=torch.long),
        torch.tensor(labels, dtype=torch.float32),
    )
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)
    loss_function = nn.BCEWithLogitsLoss()
    scale = np.sqrt(EMBEDDING_SIZE)

    for epoch in range(EPOCHS):
        model.train()
        batch_losses = []

        for batch_users, batch_restaurants, batch_labels in loader:
            batch_users = batch_users.to(DEVICE)
            batch_restaurants = batch_restaurants.to(DEVICE)
            batch_labels = batch_labels.to(DEVICE)

            user_embedding, restaurant_embedding = model(
                user_tensor[batch_users], restaurant_tensor[batch_restaurants]
            )
            logits = (user_embedding * restaurant_embedding).sum(dim=1) / scale

            # Equivalent to the original L2 gradient penalty on weights only.
            l2_loss = 0.5 * L2_PENALTY * sum(
                layer.weight.square().sum()
                for tower in (model.user_tower, model.restaurant_tower)
                for layer in (tower[0], tower[2])
            )
            loss = loss_function(logits, batch_labels) + l2_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch + 1:>3}/{EPOCHS}: loss={np.mean(batch_losses):.4f}")


def get_embeddings(
    model: TwoTowerModel,
    user_matrix: np.ndarray,
    restaurant_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode all users and restaurants and return NumPy arrays for ranking."""

    model.eval()
    with torch.no_grad():
        user_tensor = torch.tensor(
            user_matrix, dtype=torch.float32, device=DEVICE
        )
        restaurant_tensor = torch.tensor(
            restaurant_matrix, dtype=torch.float32, device=DEVICE
        )
        user_embeddings = model.encode_users(user_tensor).cpu().numpy()
        restaurant_embeddings = (
            model.encode_restaurants(restaurant_tensor).cpu().numpy()
        )
    return user_embeddings, restaurant_embeddings


def evaluate_recall_at_five(
    model: TwoTowerModel,
    users: pd.DataFrame,
    restaurants: pd.DataFrame,
    user_matrix: np.ndarray,
    restaurant_matrix: np.ndarray,
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> float:
    """Measure whether each user's later order appears among five suggestions."""

    user_embeddings, restaurant_embeddings = get_embeddings(
        model, user_matrix, restaurant_matrix
    )
    user_index = {user_id: i for i, user_id in enumerate(users["user_id"])}
    restaurant_index = {
        restaurant_id: i
        for i, restaurant_id in enumerate(restaurants["restaurant_id"])
    }
    seen = train.groupby("user_id")["restaurant_id"].agg(set).to_dict()
    relevant = test.groupby("user_id")["restaurant_id"].agg(set).to_dict()

    hits = 0
    total = 0
    for user_id, expected in relevant.items():
        scores = user_embeddings[user_index[user_id]] @ restaurant_embeddings.T
        for restaurant_id in seen.get(user_id, set()):
            scores[restaurant_index[restaurant_id]] = -np.inf
        top_five = set(restaurants.iloc[np.argsort(scores)[-5:]]["restaurant_id"])
        hits += len(top_five & expected)
        total += len(expected)

    return hits / total if total else 0.0


def export_top_five(
    model: TwoTowerModel,
    users: pd.DataFrame,
    restaurants: pd.DataFrame,
    user_matrix: np.ndarray,
    restaurant_matrix: np.ndarray,
    seen_interactions: pd.DataFrame,
) -> None:
    """Score every restaurant for every user and save their five best unseen ones."""

    user_embeddings, restaurant_embeddings = get_embeddings(
        model, user_matrix, restaurant_matrix
    )
    seen = seen_interactions.groupby("user_id")["restaurant_id"].agg(set).to_dict()
    results: list[dict[str, object]] = []

    for index, user_id in enumerate(users["user_id"]):
        scores = user_embeddings[index] @ restaurant_embeddings.T
        allowed = [
            restaurant_index
            for restaurant_index, restaurant_id in enumerate(
                restaurants["restaurant_id"]
            )
            if restaurant_id not in seen.get(user_id, set())
        ]
        top_indices = sorted(allowed, key=lambda item: scores[item], reverse=True)[:5]
        for rank, restaurant_index in enumerate(top_indices, start=1):
            results.append(
                {
                    "user_id": user_id,
                    "rank": rank,
                    "restaurant_id": restaurants.iloc[restaurant_index]["restaurant_id"],
                    "relevance_score": float(scores[restaurant_index]),
                }
            )

    pd.DataFrame(results).to_csv(OUTPUT_PATH, index=False)


def main() -> None:
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)

    users, restaurants, interactions = load_data()
    train, test = chronological_split(interactions)
    print(
        f"Using device: {DEVICE}\n"
        "Note: feature CSVs use all-history aggregates; rebuild user features "
        "at the split time before treating the metric as production-ready."
    )

    known_pairs = set(
        interactions[["user_id", "restaurant_id"]].itertuples(
            index=False, name=None
        )
    )
    examples = make_examples(
        train, restaurants["restaurant_id"].to_numpy(), known_pairs, rng
    )

    user_matrix = standardize(
        users.drop(columns="user_id").to_numpy(dtype=np.float64)
    ).astype(np.float32)
    restaurant_matrix = standardize(
        restaurants.drop(columns="restaurant_id").to_numpy(dtype=np.float64)
    ).astype(np.float32)

    user_index = {user_id: i for i, user_id in enumerate(users["user_id"])}
    restaurant_index = {
        restaurant_id: i
        for i, restaurant_id in enumerate(restaurants["restaurant_id"])
    }
    example_users = np.array(
        [user_index[item] for item in examples["user_id"]], dtype=np.int64
    )
    example_restaurants = np.array(
        [restaurant_index[item] for item in examples["restaurant_id"]],
        dtype=np.int64,
    )
    labels = examples["label"].to_numpy(dtype=np.float32)

    model = TwoTowerModel(
        user_matrix.shape[1], restaurant_matrix.shape[1]
    ).to(DEVICE)
    train_model(
        model,
        user_matrix,
        restaurant_matrix,
        example_users,
        example_restaurants,
        labels,
    )

    recall = evaluate_recall_at_five(
        model, users, restaurants, user_matrix, restaurant_matrix, train, test
    )
    export_top_five(
        model, users, restaurants, user_matrix, restaurant_matrix, interactions
    )
    print(f"Recall@5 on later interactions: {recall:.3f}")
    print(f"Saved top-5 recommendations to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
