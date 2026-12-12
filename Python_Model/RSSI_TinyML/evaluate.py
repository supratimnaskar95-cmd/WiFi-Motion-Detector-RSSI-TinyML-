"""5-fold stratified cross-validation and baseline comparison for motion_dataset.csv."""

import numpy as np
import pandas as pd


FEATURES = [
    "average_change",
    "max_change",
    "high_change_count",
    "very_high_count",
    "burst_count",
]


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, z)


def train_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = 800,
    lr: float = 0.03,
    seed: int = 42,
) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0.0, np.sqrt(2.0 / 5), size=(5, 8))
    b1 = np.zeros(8)
    W2 = rng.normal(0.0, np.sqrt(2.0 / 8), size=(8, 4))
    b2 = np.zeros(4)
    W3 = rng.normal(0.0, np.sqrt(1.0 / 4), size=(4, 1))
    b3 = np.zeros(1)

    n = len(X_train)
    y_col = y_train.reshape(-1, 1)

    for _ in range(epochs):
        z1 = X_train @ W1 + b1
        a1 = relu(z1)
        z2 = a1 @ W2 + b2
        a2 = relu(z2)
        z3 = a2 @ W3 + b3
        y_hat = sigmoid(z3)

        dz3 = (y_hat - y_col) / n
        dW3 = a2.T @ dz3
        db3 = dz3.sum(axis=0)

        da2 = dz3 @ W3.T
        dz2 = da2 * (z2 > 0)
        dW2 = a1.T @ dz2
        db2 = dz2.sum(axis=0)

        da1 = dz2 @ W2.T
        dz1 = da1 * (z1 > 0)
        dW1 = X_train.T @ dz1
        db1 = dz1.sum(axis=0)

        W3 -= lr * dW3
        b3 -= lr * db3
        W2 -= lr * dW2
        b2 -= lr * db2
        W1 -= lr * dW1
        b1 -= lr * db1

    return W1, b1, W2, b2, W3, b3


def predict_mlp(X: np.ndarray, weights: tuple[np.ndarray, ...]) -> np.ndarray:
    W1, b1, W2, b2, W3, b3 = weights
    a1 = relu(X @ W1 + b1)
    a2 = relu(a1 @ W2 + b2)
    probs = sigmoid(a2 @ W3 + b3).ravel()
    return (probs > 0.5).astype(int)


def stratified_k_folds(y: np.ndarray, k: int = 5, seed: int = 42) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    pos_splits = np.array_split(pos_idx, k)
    neg_splits = np.array_split(neg_idx, k)
    return [np.concatenate([pos_splits[i], neg_splits[i]]) for i in range(k)]


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int]:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    acc = (tp + tn) / len(y_true)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn, "acc": acc, "prec": prec, "rec": rec, "f1": f1}


def main() -> None:
    df = pd.read_csv("motion_dataset.csv")
    X = df[FEATURES].to_numpy(dtype=np.float64)
    y = (df["label"] == "MOTION").to_numpy(dtype=int)

    folds = stratified_k_folds(y, k=5, seed=42)
    oof_preds = np.zeros_like(y)

    for test_idx in folds:
        train_mask = np.ones(len(y), dtype=bool)
        train_mask[test_idx] = False

        mean = X[train_mask].mean(axis=0)
        std = X[train_mask].std(axis=0)
        std[std == 0] = 1.0

        X_train = (X[train_mask] - mean) / std
        X_test = (X[test_idx] - mean) / std

        weights = train_mlp(X_train, y[train_mask])
        oof_preds[test_idx] = predict_mlp(X_test, weights)

    mlp_m = compute_metrics(y, oof_preds)
    maj_m = compute_metrics(y, np.ones_like(y))
    rule_preds = (df["high_change_count"].to_numpy() >= 1).astype(int)
    rule_m = compute_metrics(y, rule_preds)

    print(f"Dataset: {len(y)} samples ({int(y.sum())} MOTION, {int((y == 0).sum())} NO_MOTION)")
    print(
        f"5-Fold CV MLP (5->8->4->1): Acc={mlp_m['acc']*100:.1f}%, "
        f"Prec={mlp_m['prec']*100:.1f}%, Rec={mlp_m['rec']*100:.1f}%, F1={mlp_m['f1']*100:.1f}% "
        f"(TP={mlp_m['tp']}, TN={mlp_m['tn']}, FP={mlp_m['fp']}, FN={mlp_m['fn']})"
    )
    print(f"Majority-Class Baseline (always MOTION): Acc={maj_m['acc']*100:.1f}%")
    print(f"Single-Feature Rule (high_change_count >= 1): Acc={rule_m['acc']*100:.1f}%, F1={rule_m['f1']*100:.1f}%")


if __name__ == "__main__":
    main()