"""Isotonic regression (PAVA) and probability calibration from scratch.

A deliberately miscalibrated classifier produces over-confident scores.
Isotonic regression fitted with the Pool Adjacent Violators Algorithm
learns a monotone step function mapping raw scores to calibrated
probabilities.  We compare Brier score, log loss and reliability bins
before and after calibration on held-out data.
Standard library only, fully deterministic.
"""

import math
import random
from typing import List, Optional, Sequence, Tuple

Vector = List[float]


class IsotonicRegressor:
    """Weighted isotonic regression via Pool Adjacent Violators (PAVA).

    Finds non-decreasing fitted values minimising weighted squared error.
    Adjacent blocks that violate monotonicity are pooled into one block
    whose value is their weighted average.
    """

    def __init__(self) -> None:
        self.x_thresholds: List[float] = []   # right edge of each block
        self.y_values: List[float] = []       # fitted value of each block

    def fit(self, x: Sequence[float], y: Sequence[float],
            weights: Optional[Sequence[float]] = None) -> "IsotonicRegressor":
        pairs = sorted(zip(x, y, weights or [1.0] * len(x)))
        # Each block: [weighted y sum, weight sum, max x in block]
        blocks: List[List[float]] = []
        for xi, yi, wi in pairs:
            blocks.append([yi * wi, wi, xi])
            while len(blocks) >= 2:
                prev, curr = blocks[-2], blocks[-1]
                if prev[0] / prev[1] <= curr[0] / curr[1]:
                    break
                merged = [prev[0] + curr[0], prev[1] + curr[1], curr[2]]
                blocks[-2:] = [merged]
        self.x_thresholds = [block[2] for block in blocks]
        self.y_values = [block[0] / block[1] for block in blocks]
        return self

    def predict_one(self, x: float) -> float:
        """Step-function prediction, clamped outside the fitted range."""
        for threshold, value in zip(self.x_thresholds, self.y_values):
            if x <= threshold:
                return value
        return self.y_values[-1]

    def predict(self, x: Sequence[float]) -> Vector:
        return [self.predict_one(v) for v in x]

    @property
    def n_blocks(self) -> int:
        return len(self.y_values)


def sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


def make_scores(n: int, rng: random.Random,
                overconfidence: float = 2.6) -> Tuple[Vector, List[int]]:
    """True probabilities from a latent score; raw score is over-confident.

    The classifier multiplies the true logit by `overconfidence`, so a
    true 70% event is reported as roughly 90% - classic miscalibration.
    """
    raw_scores: Vector = []
    labels: List[int] = []
    for _ in range(n):
        latent = rng.gauss(0.0, 1.4)
        true_prob = sigmoid(latent)
        labels.append(1 if rng.random() < true_prob else 0)
        raw_scores.append(sigmoid(overconfidence * latent))
    return raw_scores, labels


def brier_score(probs: Sequence[float], labels: Sequence[int]) -> float:
    """Mean squared error of probabilistic predictions (lower is better)."""
    return sum((p - y) ** 2 for p, y in zip(probs, labels)) / len(labels)


def log_loss(probs: Sequence[float], labels: Sequence[int]) -> float:
    total = 0.0
    for p, y in zip(probs, labels):
        clipped = min(max(p, 1e-12), 1 - 1e-12)
        total -= y * math.log(clipped) + (1 - y) * math.log(1 - clipped)
    return total / len(labels)


def expected_calibration_error(probs: Sequence[float],
                               labels: Sequence[int],
                               n_bins: int = 10) -> float:
    """ECE: weighted mean |mean prediction - observed frequency| per bin."""
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        members = [(p, y) for p, y in zip(probs, labels)
                   if lo <= p < hi or (b == n_bins - 1 and p == 1.0)]
        if not members:
            continue
        mean_pred = sum(p for p, _ in members) / len(members)
        mean_true = sum(y for _, y in members) / len(members)
        ece += len(members) / len(labels) * abs(mean_pred - mean_true)
    return ece


def reliability_table(probs: Sequence[float], labels: Sequence[int],
                      n_bins: int = 5) -> List[str]:
    """Human-readable reliability rows: bin, count, predicted, observed."""
    rows: List[str] = []
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        members = [(p, y) for p, y in zip(probs, labels)
                   if lo <= p < hi or (b == n_bins - 1 and p == 1.0)]
        if not members:
            rows.append(f"  [{lo:.1f}-{hi:.1f}]  n=   0")
            continue
        mean_pred = sum(p for p, _ in members) / len(members)
        mean_true = sum(y for _, y in members) / len(members)
        rows.append(f"  [{lo:.1f}-{hi:.1f}]  n={len(members):>4}  "
                    f"predicted={mean_pred:.3f}  observed={mean_true:.3f}")
    return rows


def platt_scaling_fit(scores: Vector, labels: List[int],
                      epochs: int = 300, lr: float = 0.5) -> Tuple[float, float]:
    """Simple Platt scaling baseline: sigmoid(a * logit(p) + b) by GD."""
    logits = [math.log(min(max(p, 1e-9), 1 - 1e-9)
                       / (1 - min(max(p, 1e-9), 1 - 1e-9))) for p in scores]
    a, b = 1.0, 0.0
    for _ in range(epochs):
        grad_a = grad_b = 0.0
        for z, y in zip(logits, labels):
            error = sigmoid(a * z + b) - y
            grad_a += error * z
            grad_b += error
        a -= lr * grad_a / len(labels)
        b -= lr * grad_b / len(labels)
    return a, b


def platt_predict(scores: Sequence[float], a: float, b: float) -> Vector:
    out: Vector = []
    for p in scores:
        clipped = min(max(p, 1e-9), 1 - 1e-9)
        out.append(sigmoid(a * math.log(clipped / (1 - clipped)) + b))
    return out


def report(name: str, probs: Vector, labels: List[int]) -> None:
    print(f"{name:<22} Brier={brier_score(probs, labels):.4f}  "
          f"log-loss={log_loss(probs, labels):.4f}  "
          f"ECE={expected_calibration_error(probs, labels):.4f}")


def main() -> None:
    rng = random.Random(42)
    calib_scores, calib_labels = make_scores(1500, rng)
    test_scores, test_labels = make_scores(1500, rng)
    print("Isotonic Regression Calibration Lab")
    print(f"Calibration set: {len(calib_scores)}  Test set: {len(test_scores)}")
    print(f"Positive rate (test): {sum(test_labels) / len(test_labels):.3f}\n")

    # Small PAVA sanity check with a visible monotonicity violation.
    demo = IsotonicRegressor().fit([1, 2, 3, 4, 5], [1, 3, 2, 5, 4])
    print(f"PAVA demo: y=[1,3,2,5,4] -> fitted={demo.predict([1, 2, 3, 4, 5])}")

    isotonic = IsotonicRegressor().fit(calib_scores, calib_labels)
    calibrated = isotonic.predict(test_scores)
    a, b = platt_scaling_fit(calib_scores, calib_labels)
    platt = platt_predict(test_scores, a, b)

    print(f"\nIsotonic blocks learned: {isotonic.n_blocks}")
    print(f"Platt parameters: a={a:.3f}, b={b:.3f} "
          f"(a<1 shrinks over-confident logits)\n")
    report("Raw scores", test_scores, test_labels)
    report("Platt scaling", platt, test_labels)
    report("Isotonic (PAVA)", calibrated, test_labels)

    print("\nReliability table - raw scores:")
    print("\n".join(reliability_table(test_scores, test_labels)))
    print("\nReliability table - isotonic calibrated:")
    print("\n".join(reliability_table(calibrated, test_labels)))
    print("\nCalibration keeps the ranking (AUC) unchanged but makes "
          "'90% confident' actually mean ~90%.")


if __name__ == "__main__":
    main()
