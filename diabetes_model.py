"""Diabetes risk model: logistic regression written from scratch.

    python diabetes_model.py             train the model and show how well it does
    python diabetes_model.py --predict   type in one person's values, get a risk
    python diabetes_model.py --check     score it on 5 different splits (cross-validation)

Data: Pima Indians Diabetes dataset (768 women aged 21+).
A learning project, not a medical tool.
"""
import csv
import math
import random
import statistics
import sys
from pathlib import Path

DATA = Path(__file__).parent / "data" / "diabetes.csv"
FEATURES = ["Pregnancies", "Glucose", "Blood pressure", "Skin thickness",
            "Insulin", "BMI", "Diabetes pedigree", "Age"]
# In these columns a 0 means "not measured": nobody has a BMI of 0.
ZERO_IS_MISSING = [1, 2, 3, 4, 5]
LEARNING_RATE = 0.1
STEPS = 400
# Flag someone at 35% risk instead of 50%: catches more diabetics, but also
# gives more false alarms. Chosen by cross-validation on the training people.
CUTOFF = 0.35


# ---------- data ----------

def load_data():
    with open(DATA, newline="") as f:
        rows = [[float(v) for v in row] for row in csv.reader(f) if row]
    return [r[:-1] for r in rows], [int(r[-1]) for r in rows]


def split(X, y, test_share=0.2, seed=42):
    """Random split that keeps the same share of diabetics in both parts."""
    rng = random.Random(seed)
    train, test = [], []
    for label in (0, 1):
        idx = [i for i, v in enumerate(y) if v == label]
        rng.shuffle(idx)
        cut = round(len(idx) * test_share)
        test += idx[:cut]
        train += idx[cut:]
    pick = lambda idx: ([X[i] for i in idx], [y[i] for i in idx])
    return pick(train), pick(test)


def find_medians(X, columns=ZERO_IS_MISSING):
    return {c: statistics.median(r[c] for r in X if r[c] != 0)
            for c in columns}


def fill_missing(X, medians):
    return [[medians[c] if c in medians and v == 0 else v
             for c, v in enumerate(r)] for r in X]


def find_scale(X):
    """Mean and standard deviation of every column."""
    return [(statistics.mean(c), statistics.pstdev(c)) for c in zip(*X)]


def scale(X, stats):
    """Put every column on the same scale: mean 0, standard deviation 1."""
    return [[(v - m) / s for v, (m, s) in zip(r, stats)] for r in X]


def add_age_squared(X):
    """Risk rises with age and then levels off. A straight line can't show
    that, but age and age squared together can."""
    return [r + [r[-1] ** 2] for r in X]


# ---------- model ----------

def sigmoid(z):
    z = max(-500.0, min(500.0, z))  # avoids overflow in exp
    return 1 / (1 + math.exp(-z))


def predict(X, weights, bias):
    return [sigmoid(bias + sum(w * v for w, v in zip(weights, r))) for r in X]


def log_loss(y, probs):
    eps = 1e-15
    return -statistics.mean(
        math.log(max(p if t else 1 - p, eps)) for t, p in zip(y, probs))


def train(X, y):
    """Gradient descent. Returns weights, bias and the loss along the way."""
    n = len(X)
    weights, bias, history = [0.0] * len(X[0]), 0.0, []
    for step in range(STEPS + 1):
        probs = predict(X, weights, bias)
        if step % 200 == 0:
            history.append((step, log_loss(y, probs)))
        errors = [p - t for p, t in zip(probs, y)]
        for c in range(len(weights)):
            grad = sum(e * r[c] for e, r in zip(errors, X)) / n
            weights[c] -= LEARNING_RATE * grad
        bias -= LEARNING_RATE * sum(errors) / n
    return weights, bias, history


def fit(X, y, missing_columns=ZERO_IS_MISSING):
    """Learn everything from the training people: medians, scale, weights.

    Returns a function that turns raw rows into risks, plus training details.
    """
    medians = find_medians(X, missing_columns)
    stats = find_scale(fill_missing(X, medians))

    def with_age_squared(rows):
        return add_age_squared(scale(fill_missing(rows, medians), stats))

    stats_2 = find_scale(with_age_squared(X))  # the new column needs scaling too

    def prepare(rows):
        return scale(with_age_squared(rows), stats_2)

    weights, bias, history = train(prepare(X), y)
    return (lambda rows: predict(prepare(rows), weights, bias)), weights, history, stats


# ---------- results ----------

def auc(y, probs):
    """Chance that a random diabetic scores above a random non-diabetic."""
    pos = [p for p, t in zip(probs, y) if t]
    neg = [p for p, t in zip(probs, y) if not t]
    wins = sum((a > b) + 0.5 * (a == b) for a in pos for b in neg)
    return wins / (len(pos) * len(neg))


def print_scores(y, probs, cutoff=CUTOFF):
    guess = [int(p >= cutoff) for p in probs]
    tp = sum(g and t for g, t in zip(guess, y))
    print(f"Accuracy  {sum(g == t for g, t in zip(guess, y)) / len(y):.1%}")
    print(f"Precision {tp / max(sum(guess), 1):.1%}  (flagged people who have diabetes)")
    print(f"Recall    {tp / sum(y):.1%}  (diabetics the model caught)")
    print(f"AUC       {auc(y, probs):.3f}  (0.5 = guessing, 1.0 = perfect)")


def cross_validate(X, y, folds=5):
    """Everyone is predicted once, by a model that never saw them."""
    order = sorted(range(len(X)), key=lambda i: y[i])  # keeps folds balanced
    probs = [0.0] * len(X)
    for f in range(folds):
        test = order[f::folds]
        held_out = set(test)
        train_idx = [i for i in range(len(X)) if i not in held_out]
        risk, *_ = fit([X[i] for i in train_idx], [y[i] for i in train_idx])
        for i, p in zip(test, risk([X[i] for i in test])):
            probs[i] = p
    print(f"Cross-validation: {folds} splits, all {len(X)} people")
    print_scores(y, probs)


def report(y, probs, weights, history):
    print("\nLoss while training (should fall smoothly):")
    print("  " + "   ".join(f"step {s}: {l:.3f}" for s, l in history))
    print("First 6 predicted risks: " + "  ".join(f"{p:.1%}" for p in probs[:6]))
    print_scores(y, probs)
    print("Weights:")
    for name, w in sorted(zip(FEATURES + ["Age squared"], weights), key=lambda x: -abs(x[1])):
        print(f"  {name:<18}{w:+.2f}")


def main():
    X, y = load_data()
    if "--check" in sys.argv:
        cross_validate(X, y)
        return

    (X_train, y_train), (X_test, y_test) = split(X, y)
    risk, weights, history, stats = fit(X_train, y_train)

    if "--predict" in sys.argv:
        print("Enter values (0 if you don't know a measurement).")
        person = [float(input(f"  {name}: ")) for name in FEATURES]
        p = risk([person])[0]
        print(f"\nEstimated risk: {p:.0%} ({'flagged' if p >= CUTOFF else 'not flagged'})")
        print("Learning project only, not medical advice.")
        return

    print(f"{len(X_train)} people to train on, {len(X_test)} to test on")
    print(f"Always answering 'no diabetes' would score {1 - sum(y_test) / len(y_test):.1%}")
    print("\nTypical size of each feature before scaling:")
    for name, (m, s) in zip(FEATURES, stats):
        print(f"  {name:<18}average {m:7.2f}   spread {s:6.2f}")

    report(y_test, risk(X_test), weights, history)


if __name__ == "__main__":
    main()
