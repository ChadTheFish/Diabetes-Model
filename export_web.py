"""Trains the three CDC models and puts them into model.html.

    python export_web.py

Run this again whenever nhanes_model.py changes, so the web page matches it.
"""
import json
from pathlib import Path

import diabetes_model as base
import nhanes_model as nhanes

PAGE = Path(__file__).parent / "model.html"
START, END = "/*MODELS*/", "/*END MODELS*/"


def export(group):
    features, cutoff = nhanes.FEATURES[group], nhanes.CUTOFFS[group]
    (X, y), (X_test, y_test) = base.split(*nhanes.load_data(group))
    risk, weights, _, stats = nhanes.fit(group, X, y)
    medians = base.find_medians(X, [features.index(n) for n in nhanes.MEASURED])

    # Age squared gets its own mean and spread (see fit in diabetes_model.py).
    mean, spread = stats[-1]
    [(sq_mean, sq_spread)] = base.find_scale([[((r[-1] - mean) / spread) ** 2] for r in X])

    # The starting point (bias) is the score of a person who is average in everything.
    average = [m for m, _ in stats]
    p = risk([average])[0]
    bias = base.math.log(p / (1 - p)) + weights[-1] * sq_mean / sq_spread

    flagged = [q >= cutoff for q in risk(X_test)]
    caught = sum(f and t for f, t in zip(flagged, y_test))
    return {
        "features": features, "cutoff": cutoff, "bias": bias, "weights": weights,
        "mean": average, "spread": [s for _, s in stats],
        "squared": [sq_mean, sq_spread],
        "typical": {features[c]: v for c, v in medians.items()},
        "trained": len(y), "tested": len(y_test), "diabetics": sum(y_test),
        "caught": caught, "falseAlarms": sum(flagged) - caught,
        "auc": round(base.auc(y_test, risk(X_test)), 3),
    }


def main():
    models = {group: export(group) for group in nhanes.FEATURES}
    page = PAGE.read_text(encoding="utf-8")
    before, rest = page.split(START)
    _, after = rest.split(END)
    PAGE.write_text(before + START + json.dumps(models) + END + after,
                    encoding="utf-8", newline="\n")
    print(f"Updated {PAGE.name}")


if __name__ == "__main__":
    main()
