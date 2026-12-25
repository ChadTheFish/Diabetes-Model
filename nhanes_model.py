"""Second diabetes model: same method, more people (CDC NHANES 2005-2010).

    python nhanes_model.py             pick women, men or both; see how well it does
    python nhanes_model.py --predict   pick a group, type in one person's values, get a risk

You can also name the group directly:  python nhanes_model.py men --predict

Differences from diabetes_model.py:
  - glucose and insulin are FASTING values, not 2 hours after a sugar drink
  - no diabetes pedigree score, but a yes/no family history question instead
  - extra clues: waist, upper blood pressure, HDL cholesterol, triglycerides
  - it predicts who HAS diagnosed diabetes, not who will develop it
A learning project, not a medical tool.
"""
import csv
import sys

import diabetes_model as base
import nhanes_data

MEASURED = ["Glucose", "Blood pressure", "Skin thickness", "Insulin", "BMI",
            "Waist", "Upper blood pressure", "HDL cholesterol", "Triglycerides"]
# Each group gets its own model. Age must stay last (fit() squares it).
FEATURES = {
    "women": ["Pregnancies", *MEASURED, "Family history", "Age"],
    "men": [*MEASURED, "Family history", "Age"],
    "both": ["Sex", *MEASURED, "Family history", "Age"],
}
# Flag someone at or above this risk. Chosen by cross-validation on the
# training people, to catch about 8 in 10 diabetics.
CUTOFFS = {"women": 0.18, "men": 0.18, "both": 0.18}


def load_data(group):
    if not nhanes_data.OUTPUT.exists():
        nhanes_data.build()
    with open(nhanes_data.OUTPUT, newline="") as f:
        rows = list(csv.DictReader(f))
    if group != "both":
        rows = [r for r in rows if (r["Sex"] == "1") == (group == "men")]
    X = [[float(r[name]) for name in FEATURES[group]] for r in rows]
    return X, [int(r["Diabetes"]) for r in rows]


def fit(group, X, y):
    # In the measured columns a 0 means "not measured".
    missing = [FEATURES[group].index(name) for name in MEASURED]
    return base.fit(X, y, missing)


def pick_group():
    for group in FEATURES:
        if group in sys.argv:
            return group
    while True:
        answer = input("Women, men or both? ").strip().lower()
        if answer in FEATURES:
            return answer
        print("Please type women, men or both.")


# Questions answered with a word: the first choice counts as 0, the second as 1.
CHOICES = {
    "Sex": ("Sex", "woman", "man"),
    "Family history": ("Has a parent, brother or sister had diabetes?", "no", "yes"),
}
UNITS = {"Glucose": "mg/dL", "Blood pressure": "lower number", "Skin thickness": "mm",
         "Insulin": "uU/mL", "Waist": "cm", "HDL cholesterol": "mg/dL",
         "Triglycerides": "mg/dL"}


def ask(name):
    if name not in CHOICES:
        unit = f" ({UNITS[name]})" if name in UNITS else ""
        while True:
            try:
                return float(input(f"  {name}{unit}: "))
            except ValueError:
                print("  Please type a number.")
    question, zero, one = CHOICES[name]
    while True:
        answer = input(f"  {question} ({zero} or {one}): ").strip().lower()
        if answer in (zero, one):
            return float(answer == one)
        print(f"  Please type {zero} or {one}.")


def main():
    group = pick_group()
    features, cutoff = FEATURES[group], CUTOFFS[group]
    X, y = load_data(group)
    (X_train, y_train), (X_test, y_test) = base.split(X, y)
    risk, weights, _, _ = fit(group, X_train, y_train)

    if "--predict" in sys.argv:
        print("Enter values (0 if you don't know a measurement).")
        print("Glucose and insulin must be fasting values.")
        p = risk([[ask(name) for name in features]])[0]
        print(f"\nEstimated risk: {p:.0%} ({'flagged' if p >= cutoff else 'not flagged'})")
        print("Learning project only, not medical advice.")
        return

    print(f"Group: {group}")
    print(f"{len(X_train)} people to train on, {len(X_test)} to test on")
    print(f"Always answering 'no diabetes' would score {1 - sum(y_test) / len(y_test):.1%}\n")
    base.print_scores(y_test, risk(X_test), cutoff)
    print("Weights:")
    for name, w in sorted(zip(features + ["Age squared"], weights), key=lambda x: -abs(x[1])):
        print(f"  {name:<21}{w:+.2f}")


if __name__ == "__main__":
    main()
