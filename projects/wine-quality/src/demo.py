"""Fit standardized logistic regression to an artificial wine dataset."""
import csv
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "wine.csv"
FEATURES = ("alcohol", "volatile_acidity", "sulphates")


def main():
    with EXAMPLE.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    features = [[float(row[key]) for key in FEATURES] for row in rows]
    labels = [int(float(row["quality"]) >= 6) for row in rows]
    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.3, random_state=42, stratify=labels
    )
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("logistic", LogisticRegression(max_iter=5000, random_state=42)),
    ])
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    scores = model.predict_proba(x_test)[:, 1]
    print(f"train={len(y_train)} test={len(y_test)}")
    print(f"Accuracy={accuracy_score(y_test, predicted):.3f} "
          f"F1={f1_score(y_test, predicted, zero_division=0):.3f} "
          f"ROC-AUC={roc_auc_score(y_test, scores):.3f}")
    print("Confusion matrix (rows=actual, columns=predicted, order=0,1)")
    print(confusion_matrix(y_test, predicted, labels=[0, 1]))
    for name, coefficient in zip(FEATURES, model.named_steps["logistic"].coef_[0]):
        print(f"{name}: standardized coefficient = {coefficient:.3f}")


if __name__ == "__main__":
    main()
