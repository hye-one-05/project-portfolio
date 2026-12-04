"""Evaluate classifiers, compare paired decisions, and save the evidence."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score, roc_curve,
)

from .data_processing import FEATURES, LABELS, MODEL_COLORS, SEED, TABLES, save_figure
from .train_models import estimators, gbm_probability, MODEL_NAMES


def scores(y, pred, prob):
    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision_GBM": precision_score(y, pred, pos_label=1, zero_division=0),
        "recall_GBM": recall_score(y, pred, pos_label=1, zero_division=0),
        "precision_LGG": precision_score(y, pred, pos_label=0, zero_division=0),
        "recall_LGG": recall_score(y, pred, pos_label=0, zero_division=0),
        "macro_f1": f1_score(y, pred, average="macro", labels=[0, 1], zero_division=0),
        "roc_auc": roc_auc_score(y, prob),
    }


def cross_validate_models(train, folds):
    rows = []
    for fold, (fit_idx, val_idx) in enumerate(folds, start=1):
        fit, val = train.iloc[fit_idx], train.iloc[val_idx]
        for name, estimator in estimators().items():
            model = clone(estimator).fit(fit[FEATURES], fit.Grade)
            pred = model.predict(val[FEATURES])
            p = gbm_probability(model, val[FEATURES])
            rows.append({"model": name, "fold": fold, "n_train": len(fit), "n_validation": len(val),
                         **scores(val.Grade, pred, p)})
    cv = pd.DataFrame(rows)
    cv.to_csv(TABLES / "cross_validation_folds.csv", index=False)
    cv.groupby("model")[list(scores(train.Grade, train.Grade, train.Grade))].agg(
        ["mean", "std"]
    ).to_csv(TABLES / "cross_validation_summary.csv")
    return cv


def compare_patients(test, predictions):
    table = pd.DataFrame({"actual": test.Grade}, index=test.index)
    for key in ("A", "B"):
        prediction, prob = predictions[f"Model {key}"]
        table[f"p_GBM_{key}"] = prob
        table[f"pred_{key}"] = prediction
        table[f"correct_{key}"] = prediction == test.Grade
    table["delta_p_GBM"] = table.p_GBM_B - table.p_GBM_A
    table["abs_delta_p_GBM"] = table.delta_p_GBM.abs()
    table["change"] = np.select(
        [~table.correct_A & table.correct_B, table.correct_A & ~table.correct_B, table.correct_A],
        ["improved", "worsened", "both_correct"], default="both_wrong",
    )
    table.to_csv(TABLES / "patient_prediction_comparison.csv")
    transitions = pd.crosstab(table.actual.map(LABELS), table.change).reindex(
        columns=["both_correct", "both_wrong", "improved", "worsened"], fill_value=0
    )
    transitions.loc["Total"] = transitions.sum()
    transitions.to_csv(TABLES / "prediction_transitions.csv")
    ranked = table.sort_values("abs_delta_p_GBM", ascending=False, kind="stable")
    cases = {}
    for tag, eligible in [
        ("largest_change", ranked),
        ("improved", ranked.loc[ranked.change.eq("improved")]),
        ("worsened", ranked.loc[ranked.change.eq("worsened")]),
    ]:
        if len(eligible):
            cases[tag] = eligible.index[0]
    selected = pd.DataFrame([{"selection": tag, "sample": case_id, **table.loc[case_id].to_dict()}
                             for tag, case_id in cases.items()])
    selected.to_csv(TABLES / "selected_cases.csv", index=False)
    return table, transitions, cases


def subgroup_outputs(train, test, patients):
    cohorts = {
        "actual_label": test.Grade.map(LABELS),
        "age": pd.Series(np.where(test.Age_at_diagnosis < train.Age_at_diagnosis.median(),
                                 "below training median", "at or above training median"), index=test.index),
        "gender_code": test.Gender,
        "race_code": test.Race,
    }
    rows = []
    for dimension, labels in cohorts.items():
        for group, ids in labels.groupby(labels).groups.items():
            sample = patients.loc[ids]
            rows.append({"dimension": dimension, "group": group, "n": len(sample),
                         "improved": int(sample.change.eq("improved").sum()),
                         "worsened": int(sample.change.eq("worsened").sum()),
                         "accuracy_A": sample.correct_A.mean(), "accuracy_B": sample.correct_B.mean()})
    pd.DataFrame(rows).to_csv(TABLES / "exploratory_subgroup_transitions.csv", index=False)


def evaluate_final(models, train, test):
    records, y = test[FEATURES], test.Grade
    predictions = {name: (model.predict(records), gbm_probability(model, records))
                   for name, model in models.items()}
    metrics = pd.DataFrame({name: scores(y, *output) for name, output in predictions.items()}).T
    delta = metrics.loc["Model B"] - metrics.loc["Model A"]
    metrics.loc["B minus A"] = delta
    metrics.to_csv(TABLES / "holdout_metrics.csv", index_label="model")
    patients, transitions, cases = compare_patients(test, predictions)
    if not np.isclose(delta.accuracy, (transitions.loc["Total", "improved"] -
                                      transitions.loc["Total", "worsened"]) / len(test)):
        raise ValueError("Paired transitions must account for the accuracy difference.")
    subgroup_outputs(train, test, patients)
    plot_evaluation(y, predictions, metrics)
    return metrics, patients, transitions, cases


def plot_evaluation(y, predictions, metrics):
    fig, ax = plt.subplots(figsize=(7.6, 3.8), layout="constrained")
    shown = metrics.loc[MODEL_NAMES, ["macro_f1", "roc_auc", "recall_GBM"]].T
    shown.index = ["Macro F1", "ROC-AUC", "GBM 재현율"]
    shown.plot.bar(ax=ax, color=MODEL_COLORS, width=0.76, rot=0)
    for container in ax.containers:
        ax.bar_label(container, labels=[f"{b.get_height():.2f}" for b in container], padding=3, fontsize=10)
    ax.set(ylim=(0, 1.12), ylabel="테스트 점수 (0~1)")
    ax.legend(frameon=False, loc="upper left", ncol=3)
    save_figure(fig, "model_performance")

    fig, ax = plt.subplots(figsize=(5.6, 4.1), layout="constrained")
    for (name, (_, prob)), color in zip(predictions.items(), MODEL_COLORS):
        fpr, tpr, _ = roc_curve(y, prob)
        ax.plot(fpr, tpr, lw=2, color=color, label=f"{name} ({metrics.loc[name, 'roc_auc']:.3f})")
    ax.set(xlabel="위양성률", ylabel="GBM 재현율", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(frameon=False, loc="lower right")
    save_figure(fig, "roc_curves")

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), layout="constrained", sharey=True)
    all_counts = []
    for ax, (name, (pred, _)) in zip(axes, predictions.items()):
        matrix = confusion_matrix(y, pred, labels=[0, 1])
        image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=y.value_counts().max())
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                        color="white" if matrix[i, j] > y.value_counts().max() * 0.55 else "#172533",
                        fontsize=15, weight="bold")
                all_counts.append((name, LABELS[i], LABELS[j], matrix[i, j]))
        ax.set(xticks=[0, 1], xticklabels=list(LABELS.values()), yticks=[0, 1],
               yticklabels=list(LABELS.values()), xlabel="예측 레이블", title=name)
    axes[0].set_ylabel("실제 레이블")
    fig.colorbar(image, ax=axes, label="환자 수 (명)", shrink=0.8)
    save_figure(fig, "confusion_matrices")
    pd.DataFrame(all_counts, columns=["model", "actual", "prediction", "count"]).to_csv(
        TABLES / "confusion_matrices.csv", index=False
    )
