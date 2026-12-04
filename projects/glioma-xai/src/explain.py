"""Explain GBM probabilities, validate additivity, and retain local evidence."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from .data_processing import (
    DEMO, FEATURES, GENES, GENDER, RACE, EXPLANATIONS, TABLES, SEED, save_figure, save_json,
)
from .train_models import gbm_probability


def gbm_shap_array(raw, base, n_records, n_encoded, classes):
    position = int(np.flatnonzero(classes == 1).item())
    if isinstance(raw, list):
        values = np.asarray(raw[position])
    else:
        raw = np.asarray(raw)
        if raw.shape == (n_records, n_encoded, len(classes)):
            values = raw[:, :, position]
        else:
            raise ValueError(f"Unexpected TreeExplainer shape for binary forest: {raw.shape}")
    if values.shape != (n_records, n_encoded):
        raise ValueError(f"Unexpected GBM attribution shape: {values.shape}")
    return values, float(np.asarray(base).reshape(-1)[position])


def explain_model(model, train, test, interventional):
    transform, forest = model.named_steps["prep"], model.named_steps["forest"]
    encoded = transform.transform(test[FEATURES])
    bg = train.sample(n=min(100, len(train)), random_state=SEED)
    background = transform.transform(bg[FEATURES])
    output = gbm_probability(model, test[FEATURES])
    # The generic SHAP check is not available for every model output.
    setting = (dict(data=background, feature_perturbation="interventional", model_output="probability")
               if interventional else dict(feature_perturbation="tree_path_dependent", model_output="raw"))
    explainer = shap.TreeExplainer(forest, **setting)
    raw = explainer.shap_values(encoded, check_additivity=False)
    values, base = gbm_shap_array(raw, explainer.expected_value, *encoded.shape, forest.classes_)
    error = float(np.max(np.abs(base + values.sum(axis=1) - output)))
    if error > 1e-5 or not np.isfinite(error):
        raise ValueError(f"GBM predict_proba reconstruction error {error:.8g}")

    encoded_values = pd.DataFrame(values, columns=transform.get_feature_names_out(), index=test.index)
    grouped = pd.DataFrame(index=test.index)
    for col in [f for f in FEATURES if f in encoded_values or f in {"Gender", "Race"}]:
        if col in encoded_values:
            grouped[col] = encoded_values[col]
        else:
            grouped[col] = encoded_values.loc[:, encoded_values.columns.str.startswith(col + "_")].sum(axis=1)
    assert np.allclose(base + grouped.sum(axis=1), output, atol=1e-5, rtol=0)

    return grouped, {
        "positive_class": 1, "output": "predict_proba(GBM)", "baseline": base,
        "max_abs_reconstruction_error": error, "background_n": len(bg) if "data" in setting else None,
        "background_sample_ids": bg.index.tolist() if "data" in setting else [],
        "perturbation": setting["feature_perturbation"], "tree_explainer_output": setting["model_output"],
        "shap_version": shap.__version__, "encoded_features": list(encoded_values.columns),
    }


def global_plots(grouped, test):
    importance = (grouped.abs().mean() * 100).sort_values(ascending=False)
    importance.rename("mean_abs_shap_pp").to_csv(TABLES / "shap_importance_model_b.csv", index_label="feature")
    direction_rows = []
    for gene in GENES:
        for status in (0, 1):
            selected = grouped.loc[test[gene].eq(status), gene] * 100
            direction_rows.append({"gene": gene, "mutated": status, "n": len(selected),
                                   "mean_shap_pp": selected.mean(), "median_shap_pp": selected.median(),
                                   "positive_fraction": selected.gt(0).mean()})
    direction = pd.DataFrame(direction_rows)
    direction.to_csv(TABLES / "shap_mutation_directions.csv", index=False)

    shown = importance.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.15, 4.25), layout="constrained")
    bars = ax.barh(shown.index.str.replace("Age_at_diagnosis", "Age"), shown,
                   color=["#557494" if feature in {"Age", "Gender", "Race"} else "#287E87"
                          for feature in shown.index.str.replace("Age_at_diagnosis", "Age")])
    ax.bar_label(bars, padding=4, fmt="%.2f", fontsize=11)
    ax.set(xlabel="평균 |SHAP| (%p)", xlim=(0, shown.max() * 1.23))
    save_figure(fig, "shap_importance_model_b")

    # Color is meaningful for age and binary mutation status. Demographic
    # categories remain in the grouped importance and local explanations.
    plotted = [f for f in importance.index if f not in {"Gender", "Race"}][:9]
    explanation = shap.Explanation(values=grouped[plotted].to_numpy() * 100,
                                   data=test[plotted].to_numpy(),
                                   feature_names=["Age" if f in DEMO else f for f in plotted])
    np.random.seed(SEED)
    ax = shap.plots.beeswarm(explanation, max_display=len(plotted), show=False, plot_size=(7.15, 4.5),
                            color_bar_label="특성 값 (나이 / 변이 0·1)")
    if ax is None:
        ax = plt.gca()
    ax.set_xlabel("GBM 예측 확률에 대한 기여도 (%p)")
    save_figure(ax.figure, "shap_beeswarm_model_b")
    return importance, direction


def local_plot(sample, model_name, values, test, base, case_type):
    features = values.columns.tolist()
    row = test.loc[sample]
    data = [GENDER[row[f]] if f == "Gender" else RACE[row[f]] if f == "Race"
            else round(row[f], 2) if f == "Age_at_diagnosis" else int(row[f]) for f in features]
    explanation = shap.Explanation(values=values.loc[sample].to_numpy() * 100, base_values=base * 100,
                                   data=np.asarray(data, dtype=object),
                                   feature_names=["Age" if f == "Age_at_diagnosis" else f for f in features])
    shap.plots.waterfall(explanation, max_display=7, show=False)
    fig = plt.gcf()
    fig.set_size_inches(7.65, 4.2)
    plt.gca().set_xlabel("GBM 예측 확률 (%)", labelpad=13)
    save_figure(fig, f"shap_waterfall_{case_type}_{model_name[-1].lower()}")
    return [{"case_type": case_type, "sample": sample, "model": model_name, "feature": f,
             "feature_value": value, "shap_pp": float(values.loc[sample, f] * 100)}
            for f, value in zip(features, data)]


def explain_all(models, train, test, cases):
    failure = None
    for interventional in (True, False):
        results, validations = {}, {}
        try:
            for name in ("Model A", "Model B"):
                results[name], validations[name] = explain_model(models[name], train, test, interventional)
        except (ValueError, NotImplementedError) as exc:
            if not interventional:
                raise
            failure = f"{name}: {exc}"
        else:
            break
    for name, values in results.items():
        validations[name]["shared_fallback_reason"] = failure
        values.to_csv(EXPLANATIONS / f"shap_values_{name[-1].lower()}.csv")
    save_json(EXPLANATIONS / "shap_validation.json", validations)

    importance, direction = global_plots(results["Model B"], test)
    local = []
    for tag, sample in cases.items():
        for model_name, values in results.items():
            base = validations[model_name]["baseline"]
            local.extend(local_plot(sample, model_name, values, test, base, tag))
    pd.DataFrame(local).to_csv(EXPLANATIONS / "selected_case_contributions.csv", index=False)
    return validations, importance, direction
