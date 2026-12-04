"""Repeated grouped experiments on the existing, frozen TCGA split."""
from hashlib import sha256
from itertools import combinations
import json

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from .data_processing import DEMO, EXPLANATIONS, FEATURES, GENES, MODELS, PROCESSED, RAW, SEED, TABLES, save_json
from .evaluate import scores
from .explain import explain_model
from .train_models import forest, gbm_probability

SIZES = (1, 3, 5, 10)
REPEATS = (SEED, SEED + 1, SEED + 2)
MARGIN = 0.02
METRICS = ("roc_auc", "macro_f1", "balanced_accuracy")
ABLATIONS = ("No_IDH1", "No_next_gene", "No_second_next_gene")
SUMMARY = TABLES / "experiment_summary.csv"


def locked_inputs():
    audit = json.loads((TABLES / "data_audit.json").read_text(encoding="utf-8"))
    for name, expected in audit["sha256"].items():
        if sha256((RAW / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Official input changed: {name}")
    data = pd.read_csv(PROCESSED / "analysis_data.csv", index_col="sample", float_precision="round_trip")
    split = pd.read_csv(PROCESSED / "split_assignments.csv", index_col="sample")
    if not data.index.equals(split.index) or len(data) != audit["analysis_shape"][0]:
        raise ValueError("Frozen data and split no longer align.")
    train, test = data.loc[split.split.eq("train")], data.loc[split.split.eq("test")]
    groups = split.profile_group
    assert len(train) == 671 and len(test) == 168 and data.index.is_unique
    assert not set(groups.loc[train.index]) & set(groups.loc[test.index])
    return train, test, groups


def fit_model(fit, features):
    model = forest(features) if features else DummyClassifier(strategy="most_frequent")
    model.fit(fit[FEATURES], fit.Grade)
    return model


def model_scores(model, part):
    return scores(part.Grade, model.predict(part[FEATURES]), gbm_probability(model, part[FEATURES]))


def shap_rank(values):
    # Use a deterministic tie-break in rare low-prevalence genes.
    ranking = values[GENES].abs().mean().rename("importance").rename_axis("gene").reset_index()
    return ranking.sort_values(["importance", "gene"], ascending=[False, True]).gene.tolist()


def feature_sets(ranked):
    alternate = [gene for gene in ranked if gene != "IDH1"]
    removed = dict(zip(ABLATIONS, ("IDH1", alternate[0], alternate[1])))
    subsets = {"M0": [], "M1": DEMO, "M2": GENES, "M3": FEATURES}
    subsets.update({f"Top{k}": DEMO + ranked[:k] for k in SIZES})
    subsets.update({model: [f for f in FEATURES if f != removed_gene]
                    for model, removed_gene in removed.items()})
    return subsets, removed


def repeated_experiments(train, groups):
    evaluations, rankings, stability, validation, membership = [], [], [], [], []
    for repeat, seed in enumerate(REPEATS, 1):
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        for fold, (i, j) in enumerate(splitter.split(train, train.Grade, groups.loc[train.index]), 1):
            fit, val = train.iloc[i], train.iloc[j]
            assert fit.Grade.nunique() == val.Grade.nunique() == 2
            assert not set(groups.loc[fit.index]) & set(groups.loc[val.index])
            tag = {"repeat": repeat, "fold": fold, "split_seed": seed}
            membership.extend({**tag, "sample": sample} for sample in val.index)

            full = fit_model(fit, FEATURES)
            selection_values, train_check = explain_model(full, fit, fit, interventional=False)
            ranked = shap_rank(selection_values)
            rankings.extend({**tag, "gene": gene, "selection_rank": rank,
                             "train_mean_abs_shap_pp": selection_values[gene].abs().mean() * 100}
                            for rank, gene in enumerate(ranked, 1))
            subsets, removed = feature_sets(ranked)
            for model, features in subsets.items():
                estimator = full if model == "M3" else fit_model(fit, features)
                evaluations.append({**tag, "model": model, "n_fit": len(fit), "n_val": len(val),
                                    "genes": "|".join(f for f in features if f in GENES),
                                    "removed_gene": removed.get(model, ""),
                                    **model_scores(estimator, val)})

            # Validation-fold SHAP is a measurement, never used for selecting genes.
            measured, val_check = explain_model(full, fit, val, interventional=False)
            validation.append({**tag, "baseline": val_check["baseline"],
                               "train_reconstruction_error": train_check["max_abs_reconstruction_error"],
                               "val_reconstruction_error": val_check["max_abs_reconstruction_error"]})
            absolute = measured[GENES].abs().mean() * 100
            rank = absolute.rank(method="average", ascending=False)
            top = set(shap_rank(measured)[:5])
            for gene in GENES:
                masks = [val[gene].eq(status) for status in (0, 1)]
                stability.append({**tag, "gene": gene, "rank": rank[gene], "top5": gene in top,
                                  "mean_abs_shap_pp": absolute[gene],
                                  **{f"n_{s}": int(mask.sum()) for s, mask in enumerate(masks)},
                                  **{f"mean_shap_{s}_pp": measured.loc[mask, gene].mean() * 100
                                     for s, mask in enumerate(masks)}})
            print(f"Repeated CV {repeat}/3, fold {fold}/5", flush=True)
    rows = pd.DataFrame(evaluations)
    pd.DataFrame(rankings).to_csv(TABLES / "fold_training_gene_ranks.csv", index=False)
    pd.DataFrame(validation).to_csv(TABLES / "fold_shap_additivity.csv", index=False)
    pd.DataFrame(membership).to_csv(TABLES / "repeated_validation_membership.csv", index=False)
    rows.to_csv(TABLES / "repeated_fold_scores.csv", index=False)
    return rows, pd.DataFrame(stability)


def summarize_stability(fold_values):
    fold_values.to_csv(TABLES / "feature_stability_folds.csv", index=False)
    st = fold_values.groupby("gene").agg(
        mean_abs_shap_pp=("mean_abs_shap_pp", "mean"),
        sd_abs_shap_pp=("mean_abs_shap_pp", "std"),
        mean_rank=("rank", "mean"), sd_rank=("rank", "std"),
        min_rank=("rank", "min"), max_rank=("rank", "max"),
        top5_folds=("top5", "sum"), folds=("rank", "size"),
    )
    for status in (0, 1):
        direction = fold_values[f"mean_shap_{status}_pp"]
        for label, condition in (("available", direction.notna()), ("positive", direction.gt(0)),
                                 ("negative", direction.lt(0)), ("zero", direction.eq(0))):
            st[f"{label}_folds_when_{status}"] = condition.groupby(fold_values.gene).sum()
    st = st.sort_values(["mean_rank", "mean_abs_shap_pp"], ascending=[True, False])
    st.to_csv(TABLES / "feature_stability.csv")
    ranks = fold_values.pivot(index=["repeat", "fold"], columns="gene", values="rank")
    pair_rows = [{"fold_a": f"{a[0]}.{a[1]}", "fold_b": f"{b[0]}.{b[1]}",
                  "same_repeat": a[0] == b[0],
                  "spearman_rho": float(spearmanr(ranks.loc[a], ranks.loc[b]).statistic)}
                 for a, b in combinations(ranks.index, 2)]
    pairs = pd.DataFrame(pair_rows)
    pairs.to_csv(TABLES / "shap_fold_rank_correlations.csv", index=False)
    return st, ranks, pairs


def paired_auc_bootstrap(y, a, b, n_bootstrap=10000):
    """Resample shared patients within each label, preserving the class counts."""
    y, a, b = map(np.asarray, (y, a, b))
    pos, neg = y == 1, y == 0

    def comparisons(prob):
        delta = prob[pos, None] - prob[None, neg]
        return np.where(delta > 0, 1.0, np.where(delta == 0, 0.5, 0.0))

    matrix = comparisons(b) - comparisons(a)
    delta = roc_auc_score(y, b) - roc_auc_score(y, a)
    np.testing.assert_allclose(matrix.mean(), delta, atol=1e-12)
    rng = np.random.default_rng(SEED)
    n_pos, n_neg = matrix.shape
    wp = rng.multinomial(n_pos, np.full(n_pos, 1 / n_pos), size=n_bootstrap)
    wn = rng.multinomial(n_neg, np.full(n_neg, 1 / n_neg), size=n_bootstrap)
    draws = ((wp @ matrix) * wn).sum(axis=1) / (n_pos * n_neg)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    pd.DataFrame({"delta_auc": draws}).to_csv(TABLES / "paired_auc_bootstrap_draws.csv", index=False)
    return {"delta": float(delta), "ci_low": float(lo), "ci_high": float(hi),
            "replicates": n_bootstrap, "method": "class-stratified paired percentile bootstrap"}


def evaluate_locked_test(train, test, cv):
    # This decision is fully determined by the training CV rows before any test evaluation.
    auc = cv.pivot(index=["repeat", "fold"], columns="model", values="roc_auc")
    f1 = cv.pivot(index=["repeat", "fold"], columns="model", values="macro_f1")
    comparison = pd.DataFrame([{"k": k,
                                "cv_delta_auc": (auc[f"Top{k}"] - auc.M3).mean(),
                                "cv_delta_f1": (f1[f"Top{k}"] - f1.M3).mean()}
                               for k in SIZES])
    comparison["within_cv_margin"] = comparison[["cv_delta_auc", "cv_delta_f1"]].min(axis=1) >= -MARGIN
    qualified = comparison.loc[comparison.within_cv_margin, "k"]
    chosen_k = int(qualified.iloc[0]) if len(qualified) else None
    full = joblib.load(MODELS / "model_b.joblib")
    demo = joblib.load(MODELS / "model_a.joblib")
    baseline = joblib.load(MODELS / "dummy.joblib")
    training_values, training_check = explain_model(full, train, train, interventional=False)
    ranked = shap_rank(training_values)
    feature_ranking = pd.DataFrame({"gene": ranked, "rank": range(1, len(ranked) + 1),
                                    "mean_abs_shap_pp": training_values[ranked].abs().mean().to_numpy() * 100})
    feature_ranking.to_csv(TABLES / "full_training_gene_ranks.csv", index=False)
    subsets, _ = feature_sets(ranked)
    models = {"M0": baseline, "M1": demo, "M3": full}
    for name in ("M2", *(f"Top{k}" for k in SIZES)):
        models[name] = fit_model(train, subsets[name])

    held = pd.DataFrame.from_dict({name: model_scores(model, test) for name, model in models.items()}, orient="index")
    held = held.reindex(["M0", "M1", "M2", "M3", *(f"Top{k}" for k in SIZES)])
    held.to_csv(TABLES / "extended_holdout_scores.csv", index_label="model")
    base_scores = pd.read_csv(TABLES / "holdout_metrics.csv", index_col="model")
    np.testing.assert_allclose(held.loc[["M0", "M1", "M3"], base_scores.columns],
                               base_scores.loc[["Dummy", "Model A", "Model B"]], atol=1e-12, rtol=0)
    historical = pd.read_csv(TABLES / "patient_prediction_comparison.csv", index_col="sample")
    assert historical.index.equals(test.index)
    predictions = pd.DataFrame({"actual": test.Grade}, index=test.index)
    for name, model in models.items():
        predictions[name] = gbm_probability(model, test[FEATURES])
    np.testing.assert_allclose(predictions[["M1", "M3"]], historical[["p_GBM_A", "p_GBM_B"]], atol=1e-12, rtol=0)
    predictions.to_csv(TABLES / "extended_holdout_probabilities.csv")
    boot = paired_auc_bootstrap(test.Grade, predictions.M1, predictions.M3)
    comparison["test_delta_auc"] = [held.loc[f"Top{k}", "roc_auc"] - held.loc["M3", "roc_auc"] for k in SIZES]
    comparison["test_delta_f1"] = [held.loc[f"Top{k}", "macro_f1"] - held.loc["M3", "macro_f1"] for k in SIZES]
    comparison.to_csv(TABLES / "gene_subset_gaps.csv", index=False)
    return held, models, ranked, training_check, comparison, chosen_k, boot


def inspect_explanations(model, train, test):
    values, checked = explain_model(model, train, test, interventional=False)
    historical = pd.read_csv(EXPLANATIONS / "shap_values_b.csv", index_col="sample")
    assert historical.index.equals(values.index)
    np.testing.assert_allclose(values[historical.columns], historical, atol=1e-10, rtol=0)
    # Permute one original field before preprocessing, preserving valid one-hot categories.
    pfi = permutation_importance(model, test[FEATURES], test.Grade, scoring="roc_auc",
                                 n_repeats=40, random_state=SEED, n_jobs=1)
    comparison = pd.DataFrame({"mean_abs_shap_pp": values.abs().mean() * 100,
                               "pfi_auc_drop_mean": pd.Series(pfi.importances_mean, index=FEATURES),
                               "pfi_auc_drop_sd": pd.Series(pfi.importances_std, index=FEATURES)})
    comparison["shap_rank"] = comparison.mean_abs_shap_pp.rank(ascending=False, method="average")
    comparison["pfi_rank"] = comparison.pfi_auc_drop_mean.rank(ascending=False, method="average")
    comparison.sort_values("shap_rank").to_csv(TABLES / "shap_pfi_comparison.csv", index_label="feature")
    pfi_rho = float(spearmanr(comparison.shap_rank, comparison.pfi_rank).statistic)
    return values, checked, comparison, pfi_rho


def ablation_summary(cv):
    full = cv.loc[cv.model.eq("M3"), ["repeat", "fold", *METRICS]]
    pairs = cv.loc[cv.model.isin(ABLATIONS)].merge(full, on=["repeat", "fold"], suffixes=("", "_full"))
    for metric in METRICS:
        pairs[f"delta_{metric}"] = pairs[metric] - pairs[f"{metric}_full"]
    pairs.to_csv(TABLES / "ablation_paired_folds.csv", index=False)
    return pairs


def gene_associations(train, test):
    data = pd.concat([train, test])
    parts = {"All": data, "LGG": data.loc[data.Grade.eq(0)], "GBM": data.loc[data.Grade.eq(1)]}
    correlations = []
    for label, records in parts.items():
        for gene in GENES:
            if gene == "IDH1":
                continue
            x, y = records.IDH1, records[gene]
            phi = x.corr(y) if x.nunique() == y.nunique() == 2 else np.nan
            correlations.append({"cohort": label, "gene": gene, "n": len(records),
                                 "n_both_mutated": int((x.eq(1) & y.eq(1)).sum()),
                                 "n_IDH1_mutated": int(x.sum()), "n_gene_mutated": int(y.sum()),
                                 "phi": phi})
    result = pd.DataFrame(correlations)
    result.to_csv(TABLES / "idh1_gene_associations.csv", index=False)
    data[GENES].corr().to_csv(TABLES / "all_gene_phi.csv")
    return result


def run():
    train, test, groups = locked_inputs()
    cv, folds = repeated_experiments(train, groups)
    st, ranks, correlations = summarize_stability(folds)
    held, models, ranked, train_check, gaps, chosen, boot = evaluate_locked_test(train, test, cv)
    shap_values, test_check, pfi, pfi_rho = inspect_explanations(models["M3"], train, test)
    ablation = ablation_summary(cv)
    gene_associations(train, test)

    order = ["M0", "M1", "M2", "M3", *(f"Top{k}" for k in SIZES), *ABLATIONS]
    summary = cv.groupby("model").agg(
        folds=("fold", "size"), cv_auc_mean=("roc_auc", "mean"), cv_auc_sd=("roc_auc", "std"),
        cv_f1_mean=("macro_f1", "mean"), cv_f1_sd=("macro_f1", "std"),
        cv_balanced_accuracy_mean=("balanced_accuracy", "mean"),
    ).reindex(order)
    summary = summary.join(held.add_prefix("test_"))
    summary.to_csv(SUMMARY, index_label="model")
    cross_repeat = correlations.loc[~correlations.same_repeat, "spearman_rho"]
    result = {
        "n_train": len(train), "n_test": len(test), "split_seeds": REPEATS, "cv_folds": 15,
        "h2_exploratory_margin": MARGIN, "h2_cv_selected_k": chosen, "bootstrap": boot,
        "pf_shap_spearman": pfi_rho, "pfi_repeats": 40, "full_training_ranked_genes": ranked,
        "median_rank_spearman": float(correlations.spearman_rho.median()),
        "min_rank_spearman": float(correlations.spearman_rho.min()),
        "max_rank_spearman": float(correlations.spearman_rho.max()),
        "median_cross_repeat_rank_spearman": float(cross_repeat.median()),
        "shap_train_check": train_check, "shap_test_check": test_check,
    }
    save_json(TABLES / "extended_validation.json", result)

    from .extended_figures import figures
    figures(summary, st, ranks, pfi, shap_values, test, ablation)
    return result


if __name__ == "__main__":
    run()
