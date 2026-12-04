"""Train the same random forest on two input sets, using shared splits."""
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .data_processing import DEMO, FEATURES, MODELS, PROCESSED, SEED, save_json

RF_SETTINGS = dict(n_estimators=400, min_samples_leaf=4, max_features="sqrt",
                   random_state=SEED, n_jobs=-1)
MODEL_NAMES = ["Dummy", "Model A", "Model B"]


def shared_splits(data, groups):
    y = data.Grade
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train_idx, test_idx = next(outer.split(data, y, groups))
    train, test = data.iloc[train_idx], data.iloc[test_idx]
    if set(groups.loc[train.index]) & set(groups.loc[test.index]):
        raise ValueError("A patient or identical feature profile crossed the holdout split.")
    inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(inner.split(train, train.Grade, groups.loc[train.index]))
    membership = pd.DataFrame({"split": "test", "cv_validation_fold": 0,
                               "profile_group": groups}, index=data.index)
    membership.loc[train.index, "split"] = "train"
    for i, (fit_idx, val_idx) in enumerate(folds, 1):
        fit, val = train.iloc[fit_idx], train.iloc[val_idx]
        assert not set(groups.loc[fit.index]) & set(groups.loc[val.index])
        assert fit.Grade.nunique() == val.Grade.nunique() == 2
        membership.loc[val.index, "cv_validation_fold"] = i
    assert membership.loc[train.index, "cv_validation_fold"].gt(0).all()
    assert train.Grade.nunique() == test.Grade.nunique() == 2
    membership.to_csv(PROCESSED / "split_assignments.csv")
    return train, test, folds


def forest(features):
    numeric = [name for name in features if name not in {"Gender", "Race"}]
    categorical = [name for name in ("Gender", "Race") if name in features]
    transformers = [("numeric", "passthrough", numeric)]
    if categorical:
        transformers.append(("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                             categorical))
    prep = ColumnTransformer(transformers, verbose_feature_names_out=False)
    return Pipeline([("prep", prep), ("forest", RandomForestClassifier(**RF_SETTINGS))])


def estimators():
    return {
        "Dummy": DummyClassifier(strategy="most_frequent"),
        "Model A": forest(DEMO),
        "Model B": forest(FEATURES),
    }


def gbm_probability(model, records):
    positions = np.flatnonzero(model.classes_ == 1)
    if len(positions) != 1:
        raise ValueError("Model must expose exactly one GBM class at label 1.")
    return model.predict_proba(records)[:, positions[0]]


def fit_final(train):
    fitted = estimators()
    for name, model in fitted.items():
        model.fit(train[FEATURES], train.Grade)
        joblib.dump(model, MODELS / (name.lower().replace(" ", "_") + ".joblib"))
    save_json(MODELS / "settings.json", {
        "seed": SEED, "random_forest": RF_SETTINGS, "dummy": "most_frequent",
        "demographic_features": DEMO, "full_features": FEATURES,
        "split": "first split of stratified 5-fold grouping identical profiles",
        "cv": "stratified 5-fold with the same groups, on training only",
        "categorical_encoding": "one-hot within each fit, ignore unseen test categories",
        "test_used_for_tuning": False,
    })
    return fitted
