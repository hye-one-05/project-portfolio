"""Verify and prepare the official UCI files and save data audit outputs."""
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
MODELS = RESULTS / "models"
EXPLANATIONS = RESULTS / "explanations"
SOURCE = "https://doi.org/10.24432/C5R62J"
ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/759/"
    "glioma%2Bgrading%2Bclinical%2Band%2Bmutation%2Bfeatures%2Bdataset.zip"
)
RAW_FILE = "TCGA_GBM_LGG_Mutations_all.csv"
ANALYSIS_FILE = "TCGA_InfoWithGrade.csv"
DEMO = ["Age_at_diagnosis", "Gender", "Race"]
GENES = [
    "IDH1", "TP53", "ATRX", "PTEN", "EGFR", "CIC", "MUC16", "PIK3CA", "NF1",
    "PIK3R1", "FUBP1", "RB1", "NOTCH1", "BCOR", "CSMD3", "SMARCA4", "GRIN2A",
    "IDH2", "FAT4", "PDGFRA",
]
FEATURES = DEMO + GENES
LABELS = {0: "LGG", 1: "GBM"}
GENDER = {0: "Male", 1: "Female"}
RACE = {0: "White", 1: "Black or African American", 2: "Asian",
        3: "American Indian or Alaska Native"}
CLASS_COLORS = ["#287E87", "#B85332"]
MODEL_COLORS = ["#9EA8B2", "#3D5F86", "#287E87"]
SEED = 42


def ensure_dirs():
    for directory in (RAW, PROCESSED, TABLES, FIGURES, MODELS, EXPLANATIONS):
        directory.mkdir(parents=True, exist_ok=True)


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def plot_style():
    available = {font.name for font in font_manager.fontManager.ttflist}
    font = next((f for f in ("NanumSquare Neo", "Malgun Gothic", "DejaVu Sans")
                 if f in available), "DejaVu Sans")
    plt.rcParams.update({
        "font.family": [font, "DejaVu Sans"], "font.size": 12, "axes.unicode_minus": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "text.color": "#172533", "axes.labelcolor": "#172533",
        "xtick.color": "#344557", "ytick.color": "#344557",
        "savefig.facecolor": "white",
    })


def save_figure(fig, name):
    fig.savefig(FIGURES / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.13)
    plt.close(fig)


def prepare():
    ensure_dirs()
    original = pd.read_csv(RAW / RAW_FILE)
    clean = pd.read_csv(RAW / ANALYSIS_FILE)
    excluded_cols = ["Project", "Case_ID", "Primary_Diagnosis"]
    expected = {"Grade", *FEATURES}
    if set(clean.columns) != expected or set(original.columns) != expected.union(excluded_cols):
        raise ValueError("The downloaded files do not match the documented feature schema.")
    if clean.isna().any().any() or original.Case_ID.isna().any():
        raise ValueError("Unexpected nulls in the official analysis file or source IDs.")

    missing = original[DEMO].isin(["--", "not reported"]) | original[DEMO].isna()
    excluded = missing.any(axis=1)
    retained = original.loc[~excluded].reset_index(drop=True)
    mappings = {"Grade": LABELS, "Gender": GENDER, "Race": RACE}
    for col in ["Grade", "Gender", "Race", *GENES]:
        codes = mappings.get(col, {0: "NOT_MUTATED", 1: "MUTATED"})
        reverse = {label.lower(): value for value, label in codes.items()}
        mapped = retained[col].str.lower().map(reverse)
        pd.testing.assert_series_equal(mapped, clean[col], check_names=False, check_dtype=False)

    age = retained.Age_at_diagnosis.str.extract(r"^(\d+) years?(?: (\d+) days?)?$")
    reconstructed_age = age[0].astype(float) + age[1].fillna(0).astype(float) / 365
    if not reconstructed_age.round(2).eq(clean.Age_at_diagnosis).all():
        raise ValueError("The official age values did not match reconstructed ages to 2 decimals.")

    # Keep the original IDs only in the immutable raw CSV. Assign anonymous IDs
    # for downstream joins and use profile groups to contain exact matches.
    clean = clean[["Grade", *FEATURES]].copy()
    clean.index = pd.Index([f"S{i:04d}" for i in range(1, len(clean) + 1)], name="sample")
    profile = pd.util.hash_pandas_object(clean[FEATURES], index=False)
    profile_groups = pd.Series(pd.factorize(profile)[0], index=clean.index, name="profile_group")
    patient_groups = pd.Series(pd.factorize(retained.Case_ID)[0], index=clean.index)
    # When an original patient repeats, combine its profiles into the same
    # group even if the recorded feature values differ.
    for _, members in patient_groups.groupby(patient_groups):
        if len(members) > 1:
            group_ids = profile_groups.loc[members.index].unique()
            profile_groups.loc[profile_groups.isin(group_ids)] = min(group_ids)

    audit = {
        "source": SOURCE,
        "sha256": {p: sha256((RAW / p).read_bytes()).hexdigest() for p in (RAW_FILE, ANALYSIS_FILE)},
        "raw_shape": list(original.shape),
        "analysis_shape": list(clean.shape),
        "feature_count": len(FEATURES),
        "source_unique_case_ids": int(original.Case_ID.nunique()),
        "raw_exact_duplicate_rows": int(original.duplicated().sum()),
        "analysis_exact_duplicate_extra_rows": int(clean.duplicated().sum()),
        "matching_profile_rows": int(profile_groups.duplicated(keep=False).sum()),
        "excluded_rows": int(excluded.sum()),
        "excluded_by_grade": original.loc[excluded, "Grade"].value_counts().to_dict(),
        "raw_missing_by_demographic_feature": missing.sum().to_dict(),
        "analysis_missing_cells": int(clean.isna().sum().sum()),
        "class_counts": clean.Grade.map(LABELS).value_counts().to_dict(),
        "raw_project_encodes_grade": bool(original.Project.eq("TCGA-" + original.Grade).all()),
    }
    clean.to_csv(PROCESSED / "analysis_data.csv")
    profile_groups.to_csv(PROCESSED / "profile_groups.csv")
    save_json(TABLES / "data_audit.json", audit)
    return clean, profile_groups, audit


def exploratory_outputs(data):
    plot_style()
    counts = data.Grade.value_counts().reindex(LABELS).rename(index=LABELS)
    counts.rename("count").to_csv(TABLES / "class_distribution.csv")
    definitions = {
        "Grade": ("target", "LGG/GBM label supplied by UCI", "0 LGG, 1 GBM"),
        "Age_at_diagnosis": ("demographic", "Age at diagnosis", "years"),
        "Gender": ("demographic", "Recorded gender", str(GENDER)),
        "Race": ("demographic", "Recorded race category", str(RACE)),
    }
    rows = []
    for col in data.columns:
        role, meaning, coding = definitions.get(
            col, ("mutation", f"Recorded mutation status of {col}", "0 not mutated, 1 mutated")
        )
        rows.append([col, role, meaning, coding, str(data[col].dtype), data[col].isna().sum()])
    pd.DataFrame(rows, columns=["variable", "role", "meaning", "coding", "dtype", "missing"]).to_csv(
        TABLES / "data_dictionary.csv", index=False
    )
    data.groupby("Grade").Age_at_diagnosis.describe().rename(index=LABELS).to_csv(
        TABLES / "age_summary.csv"
    )
    for col, mapping in (("Gender", GENDER), ("Race", RACE)):
        pd.crosstab(data[col].map(mapping), data.Grade.map(LABELS), margins=True).to_csv(
            TABLES / f"{col.lower()}_distribution.csv"
        )

    gene_count = data.groupby("Grade")[GENES].sum().T.rename(columns=LABELS)
    gene_rates = data.groupby("Grade")[GENES].mean().T.rename(columns=LABELS)
    variants = pd.DataFrame({
        "mutated_total": data[GENES].sum(), "fraction_total": data[GENES].mean(),
        "mutated_LGG": gene_count.LGG, "fraction_LGG": gene_rates.LGG,
        "mutated_GBM": gene_count.GBM, "fraction_GBM": gene_rates.GBM,
    }).sort_values("mutated_total", ascending=False)
    variants.rename_axis("gene").to_csv(TABLES / "mutation_prevalence.csv")

    fig, ax = plt.subplots(figsize=(5.5, 3.0), layout="constrained")
    bars = ax.bar(counts.index, counts, width=0.52, color=CLASS_COLORS)
    ax.bar_label(bars, padding=4, labels=[f"{n:,} ({n/len(data):.0%})" for n in counts])
    ax.set(ylim=(0, counts.max() * 1.24), ylabel="환자 수 (명)", xlabel="UCI 분류 레이블")
    save_figure(fig, "class_distribution")

    fig, ax = plt.subplots(figsize=(6, 3.25), layout="constrained")
    for (code, label), color in zip(LABELS.items(), CLASS_COLORS):
        ax.hist(data.loc[data.Grade.eq(code), "Age_at_diagnosis"], bins=range(0, 101, 5),
                histtype="step", linewidth=2, label=label, color=color)
    ax.set(xlabel="진단 당시 나이 (세)", ylabel="환자 수 (명)")
    ax.legend(frameon=False)
    save_figure(fig, "age_distribution")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
    for ax, col, mapping, label in zip(axes, ["Gender", "Race"], [GENDER, RACE], ["성별", "인종"]):
        n = data[col].value_counts().reindex(mapping, fill_value=0).rename(index=mapping).sort_values()
        bars = ax.barh(n.index, n, color=CLASS_COLORS[0])
        ax.bar_label(bars, padding=4)
        ax.set(xlim=(0, n.max()*1.14), title=label, xlabel="환자 수 (명)")
    save_figure(fig, "demographic_distribution")

    top = variants.head(8).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.1, 4.0), layout="constrained")
    offset = [i - 0.18 for i in range(len(top))]
    ax.barh(offset, top.fraction_LGG * 100, height=0.32, color=CLASS_COLORS[0], label="LGG")
    ax.barh([i + 0.18 for i in range(len(top))], top.fraction_GBM * 100, height=0.32,
            color=CLASS_COLORS[1], label="GBM")
    ax.set(yticks=range(len(top)), yticklabels=top.index,
           xlabel="클래스 내 변이 기록 비율 (%)", xlim=(0, 100))
    ax.legend(frameon=False)
    save_figure(fig, "mutation_prevalence_by_grade")
