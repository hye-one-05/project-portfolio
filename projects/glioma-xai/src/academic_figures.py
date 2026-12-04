"""Render legible presentation figures from the saved study results."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
import numpy as np
import pandas as pd
import shap


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = ROOT / "presentation" / "assets" / "academic"
INK = "#183B3F"
DECREASE = "#1469AC"
INCREASE = "#B5365C"
TEAL = "#17686C"
AMBER = "#83722E"


def read_table(name, index=None, section="tables"):
    return pd.read_csv(RESULTS / section / f"{name}.csv", index_col=index)


def save(fig, name):
    fig.savefig(OUTPUT / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.09,
                facecolor="white")
    plt.close(fig)


def set_style():
    fonts = Path.home() / "AppData/Local/Microsoft/Windows/Fonts"
    font_file = fonts / "NanumSquareNeo-bRg.ttf"
    if font_file.is_file():
        fontManager.addfont(font_file)
        family = FontProperties(fname=font_file).get_name()
    else:
        family = "Malgun Gothic"
    plt.rcParams.update({
        "font.family": [family, "DejaVu Sans"], "font.size": 17,
        "axes.labelcolor": INK, "text.color": INK, "axes.edgecolor": "#9EBAB8",
        "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
        "axes.spines.right": False, "axes.unicode_minus": False,
    })


def plot_beeswarm():
    values = read_table("shap_values_b", "sample", "explanations")
    df = pd.read_csv(ROOT / "data/processed/analysis_data.csv", index_col="sample")
    importance = read_table("shap_importance_model_b")
    features = importance.feature[~importance.feature.isin(["Gender", "Race"])].head(8).tolist()
    test = df.loc[values.index, features]
    assert len(test) == 168 and test.index.equals(values.index)
    shown = shap.Explanation(values=values[features].to_numpy() * 100, data=test.to_numpy(),
                            feature_names=["연령" if key == "Age_at_diagnosis" else key for key in features])
    np.random.seed(42)
    ax = shap.plots.beeswarm(shown, color_bar_label="", show=False, plot_size=(7.15, 4.0),
                            max_display=len(features), s=18)
    if ax is None:
        ax = plt.gca()
    ax.set_xlabel("GBM 예측 확률에 대한 기여도 (%p)", fontsize=17, labelpad=8)
    ax.tick_params(axis="x", labelsize=15)
    ax.tick_params(axis="y", labelsize=17)
    for axis in ax.figure.axes:
        if axis is not ax:
            axis.tick_params(labelsize=14)
            axis.set_yticklabels(["낮음", "높음"])
    save(ax.figure, "beeswarm_major_features")


def plot_ranks():
    summary = read_table("feature_stability")
    folds = read_table("feature_stability_folds")
    genes = summary.gene.head(8).tolist()
    ranks = folds.pivot(index="gene", columns=["repeat", "fold"], values="rank").loc[genes]
    assert ranks.shape == (8, 15) and ranks.loc["IDH1"].eq(1).all()
    fig, ax = plt.subplots(figsize=(7.8, 4.5), layout="constrained")
    image = ax.imshow(ranks, aspect="auto", cmap="YlGnBu_r", vmin=1, vmax=20)
    ax.set(yticks=range(len(genes)), yticklabels=genes, xticks=range(15),
           xticklabels=[f for _, f in ranks.columns], xlabel="회차별 검증 폴드")
    ax.tick_params(axis="both", labelsize=14, length=0, pad=5)
    for x in (4.5, 9.5):
        ax.axvline(x, color="white", lw=2.6)
    for x, name in zip((2, 7, 12), ("1회차", "2회차", "3회차")):
        ax.text(x, 1.03, name, transform=ax.get_xaxis_transform(), ha="center", fontsize=15)
    for row in range(len(genes)):
        for col in range(15):
            rank = ranks.iat[row, col]
            ax.text(col, row, f"{rank:g}", ha="center", va="center", fontsize=12,
                    color="white" if rank < 10 else INK, weight="semibold")
    for spine in ax.spines.values():
        spine.set_visible(False)
    color = fig.colorbar(image, ax=ax, shrink=.86, ticks=[1, 5, 10, 15, 20], pad=.036)
    color.ax.tick_params(labelsize=13)
    color.set_label("중요도 순위", fontsize=15)
    save(fig, "rank_heatmap")


def plot_patient_transitions(total):
    labels = ["오답 → 정답", "정답 → 오답"]
    counts = [int(total.improved), int(total.worsened)]
    fig, ax = plt.subplots(figsize=(6.0, 2.55), layout="constrained")
    bars = ax.barh(labels, counts, height=.48, color=[TEAL, AMBER])
    ax.invert_yaxis()
    ax.set(xlim=(0, 36), xticks=[0, 10, 20, 30], xlabel="환자 수 (명)")
    ax.tick_params(axis="y", length=0, labelsize=17, pad=7)
    ax.tick_params(axis="x", labelsize=14)
    ax.grid(axis="x", color="#E0ECE9")
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    for bar, count in zip(bars, counts):
        ax.text(count + .8, bar.get_y() + bar.get_height()/2, str(count), va="center",
                fontsize=20, weight="bold")
    save(fig, "paired_transitions")


def plot_waterfall(contributions, cases, case_type, baseline):
    subset = contributions.loc[(contributions.case_type == case_type) & (contributions.model == "Model B")]
    values = subset.set_index("feature").shap_pp
    patient = cases.loc[case_type]
    assert len(subset) == 23 and subset["sample"].eq(patient["sample"]).all()
    assert len(values) == values.index.nunique()
    highest = values.abs().nlargest(3).index.tolist()
    selected = list(dict.fromkeys([*highest, "Age_at_diagnosis"]))
    remainder = values.drop(index=selected)
    steps = [*values.loc[selected], remainder.sum()]
    names = [*["연령" if key == "Age_at_diagnosis" else key for key in selected], f"기타 {len(remainder)}개"]
    limits = np.r_[baseline, baseline + np.cumsum(steps)]
    predicted = patient.p_GBM_B * 100
    np.testing.assert_allclose(limits[-1], predicted, atol=1e-8)
    assert np.all((limits >= 0) & (limits <= 50)), limits

    fig, ax = plt.subplots(figsize=(6.85, 3.2), layout="constrained")
    for i, change in enumerate(steps):
        start, end = limits[i:i + 2]
        ax.barh(i, abs(change), left=min(start, end), height=.58,
                color=DECREASE if change < 0 else INCREASE, zorder=3)
        if i < len(steps) - 1:
            ax.vlines(end, i + .28, i + .72, color="#879D99", lw=1, ls="--", zorder=2)
        if abs(change) >= 9:
            ax.text((start + end)/2, i, f"{change:+.1f}", va="center", ha="center",
                    color="white", fontsize=16, weight="bold")
        else:
            ax.text(max(start, end) + .6, i, f"{change:+.1f}", va="center",
                    color=DECREASE if change < 0 else INCREASE, fontsize=15)
    ax.axvline(baseline, color="#758D8A", lw=1, ls=":")
    ax.axvline(predicted, color=TEAL, lw=1.1, ls=":")
    ax.text(.01, 1.035, f"예측 {predicted:.1f}%", transform=ax.transAxes,
            fontsize=18, weight="bold", color=TEAL)
    ax.text(.99, 1.035, f"기준 {baseline:.1f}%", transform=ax.transAxes, ha="right", fontsize=16)
    ax.set(xlim=(0, 50), xticks=[0, 10, 20, 30, 40, 50], yticks=range(len(names)), yticklabels=names,
           ylim=(len(names)-.52, -.54), xlabel="GBM 예측 확률 (%)")
    ax.tick_params(axis="x", labelsize=14, pad=5)
    ax.tick_params(axis="y", labelsize=16, length=0, pad=7)
    ax.grid(axis="x", color="#E1EBE9", lw=.9)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    save(fig, f"waterfall_{case_type}")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    set_style()
    validations = json.loads((RESULTS / "tables" / "extended_validation.json").read_text(encoding="utf-8"))
    cases = read_table("selected_cases", "selection")
    contributions = read_table("selected_case_contributions", section="explanations")
    transitions = read_table("prediction_transitions", "actual")
    total = transitions.loc["Total"]
    assert total[["both_correct", "both_wrong", "improved", "worsened"]].sum() == validations["n_test"]
    plot_beeswarm()
    plot_ranks()
    plot_patient_transitions(total)
    for case_type in ("improved", "worsened"):
        plot_waterfall(contributions, cases, case_type, validations["shap_test_check"]["baseline"] * 100)
    print(f"Rendered five figures in {OUTPUT}")


if __name__ == "__main__":
    main()
