"""Charts for the expanded analysis. Every chart is written at 300 dpi."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data_processing import plot_style, save_figure
from .extended import SIZES

TEAL = "#12696E"
BLUE = "#426A92"
RUST = "#AD573E"


def gene_count_chart(summary):
    sizes = (*SIZES, 20)
    data = summary.loc[[*(f"Top{k}" for k in SIZES), "M3"]]
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for key, color, label in [("auc", TEAL, "ROC-AUC"), ("f1", BLUE, "Macro F1")]:
        means, sd = data[f"cv_{key}_mean"], data[f"cv_{key}_sd"]
        ax.errorbar(range(len(sizes)), means, yerr=sd, marker="o", linewidth=2, capsize=4,
                    color=color, label=label)
        ax.axhline(means.iloc[-1] - .02, linestyle=":", color=color, alpha=.5)
    ax.set(xticks=range(len(sizes)), xticklabels=sizes, ylim=(0.69, 1.01),
           xlabel="인구통계 3개에 더한 유전자 수 (개)", ylabel="반복 교차검증 점수 (0~1)")
    ax.legend(frameon=False, loc="lower right", ncols=2)
    ax.set_title("점은 15개 검증 폴드 평균 · 오차 막대는 ±1 SD · 점선은 전체 모델 −0.02", fontsize=10)
    save_figure(fig, "extended_gene_count_performance")


def rank_heatmap(st, ranks):
    genes = st.head(10).index
    matrix = ranks[genes].T
    fig, ax = plt.subplots(figsize=(9.1, 4.6), layout="constrained")
    colors = ax.imshow(matrix, aspect="auto", cmap="YlGnBu_r", vmin=1, vmax=20)
    ax.set(xticks=range(len(matrix.columns)), xticklabels=[f"{r}.{f}" for r, f in matrix.columns],
           yticks=range(len(genes)), yticklabels=genes, xlabel="반복 번호.검증 폴드 번호")
    for col in (4.5, 9.5):
        ax.axvline(col, color="white", lw=2)
    for row, gene in enumerate(genes):
        for col, rank in enumerate(matrix.loc[gene]):
            ax.text(col, row, f"{rank:g}", ha="center", va="center",
                    color="white" if rank <= 6 else "#172533", fontsize=8.5)
    fig.colorbar(colors, ax=ax, label="유전자 중요도 순위 (1 = 가장 높음)", shrink=.89)
    save_figure(fig, "extended_shap_rank_heatmap")


def shap_direction_plot(values, test):
    genes = ["IDH1", "PTEN", "CIC", "ATRX", "TP53", "EGFR"]
    fig, axes = plt.subplots(2, 3, figsize=(9.5, 5.3), sharex=True, layout="constrained")
    for ax, gene in zip(axes.flat, genes):
        data = [values.loc[test[gene].eq(status), gene] * 100 for status in (0, 1)]
        parts = ax.boxplot(data, orientation="horizontal", patch_artist=True,
                           tick_labels=[f"없음 (n={len(data[0])})", f"있음 (n={len(data[1])})"],
                           medianprops={"color": "white", "linewidth": 2},
                           flierprops={"markersize": 2, "alpha": .45})
        for patch, color in zip(parts["boxes"], [BLUE, RUST]):
            patch.set_facecolor(color)
        ax.axvline(0, color="#78848E", lw=1)
        ax.set_title(gene, weight="bold")
    fig.supxlabel("GBM 예측 확률에 대한 SHAP 기여도 (%p)")
    save_figure(fig, "extended_gene_shap_distributions")


def pfi_chart(pfi):
    top = pfi.sort_values("pfi_rank").head(7).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.9, 3.9), layout="constrained")
    labels = top.index.str.replace("Age_at_diagnosis", "Age")
    ax.barh(labels, top.pfi_auc_drop_mean, xerr=top.pfi_auc_drop_sd,
            capsize=3, color=TEAL)
    ax.axvline(0, color="#78848E", lw=1)
    ax.set(xlabel="한 변수 순열 후 ROC-AUC 감소량", title="40회 순열 평균과 ±1 SD (테스트 168명)")
    save_figure(fig, "extended_pfi_auc_drop")


def ablation_chart(ablation):
    names = ["No_IDH1", "No_next_gene", "No_second_next_gene"]
    labels = ["IDH1", "비IDH1 1위", "비IDH1 2위"]
    fig, ax = plt.subplots(figsize=(7.0, 3.7), layout="constrained")
    rng = np.random.default_rng(42)
    for i, (name, label) in enumerate(zip(names, labels)):
        d = ablation.loc[ablation.model.eq(name), "delta_roc_auc"]
        ax.scatter(d, i + rng.uniform(-.12, .12, len(d)), s=23, color=BLUE, alpha=.65)
        ax.scatter(d.mean(), i, marker="D", s=65, color=RUST, label="평균" if i == 0 else None)
    ax.axvline(0, color="#78848E", lw=1)
    ax.set(yticks=range(len(names)), yticklabels=labels,
           xlabel="유전자 제거 모델 − 전체 모델의 ROC-AUC")
    ax.legend(frameon=False, loc="upper left")
    save_figure(fig, "extended_ablation_deltas")


def figures(summary, st, ranks, pfi, shap_values, test, ablation):
    plot_style()
    gene_count_chart(summary)
    rank_heatmap(st, ranks)
    shap_direction_plot(shap_values, test)
    pfi_chart(pfi)
    ablation_chart(ablation)
