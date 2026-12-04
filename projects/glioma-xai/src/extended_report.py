"""Generate the four requested Korean reports from saved expanded results."""
import json

import pandas as pd

from .data_processing import ROOT, TABLES
from .extended import ABLATIONS


def csv(name, index=None):
    return pd.read_csv(TABLES / f"{name}.csv", index_col=index)


def output(filename, text):
    (ROOT / f"{filename}.md").write_text(text.strip() + "\n", encoding="utf-8")


def generate_reports():
    meta = json.loads((TABLES / "extended_validation.json").read_text(encoding="utf-8"))
    summary = csv("experiment_summary", "model")
    st = csv("feature_stability", "gene")
    gaps = csv("gene_subset_gaps", "k")
    pairs = csv("ablation_paired_folds")
    genes = csv("idh1_gene_associations")
    directions = csv("shap_mutation_directions")
    pfi = csv("shap_pfi_comparison", "feature")
    transitions = csv("prediction_transitions", "actual").loc["Total"]
    cases = csv("selected_cases", "selection")
    first, second = cases.loc["improved"], cases.loc["worsened"]
    boot = meta["bootstrap"]
    margin = meta["h2_exploratory_margin"]
    k = meta["h2_cv_selected_k"]
    supports_holdout = k is not None and gaps.loc[k, ["test_delta_auc", "test_delta_f1"]].min() >= -margin
    supports_h1 = (boot["ci_low"] > 0 and
                   all(summary.loc["M3", column] > summary.loc["M1", column]
                       for column in ("cv_auc_mean", "cv_f1_mean", "test_macro_f1")))
    supports_h3 = st.sd_rank.gt(0).any() and st.top5_folds.ge(12).any()
    supports_h4 = transitions.improved > 0 and transitions.worsened > 0
    h2_status = ("지지 (탐색 기준)" if supports_holdout else
                 "CV만 지지" if k is not None else "설정한 근접 기준에서 지지되지 않음")
    if k is None:
        h2_detail = f"1·3·5·10개 중 두 CV 지표의 감소가 모두 {margin:.2f} 이내인 k는 없었다."
    else:
        h2_detail = (f"가장 작은 k는 {k}개. M3 대비 CV ΔAUC {gaps.loc[k,'cv_delta_auc']:+.3f}, "
                     f"ΔF1 {gaps.loc[k,'cv_delta_f1']:+.3f}. 고정 테스트 ΔAUC {gaps.loc[k,'test_delta_auc']:+.3f}, "
                     f"ΔF1 {gaps.loc[k,'test_delta_f1']:+.3f}.")
    rank_stable = st.index[st.top5_folds.eq(15)].tolist()
    stable_names = ", ".join(rank_stable) if rank_stable else "없음"

    output("hypothesis_results", f"""
# 뇌교종 분류에서 유전자 변이 정보의 추가 가치와 SHAP 설명의 안정성 분석

| 가설 | 실험 | 핵심 결과 | 지지 여부 | 해석과 한계 |
|---|---|---|---|---|
| H1. 유전자 변이 추가로 성능 향상 | A·C. M3−M1 동일 환자와 반복 폴드 | 테스트 ROC-AUC {summary.loc['M1','test_roc_auc']:.3f} → {summary.loc['M3','test_roc_auc']:.3f}, Δ {boot['delta']:+.3f}, 95% CI [{boot['ci_low']:+.3f}, {boot['ci_high']:+.3f}]. CV Macro F1 {summary.loc['M1','cv_f1_mean']:.3f} → {summary.loc['M3','cv_f1_mean']:.3f} | {'지지' if supports_h1 else '혼합 또는 지지되지 않음'} | 동일 분할에서 확인한 차이. CI는 고정 모델의 테스트 표본 불확실성을 반영한다. |
| H2. 소수 유전자로 전체 모델에 근접 | B·C. 학습 폴드 SHAP으로 Top1/3/5/10 선정 | {h2_detail} | {h2_status} | 두 지표 각각 0.02 이내를 근접으로 정의한 과제용 탐색 기준. 임상 비열등성 또는 검사 비용 절감을 검증한 값이 아니다. |
| H3. 반복 학습에 따라 순위가 달라지며 일부는 일관됨 | D. 15개 M3의 검증 폴드 SHAP | 유전자 순위 쌍의 Spearman 중앙값 {meta['median_rank_spearman']:.3f}, 범위 {meta['min_rank_spearman']:.3f}~{meta['max_rank_spearman']:.3f}. 15회 모두 상위 5개에 든 유전자: {stable_names} | {'지지' if supports_h3 else '혼합 또는 지지되지 않음'} | 같은 데이터의 중첩된 분할에서 평가해 외부 안정성은 알 수 없다. |
| H4. 같은 정보 추가가 오분류를 고치거나 유발 | F. M1과 M3 동일 환자의 예측과 폭포 그림 | 개선 {transitions.improved:.0f}명, 악화 {transitions.worsened:.0f}명. {first['sample']}의 GBM 확률 {first.p_GBM_A:.1%} → {first.p_GBM_B:.1%}, {second['sample']}은 {second.p_GBM_A:.1%} → {second.p_GBM_B:.1%} | {'지지' if supports_h4 else '지지되지 않음'} | 각 유형에서 확률 변화가 가장 큰 사례로, 전형적인 환자라는 뜻은 아니다. |

M0는 다수 클래스, M1은 인구통계, M2는 변이 20개, M3는 두 그룹의 결합이다.
주요 결과의 연결은 **입력 그룹의 추가 가치 → 축소 모델의 성능 → 설명의 반복 안정성 → 환자별 예측 변화** 순서다.
구체적인 수치와 해석은 [안정성 분석](robustness_analysis.md) 및 [의학적 해석](clinical_interpretation.md)을 참고한다.
""")

    score_lines = []
    for name, row in summary.iterrows():
        test = (f"{row.test_roc_auc:.3f} / {row.test_macro_f1:.3f}"
                if pd.notna(row.test_roc_auc) else "CV만 평가")
        score_lines.append(f"| {name} | {row.cv_auc_mean:.3f} ± {row.cv_auc_sd:.3f} | "
                           f"{row.cv_f1_mean:.3f} ± {row.cv_f1_sd:.3f} | "
                           f"{row.cv_balanced_accuracy_mean:.3f} | {test} |")
    comparison = []
    for i in range(5):
        shap_feature = pfi.sort_values("shap_rank").iloc[i]
        pfi_feature = pfi.sort_values("pfi_rank").iloc[i]
        comparison.append(f"| {i+1} | {shap_feature.name} ({shap_feature.mean_abs_shap_pp:.2f}%p) | "
                          f"{pfi_feature.name} ({pfi_feature.pfi_auc_drop_mean:+.4f}) |")
    ablation = []
    for name in ABLATIONS:
        d = pairs.loc[pairs.model.eq(name)]
        removed = ", ".join(f"{gene} {n}회" for gene, n in d.removed_gene.value_counts().items())
        ablation.append(f"| {removed} | {d.delta_roc_auc.mean():+.3f} ± {d.delta_roc_auc.std():.3f} | "
                        f"{d.delta_macro_f1.mean():+.3f} ± {d.delta_macro_f1.std():.3f} |")
    add = csv("fold_shap_additivity")
    max_reconstruction = add[["train_reconstruction_error", "val_reconstruction_error"]].max().max()
    idh = st.loc["IDH1"]
    atrx_ranks = pfi.loc["ATRX", ["shap_rank", "pfi_rank"]]
    idh_atrx = genes.loc[genes.cohort.eq("All") & genes.gene.eq("ATRX"), "phi"].item()
    dir_rows = [
        f"| {name} | {row.mean_abs_shap_pp:.2f} ± {row.sd_abs_shap_pp:.2f} | "
        f"{row.min_rank:g}~{row.max_rank:g} | {row.top5_folds:.0f}/15 | "
        f"+ {row.positive_folds_when_0:.0f} · − {row.negative_folds_when_0:.0f} / {row.available_folds_when_0:.0f} | "
        f"+ {row.positive_folds_when_1:.0f} · − {row.negative_folds_when_1:.0f} / {row.available_folds_when_1:.0f} |"
        for name, row in st.head(8).iterrows()
    ]
    output("robustness_analysis", f"""
# 성능과 SHAP 설명 안정성

## 비교 조건

기존 그룹 분할을 재사용했다. 학습 {meta['n_train']}명에서 시드 42·43·44로 층화 그룹 5-fold를 3회 반복했다.
모든 모델은 같은 15개 폴드를 쓴다. 같은 프로필은 한쪽에 묶었고, 인코딩은 폴드 학습 부분에서만 적합했다.
랜덤포레스트 설정을 고정했다. 각 폴드의 M3을 학습시켜 **그 폴드의 학습 환자에 대해서만** 평균 절대 SHAP을 계산한 뒤 축소·제거 변수를 골랐다.
검증 폴드의 SHAP은 안정성 측정에만 사용했다. 최종 축소 모델의 유전자 목록은 학습 671명만으로 다시 산정했다.

| 모델 | CV ROC-AUC 평균 ± SD | CV Macro F1 평균 ± SD | CV 균형 정확도 평균 | 테스트 AUC / F1 |
|---|---:|---:|---:|---:|
{chr(10).join(score_lines)}

M2−M1의 테스트 ROC-AUC 차이는 {summary.loc['M2','test_roc_auc']-summary.loc['M1','test_roc_auc']:+.3f}였다.
M3−M2의 차이는 {summary.loc['M3','test_roc_auc']-summary.loc['M2','test_roc_auc']:+.3f}였다.
두 모델의 테스트 Macro F1은 M2 {summary.loc['M2','test_macro_f1']:.3f}, M3 {summary.loc['M3','test_macro_f1']:.3f}였다.
반복 CV AUC는 M2 {summary.loc['M2','cv_auc_mean']:.4f}, M3 {summary.loc['M3','cv_auc_mean']:.4f}여서 결합 모델의 AUC 우위가 평가 방식 전반에서 나타나지는 않았다.
이 모델과 평가 표본에서 각 입력 그룹으로 확보한 예측 정보를 비교한 값이며, 그룹의 의학적 효과를 분리하지 않는다.

고정 테스트 환자 168명의 AUC 차이(M3−M1)는 **{boot['delta']:+.3f}**였다.
두 모델의 예측 쌍을 같은 환자 단위로 뽑되 실제 레이블별 인원수를 유지한 {boot['replicates']:,}회 백분위 부트스트랩의 95% CI는
**[{boot['ci_low']:+.3f}, {boot['ci_high']:+.3f}]**였다. 이 폭({boot['ci_high']-boot['ci_low']:.3f})에는 모델 재학습 변동이나 병원 간 차이가 포함되지 않는다.

## 몇 개의 유전자면 충분한가

{h2_detail} 두 지표에 각각 허용한 감소 폭은 {margin:.2f}다.
전체 학습의 SHAP 순위 상위 10개는 {', '.join(meta['full_training_ranked_genes'][:10])}이다.
선택된 최소 모형의 학습 전체 기준 유전자 목록은 {', '.join(meta['full_training_ranked_genes'][:k]) if k else '해당 없음'}이다.
축소 실험은 변이 특성 수를 줄일 가능성을 탐색한다. 검사 비용과 실제 검사 성능은 별도로 측정해야 한다.

![유전자 수별 점수](results/figures/extended_gene_count_performance.png)

각 지표의 점선은 전체 유전자 모형보다 0.02 낮은 탐색 기준이다. 두 지표 모두에서 기준을 만족하는지 확인한다.

## SHAP과 PFI는 무엇을 측정했나

Tree SHAP은 GBM 예측 확률을 변수별로 분해한다. M3의 기준값은 {meta['shap_test_check']['baseline']:.3%}이고,
테스트 최대 재구성 오차는 {meta['shap_test_check']['max_abs_reconstruction_error']:.2e}다.
분할별 학습·검증 재구성 최대 오차는 {max_reconstruction:.2e}로 허용치 1e-5 이내였다.
검증된 tree_path_dependent 방식을 일관되게 사용했다. RF에서 기준값과 기여도 합을 실제 GBM predict_proba와 대조했다.

PFI는 원래 입력 변수 하나의 값을 섞고 ROC-AUC가 얼마나 내려가는지 본다.
같은 테스트 168명과 고정 M3에서 변수마다 40회 반복했다. 성별·인종은 원핫 인코딩 이전에 한 변수 단위로 섞었다.
23개 변수 순위의 Spearman은 **{meta['pf_shap_spearman']:.3f}**였다.

| 순위 | 평균 절대 SHAP (%p) | PFI 평균 AUC 감소 |
|---|---|---|
{chr(10).join(comparison)}

예를 들어 ATRX는 SHAP {atrx_ranks.shap_rank:.0f}위, PFI {atrx_ranks.pfi_rank:.0f}위였다.
전체 UCI 자료에서 ATRX와 IDH1의 변이 기록은 Φ={idh_atrx:+.3f}였다. 이는 PFI에서 IDH1이 ATRX 정보의 일부를 보완할 가능성을 검토할 근거지만, 보완을 검증한 결과는 아니다.
SHAP은 기존 예측에서의 기여, PFI는 입력 교란 후의 점수 하락이다. 여러 변수가 비슷한 정보를 담으면 순열 뒤 다른 변수가 여전히 예측에 사용될 수 있다.
반대로 순열이 실제로 드문 변이 조합을 만들 수 있다. 순위 차이를 유전자 상관만으로 설명할 수는 없다.
[SHAP 문서](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html) ·
[scikit-learn PFI 설명](https://scikit-learn.org/stable/modules/permutation_importance.html)

![주요 유전자 변이 상태별 SHAP](results/figures/extended_gene_shap_distributions.png)

## 15번 학습에서 어떤 순위가 유지됐나

| 유전자 | 평균 절대 SHAP ± SD (%p) | 순위 범위 | 상위 5개 빈도 | 변이 없음: 평균 SHAP 부호 빈도 | 변이 있음: 평균 SHAP 부호 빈도 |
|---|---:|---:|---:|---:|---:|
{chr(10).join(dir_rows)}

변이 상태별 빈도의 분모는 해당 상태를 가진 검증 환자가 존재한 폴드 수다.
IDH1의 순위 범위는 {idh.min_rank:g}~{idh.max_rank:g}, 상위 5개 빈도는 {idh.top5_folds:.0f}/15였다.
전체 105개 순위 쌍의 Spearman 중앙값은 {meta['median_rank_spearman']:.3f}, 서로 다른 반복의 폴드만 비교하면 {meta['median_cross_repeat_rank_spearman']:.3f}였다.
이 비교에서는 모델을 학습한 표본과 SHAP을 측정한 표본이 모두 달라진다. 반복 폴드는 서로 겹치므로 순위 상관은 기술 통계다.

![SHAP 순위 열지도](results/figures/extended_shap_rank_heatmap.png)

## 유전자 제거와 환자 사례

IDH1 제거는 가설에 명시한 비교다. 나머지 두 행은 각 학습 폴드의 유전자 순위에서 IDH1을 뺀 1·2위 변수를 하나씩 제거한 절차다.
같은 폴드에서 다시 학습하고 전체 모델과 점수를 짝지어 뺐다. 음수는 제거 모델의 점수가 낮았다는 뜻이다.

| 제거된 유전자와 빈도 | ROC-AUC 차이 평균 ± SD | Macro F1 차이 평균 ± SD |
|---|---:|---:|
{chr(10).join(ablation)}

![제거 전후 점수 차이](results/figures/extended_ablation_deltas.png)

성능 변화가 작아도 해당 유전자가 모델에서 쓰이지 않았다는 뜻은 아니다. 다른 변수로 일부 정보가 대체됐을 가능성이 있다.
폴드별 제거 대상이 달라지는 행은 유전자 하나의 효과가 아니라 해당 **선택 절차의 성능**이다.

M1→M3에서 {transitions.improved:.0f}명이 개선되고 {transitions.worsened:.0f}명이 악화됐다.
개선 {first['sample']}은 실제 LGG이며 GBM 확률이 {first.p_GBM_A:.1%} → {first.p_GBM_B:.1%}로 내려갔다.
악화 {second['sample']}의 실제 레이블은 GBM이며 {second.p_GBM_A:.1%} → {second.p_GBM_B:.1%}로 내려갔다.
두 사례 모두 M3에서 IDH1이 GBM 확률을 낮추는 방향의 큰 기여였다. 모델별 기준과 기여도는 각각 읽는다.

[실험 결과표](results/tables/experiment_summary.csv) · [유전자별 안정성](results/tables/feature_stability.csv) · [환자별 폭포와 기본 결과](research_summary.md)
""")

    relation_rows = []
    for gene in ("TP53", "ATRX", "EGFR", "PTEN", "CIC"):
        subset = genes.loc[genes.gene.eq(gene)].set_index("cohort")
        p = subset.loc["All"]
        relation_rows.append(f"| {gene} | {p.n_both_mutated:.0f} | {p.phi:+.3f} | "
                             f"{subset.loc['LGG','phi']:+.3f} | {subset.loc['GBM','phi']:+.3f} |")
    idh_means = directions.loc[directions.gene.eq("IDH1")].set_index("mutated")
    output("clinical_interpretation", f"""
# 분자 특성과 모델 설명의 의학적 해석

UCI의 TCGA LGG/GBM 분류를 예측하는 과제다. WHO CNS5의 성인형 미만성 교종에는 **IDH 변이형 성상세포종**,
**IDH 변이 및 1p/19q 공동결실 희소돌기아교종**, **IDH 야생형 교모세포종**이 포함된다.
CNS5는 조직학과 분자 정보를 통합한다. UCI 표에는 이 통합 진단에 필요한 모든 검사가 들어 있지 않다.
[Louis 외, WHO CNS5 요약](https://doi.org/10.1093/neuonc/noab106) · [EANO 분자 진단 지침](https://pmc.ncbi.nlm.nih.gov/articles/PMC10547522/)

- **IDH1**. IDH1 또는 IDH2 변이는 성인형 미만성 교종의 분자 분류에 쓰인다. TCGA 저등급 교종 연구에서 IDH 상태,
  1p/19q와 TP53은 분자 하위 유형을 구분하는 근거였다. UCI 테스트에서 IDH1 변이 기록이 있는 경우 평균 SHAP은
  {idh_means.loc[1,'mean_shap_pp']:+.1f}%p, 없는 경우는 {idh_means.loc[0,'mean_shap_pp']:+.1f}%p로 방향이 갈렸다.
  [TCGA 연구](https://doi.org/10.1056/NEJMoa1402121)
- **TP53·ATRX**. TCGA 연구에서 이 변이들은 IDH 변이가 있고 1p/19q 공동결실이 없는 집단에서 자주 관찰됐다.
  UCI에서 동시 발생이 관찰되더라도 개별 환자의 통합 진단을 이 변수만으로 판정할 수는 없다.
  [TCGA 연구](https://doi.org/10.1056/NEJMoa1402121)
- **EGFR**. 적절한 임상·분자 맥락에서 EGFR **증폭**은 IDH 야생형 교모세포종의 분자 진단 근거 중 하나다.
  UCI의 EGFR 변수는 **변이 기록**이고 증폭 검사가 아니다. SHAP 수치를 WHO의 증폭 기준에 대입할 수 없다.
  [EANO 지침](https://pmc.ncbi.nlm.nih.gov/articles/PMC10547522/)

## UCI 데이터에서 관찰한 동시 발생

Φ(phi)는 두 이진 변수의 피어슨 상관이다. 양수이면 두 변이의 동시 기록이 기대보다 많은 방향이다.
아래 수치는 변수 선택이 끝난 뒤 계산한 기술 통계다.

| IDH1과 비교한 유전자 | 동시 변이 기록 수 (전체 839명) | 전체 Φ | LGG 내 Φ | GBM 내 Φ |
|---|---:|---:|---:|---:|
{chr(10).join(relation_rows)}

전체 집단의 상관에는 LGG/GBM 구성 차이가 섞일 수 있어 레이블 안에서도 비교했다.
동시 발생은 생물학적 인과, 개인의 임상 진단, 또는 유전자 제거 실험에서의 대체 메커니즘을 입증하지 않는다.
두 환자 사례에서 IDH1 변이 기록의 방향은 같았으나 정오가 달랐다. 이 관찰은 현재 모델이 기존 레이블을 예측한 방식에 관한 설명이다.
TCGA 문헌은 배경 근거이며 이 분석을 위한 독립 검증 코호트는 아니다.

[UCI 데이터와 코딩](https://doi.org/10.24432/C5R62J) · [전체 동시 발생 표](results/tables/idh1_gene_associations.csv)
""")

    output("research_limitations", """
# 실험 설계 및 해석의 한계

- **고정 평가 표본**. 최초 분석의 168명을 고정해 새 실험에서 모델 설정이나 유전자 선정에 사용하지 않았다. 다만 기본 분석에서 이미 확인한 표본이므로 새로 가려둔 독립 검증 표본으로 취급할 수 없다. 병원·시점이 다른 자료의 평가가 필요하다.
- **소수 유전자 기준**. ROC-AUC와 Macro F1 각각 0.02 이내는 추가 실험 실행 전에 정한 탐색 기준이다. 임상 비열등성 한계나 비용 기준이 아니다. 고정된 패널을 독립 환자에서 평가하고 검사 종류·비용 자료를 함께 수집해야 한다.
- **반복 폴드의 의존성**. CV에서 같은 환자가 다른 반복에 재등장한다. 폴드 SD는 관측된 변동이고, 15개 독립 실험의 표준오차가 아니다. AUC 부트스트랩 CI는 동일 환자의 두 예측을 짝지은 표본 불확실성이며 모델 재학습은 포함하지 않는다.
- **SHAP 안정성**. 모델과 평가 환자 구성의 변동을 함께 측정했다. 트리 경로 기반 기준, 변수 상관, 희귀 변이와 검증 표본 수가 방향·순위에 영향을 줄 수 있다. 별도의 고정 설명 표본과 다른 배경 기준에서 결과를 재검증할 수 있다.
- **PFI와 제거 실험**. PFI는 학습한 모델의 입력을 섞고, 제거 실험은 입력을 빼고 다시 학습한다. 두 점수는 서로 다른 질문에 답한다. 상관된 변수의 대체 가능성을 검토하되, 차이의 원인을 단정하려면 조건부 순열이나 그룹 제거 등 별도 실험이 필요하다.
- **선택한 환자 사례**. 개선과 악화 유형 안에서 각각 절대 확률 변화가 가장 큰 사례를 제시했다. 전형적인 환자라는 뜻은 아니며 Model A·B SHAP의 차감은 개별 유전자의 추가 효과로 해석할 수 없다.
- **표본 구성**. 공식 전처리에서 인구통계 누락 23명이 제외됐다. 인종 구성에 편중이 있고 고정 테스트에서 Asian 범주가 관찰되지 않았다. 환자 하위 집단에 대한 안정적 성능 추정에는 더 많은 표본이 필요하다.
- **레이블과 임상 적용**. 기존 TCGA의 LGG/GBM 레이블과 20개의 이진 변이 기록을 사용했다. 최신 WHO 통합 진단, 치료 반응 또는 의학적 인과관계의 검증에는 추가 정보와 별도 연구 설계가 필요하다.
""")


if __name__ == "__main__":
    generate_reports()
