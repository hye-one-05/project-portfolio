"""Generate the Korean research summary from the verified experiment."""
import pandas as pd

from .data_processing import EXPLANATIONS, LABELS, ROOT, TABLES


def create_report(audit, train, test, cv, metrics, patients, transitions, cases,
                  validations, importance, directions):
    a, b, d = (metrics.loc[name] for name in ("Model A", "Model B", "B minus A"))
    wins = transitions.loc["Total", "improved"]
    losses = transitions.loc["Total", "worsened"]
    primary = "improved" if "improved" in cases else "largest_change"
    sample = cases[primary]
    selected = patients.loc[sample]
    local = pd.read_csv(EXPLANATIONS / "selected_case_contributions.csv")
    local = local[local.case_type.eq(primary)]
    top_gene = next(feature for feature in importance.index
                    if feature not in {"Age_at_diagnosis", "Gender", "Race"})
    direction = directions[directions.gene.eq(top_gene)].set_index("mutated")
    mutation = pd.read_csv(TABLES / "mutation_prevalence.csv", index_col="gene")
    study = mutation.loc[top_gene]
    summary = [
        "# 유전자 변이 정보를 추가하면 같은 환자의 뇌교종 예측은 어떻게 달라지는가?",
        "",
        "## 1. 연구 배경",
        "뇌교종 분류에서 분자 정보는 중요한 근거다. WHO CNS5는 조직학과 분자 정보를 함께 사용한다. "
        "이 과제는 UCI가 제공한 TCGA의 기존 LGG/GBM 분류를 대상으로, 입력 정보의 범위가 달라지면 모델의 판단이 어떻게 달라지는지 살펴본다.",
        "",
        "## 2. 연구 목적",
        "진단 당시 나이·성별·인종에 20개 유전자의 변이 기록을 추가하면, 같은 평가 환자에서 "
        "분류 성능과 개별 예측 확률이 얼마나 달라지는지 확인한다. Tree SHAP으로 두 모델의 예측 근거를 비교한다.",
        "",
        "## 3. 데이터",
        f"UCI Glioma Grading Clinical and Mutation Features(CC BY 4.0). 원본 {audit['raw_shape'][0]}건에서 "
        f"인구통계 정보가 없는 {audit['excluded_rows']}건(LGG 12, GBM 11)을 제외한 공식 전처리본 "
        f"{audit['analysis_shape'][0]}건을 사용했다. LGG 487건(0), GBM 352건(1), 입력 23개이며 전처리본에 결측 셀은 없다.",
        "원본 862건의 Case_ID는 고유했다. 분석 특성과 레이블이 같은 두 행은 원본에서 서로 다른 환자였다. "
        "두 환자를 유지하고 같은 입력 프로필은 항상 같은 분할에 넣었다. Project는 실제로 Grade와 일대일 대응했다. "
        "Project, Case_ID, Primary_Diagnosis는 학습에 쓰지 않았다.",
        "",
        "## 4. 연구 방법",
        f"층화 그룹 5분할의 첫 분할을 사용해 학습 {len(train)}건(GBM {sum(train.Grade)}), "
        f"평가 {len(test)}건(GBM {sum(test.Grade)})으로 나눴다. 시드는 42다. 학습 세트 안에서도 동일한 층화 그룹 5-fold로 교차검증했다.",
        "Dummy는 학습 데이터의 다수 클래스만 예측한다. Model A는 인구통계 변수 3개를, Model B는 변이 변수 20개까지 사용한다. "
        "두 랜덤포레스트는 트리 400개, 최소 리프 표본 4개, max_features=sqrt를 동일하게 적용했다. "
        "성별·인종의 원핫 인코더는 각 학습 폴드에서만 적합했다. 분할과 모델 설정을 고정하고 테스트에서는 튜닝하지 않았다.",
        "TreeExplainer의 interventional 설정은 학습 환자 100명을 배경으로 시험했다. "
        "Model A의 확률 재구성 오차가 사전 허용치 1e-5를 넘어 두 모델 모두 같은 tree_path_dependent 설정으로 전환했다. "
        "이 설정의 기준값은 학습 표본의 트리 경로 빈도를 바탕으로 한다. "
        "두 모델 모두 기준값과 모든 SHAP 값을 더해 GBM의 predict_proba를 재구성하는지 검산했다. "
        "성별·인종은 각 원핫 열의 기여도를 환자 안에서 합쳐 원래 변수로 표시했다.",
        "",
        "## 5. 실험 결과",
        "| 모델 | 정확도 | 균형 정확도 | GBM 정밀도 | GBM 재현율 | LGG 정밀도 | LGG 재현율 | Macro F1 | ROC-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model in ("Dummy", "Model A", "Model B"):
        summary.append(f"| {model} | " + " | ".join(f"{v:.3f}" for v in metrics.loc[model]) + " |")
    summary += [
        "",
        f"테스트 Macro F1은 {a.macro_f1:.3f}에서 {b.macro_f1:.3f}로 변했다(차이 {d.macro_f1:+.3f}). "
        f"ROC-AUC 차이는 {d.roc_auc:+.3f}, GBM 재현율 차이는 {d.recall_GBM*100:+.1f}%p였다. "
        "Dummy는 GBM을 예측하지 않아 GBM 정밀도는 정의되지 않으며, 표에는 0으로 기록했다.",
        "학습 5-fold Macro F1 평균(표준편차)은 " +
        ", ".join(f"{model} {group.macro_f1.mean():.3f} ({group.macro_f1.std():.3f})"
                  for model, group in cv.groupby("model")) + "이다.",
        "",
        "![테스트 성능](results/figures/model_performance.png)",
        "",
        f"전체 {len(test)}건 중 A 오답·B 정답은 {wins}건, A 정답·B 오답은 {losses}건이었다. "
        f"LGG의 개선/악화는 {transitions.loc['LGG','improved']}/{transitions.loc['LGG','worsened']}건, "
        f"GBM은 {transitions.loc['GBM','improved']}/{transitions.loc['GBM','worsened']}건이다. "
        "성별·인종·연령별 세부 건수는 탐색용 표에 기록했다.",
        "",
        "### 전역 SHAP",
        "![전역 SHAP 벌떼](results/figures/shap_beeswarm_model_b.png)",
        "",
        "각 점은 평가 환자 한 명이다. x축은 GBM 예측 확률에 더해진 기여도(%p)다. "
        "양수는 GBM 쪽, 음수는 LGG 쪽이다. 색은 각 특성 안에서 실제 값의 크기를 보여준다. "
        "유전자에서 낮음은 0(변이 기록 없음), 높음은 1(변이 기록 있음)이다.",
        f"{top_gene}의 평균 SHAP은 변이 기록 없음에서 {direction.loc[0,'mean_shap_pp']:+.1f}%p "
        f"(n={direction.loc[0,'n']}), 있음에서 {direction.loc[1,'mean_shap_pp']:+.1f}%p "
        f"(n={direction.loc[1,'n']})였다. 데이터 전체에서 {top_gene} 변이 기록 비율은 "
        f"LGG {study.fraction_LGG:.1%}, GBM {study.fraction_GBM:.1%}였다. "
        "레이블별 분자 프로필 차이를 모델이 예측에 활용했는지 볼 수 있다. 점별 기여는 다른 입력과 함께 달라진다.",
        "",
        "![평균 절대 SHAP](results/figures/shap_importance_model_b.png)",
        "",
        "막대는 기여도의 크기를 평가 환자에서 평균낸 값이다. 방향은 벌떼 그림으로 읽는다. "
        "상위 변수는 " + ", ".join(f"{f} {v:.2f}%p" for f, v in importance.head(5).items()) +
        "였다. 값은 이 데이터와 모델에서 사용한 예측 신호의 크기를 나타낸다.",
        "",
        "### 같은 환자의 예측",
        f"대표 사례 {sample}은 {'개선 사례 중' if primary == 'improved' else '전체 사례 중'} "
        f"절대 확률 변화가 가장 컸다. 실제 {LABELS[selected.actual]}, A {LABELS[selected.pred_A]} "
        f"(GBM {selected.p_GBM_A:.1%}), B {LABELS[selected.pred_B]} (GBM {selected.p_GBM_B:.1%}), "
        f"변화 {selected.delta_p_GBM*100:+.1f}%p다.",
    ]
    for name in ("Model A", "Model B"):
        value = validations[name]
        contributions = local[local.model.eq(name)]
        top = contributions.loc[contributions.shap_pp.abs().nlargest(3).index]
        summary += [
            f"- {name}의 기준값 {value['baseline']:.1%}. 주요 항목은 " +
            ", ".join(f"{r.feature}={r.feature_value} ({r.shap_pp:+.1f}%p)" for r in top.itertuples()) +
            f". 테스트 전체에서 확률 재구성 최대 절대 오차는 {value['max_abs_reconstruction_error']:.2e}였다.",
            f"  ![{name} 폭포](results/figures/shap_waterfall_{primary}_{name[-1].lower()}.png)",
        ]
    if "worsened" in cases:
        worse = patients.loc[cases["worsened"]]
        summary += ["", f"악화 사례 중 확률 변화가 가장 큰 {cases['worsened']}은 실제 {LABELS[worse.actual]}이며, "
                    f"GBM 예측 확률이 {worse.p_GBM_A:.1%}에서 {worse.p_GBM_B:.1%}로 변했다."]
    summary += [
        "",
        "## 6. 결과 해석",
        "두 모델의 기준값과 기여 항목을 각각 읽으면 같은 환자에게 새 입력이 들어왔을 때 판단이 어떻게 달라졌는지 볼 수 있다. "
        "SHAP은 각 모델이 자신의 기준 예측을 해당 환자의 예측으로 바꾸는 과정을 분해한다. "
        "두 모델은 별도로 학습했으므로 A·B SHAP을 직접 차감해 개별 유전자의 효과로 해석할 수 없다. "
        "변이의 SHAP 값은 예측 기여이며, 원인이나 치료 효과를 판별하려면 다른 연구 설계가 필요하다.",
        "",
        "## 7. 한계와 확인 방법",
        "- TCGA의 기존 LGG/GBM 레이블에서 계산한 결과다. 현대 WHO 분류는 조직학과 여러 분자 기준을 함께 사용한다. "
        "이 표의 이진 변이 기록은 특정 분자 검사나 유전자 증폭 측정을 대체할 수 없다.",
        "- 공식 전처리에서 결측 환자 23명이 제외됐고 인종별 표본 수가 크게 다르다. 하위 집단 표는 관찰값으로 해석한다.",
        "- 평가 환자 168명에서 얻은 모델 비교다. 성능 차이의 표본 불확실성과 병원 간 이동성을 평가하려면 "
        "독립 병원 표본, 시간 분할 및 확률 보정 검증이 필요하다.",
        "- SHAP의 크기와 순위는 모델, 배경 표본, 변수 상관에 의존한다. 추가 검증에서는 배경 표본을 바꾸고 "
        "같은 환자에서 설명의 안정성을 비교할 수 있다.",
        "",
        "## 8. 결론",
        f"이 평가 표본에서 변이 정보를 추가한 랜덤포레스트의 Macro F1 변화는 {d.macro_f1:+.3f}였고, "
        f"환자별로는 {wins}건이 개선되고 {losses}건이 악화됐다. 개별 SHAP은 각 모델이 그 결정을 내린 근거를 확인하는 데 쓰였다.",
        "",
        "## 9. 참고문헌",
        "1. Tasci et al. (2022). Glioma Grading Clinical and Mutation Features. UCI ML Repository. https://doi.org/10.24432/C5R62J (CC BY 4.0).",
        "2. Lundberg & Lee (2017). A Unified Approach to Interpreting Model Predictions. https://proceedings.neurips.cc/paper/7062-a-unified-approach-to-interpreting-model-predictions",
        "3. SHAP TreeExplainer 문서. https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html",
        "4. Louis et al. (2021). The 2021 WHO Classification of Tumors of the Central Nervous System: a summary. https://doi.org/10.1093/neuonc/noab106",
        "5. Integrating explainable artificial intelligence and light gradient boosting machine for glioma grading. https://www.sciencedirect.com/science/article/pii/S2949953424000262",
    ]
    (ROOT / "research_summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
