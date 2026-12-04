"""Write the Korean interpretation from saved numerical outputs."""
from pathlib import Path
import json
import sys
ROOT = Path(__file__).resolve().parents[1]
import pandas as pd

LABELS = {
    'M1_ols': 'M1 일반 회귀', 'M2_crossed': 'M2 사람과 냄새의 혼합모형',
    'M3_within_between': 'M3 개인 내 관계를 구분한 주 모형',
    'S2_quadratic_random_odor': '강도 곡선과 냄새 랜덤효과',
    'S3_linear_fixed_odor': '강도 선형과 냄새 고정효과',
    'S4_quadratic_fixed_odor': '강도 곡선과 냄새 고정효과',
    'S5_complete10': '10건 모두 완전한 참여자', 'S6_random_slopes': '사람과 냄새의 랜덤 기울기',
}


def mdtable(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |'] +
                     ['| '+' | '.join(map(str,row))+' |' for row in rows])


def interval(row):
    return f'{row.ci_lower:.2f}~{row.ci_upper:.2f}'


def main():
    tables = ROOT / 'results/tables'
    effects = pd.read_csv(tables / 'familiarity_effects.csv').set_index('model')
    coefficients = pd.read_csv(tables / 'model_coefficients.csv')
    models = pd.read_csv(tables / 'model_comparison.csv').set_index('model')
    descriptive = pd.read_csv(tables / 'descriptive_summary.csv').set_index('variable')
    correlations = pd.read_csv(tables / 'descriptive_correlations.csv')
    residual_bins = pd.read_csv(tables / 'main_model_residual_bins.csv')
    main = effects.loc['M3_within_between']
    slope = effects.loc['S6_random_slopes']
    complete = effects.loc['S5_complete10']
    info = json.loads((ROOT / 'results/models/M3_within_between.json').read_text(encoding='utf-8'))
    validation = json.loads((ROOT / 'results/models/numerical_validation.json').read_text(encoding='utf-8'))
    fit = models.loc['M3_within_between']
    baseline_table = mdtable(['모형', '비교하는 익숙함', '10점당 쾌적성 차이', '95% 신뢰구간', 'p'], [
        [LABELS[name], '개인 내 차이' if name=='M3_within_between' else '전체 점수의 차이',
         f'{effects.loc[name].estimate:.2f}', interval(effects.loc[name]), effects.loc[name].p_value_display]
        for name in ['M1_ols','M2_crossed','M3_within_between']])
    sensitivity_names = ['M3_within_between','S2_quadratic_random_odor','S3_linear_fixed_odor','S4_quadratic_fixed_odor']
    sensitivity_table = mdtable(['설정', '개인 내 익숙함 10점당 차이', '95% 신뢰구간'], [
        [('강도 선형과 냄새 랜덤효과' if name=='M3_within_between' else LABELS[name]),
         f'{effects.loc[name].estimate:.2f}', interval(effects.loc[name])] for name in sensitivity_names])
    term_labels = {
        'familiarity_within_10': '자기 평균 대비 익숙함 10점',
        'familiarity_between_10': '개인 평균 익숙함 10점',
        'intensity_within_10': '자기 평균 대비 강도 10점',
        'intensity_between_10': '개인 평균 강도 10점',
    }
    selected = coefficients.loc[coefficients.model.eq('M3_within_between')].set_index('term')
    term_table = mdtable(['설명변수의 차이', '쾌적성 점수 차이', '95% 신뢰구간', 'p'], [
        [label, f'{selected.loc[term].estimate:.2f}', interval(selected.loc[term]), selected.loc[term].p_value_display]
        for term,label in term_labels.items()])
    description_table = mdtable(['점수', '평균', '표준편차', '중앙값', '5~95백분위'], [
        [label, f'{descriptive.loc[key,"mean"]:.2f}', f'{descriptive.loc[key,"std"]:.2f}',
         f'{descriptive.loc[key,"50%"]:.0f}', f'{descriptive.loc[key,"5%"]:.0f}~{descriptive.loc[key,"95%"]:.0f}']
        for key,label in [('familiarity','익숙함'),('intensity','강도'),('pleasantness','쾌적성')]])
    correlation_table = mdtable(['분석 단위', '변수', 'Pearson r'], [
        [row.unit, f'{row.x} / {row.y}', f'{row.pearson_r_descriptive:.3f}'] for row in correlations.itertuples()])
    figure_rows = [
        ('01_score_distributions','핵심 점수의 분포'), ('02_odor_pleasantness_boxplots','냄새별 쾌적성 분포'),
        ('03_descriptive_relationships','개별 평가와 냄새 평균의 관계'), ('04_model_familiarity_estimates','기준 모형별 계수'),
        ('05_adjusted_within_familiarity','주 모형의 개인 내 익숙함 관계'), ('06_sensitivity_comparison','분석 설정과 보조 모형 비교'),
        ('07_main_model_diagnostics','주 모형의 잔차 진단'),
    ]
    figure_table = mdtable(['그림', 'PNG 300dpi', 'SVG 벡터'], [
        [label, f'[열기](../figures/{name}.png)', f'[열기](../figures/{name}.svg)'] for name,label in figure_rows])
    manuscript = f'''# 익숙함과 쾌적성의 관계 분석 결과

2026년 10월 17일. 정제된 1,094명·10,805건·냄새 73종의 평가를 분석했다. **사람과 냄새의 차이를 반영한 뒤에도, 같은 사람이 자기 평균보다 더 익숙하게 평가한 냄새를 더 쾌적하게 평가하는 양의 관계가 나타났다.** 주 모형의 추정치는 익숙함 10점당 쾌적성 **{main.estimate:.2f}점**, 95% 신뢰구간 **{interval(main)}점**이다.

이 결과는 관찰된 관련성이다. 같은 냄새를 반복해서 맡게 하면 더 좋아하게 된다는 인과효과는 이번 자료로 검증하지 않았다. 신뢰구간은 각 모형의 가정에 따른 구간이며 개인별 점수의 예측 범위와 다르다.

## 핵심 연구 질문에 대한 답

자기 평균 익숙함이 50점인 사람이 어떤 냄새를 60점으로 평가한 상황처럼, 자기 평균보다 익숙함이 10점 높은 평가를 비교하면, 강도와 제시 조건을 조정한 주 모형에서 쾌적성은 평균 약 {main.estimate:.2f}점 높다. 이는 1~100점 쾌적성 척도에서의 점수 차이다. 개인 평균의 절대값은 설명을 위한 예이며 실제 참여자 사례를 지칭하지 않는다.

사람과 냄새마다 익숙함의 기울기도 달라질 수 있게 한 보조 모형에서는 **{slope.estimate:.2f}점, 95% 신뢰구간 {interval(slope)}점**이었다. 관계의 방향은 유지됐고 구간은 주 모형보다 넓어졌다. 발표에서는 주 모형과 이 보조 분석을 구분해 함께 설명하는 것이 적절하다.

## 자료의 분포와 기술적 관계

{description_table}

{correlation_table}

개별 평가의 익숙함과 쾌적성 상관은 약 0.357이고, 냄새별 평균을 같은 비중으로 비교한 상관은 약 0.601이다. 서로 다른 분석 단위이므로 두 값을 같은 관계의 강도로 해석하지 않는다. 위 상관은 반복 평가와 강도를 조정한 추론 결과가 아니며 독립 표본 검정의 p값을 붙이지 않았다.

## 일반 회귀와 혼합효과모형

모든 기준 모형은 동일한 10,805건을 사용했다. 공통 조정 변수는 냄새 세트, 제시 순서, 무작위 제시 그룹이다. 세트 1~7은 가정, 8~9는 실험실이므로 세트와 환경을 별개의 독립 효과로 동시에 넣지 않았다.

{baseline_table}

M1은 일반 최소제곱 회귀이며 표의 신뢰구간과 p값에는 참여자·냄새의 이원 군집 표준오차 및 자유도 72의 t 분포를 사용했다. M2는 사람과 냄새의 교차 랜덤 절편을 추가한 모형이다. M3는 익숙함과 강도를 개인 평균과 개인 내 편차로 나눴다. 혼합모형은 ML로 적합했으며 표의 구간은 정규 근사를 이용한 95% Wald 구간이다.

M1과 M2의 계수는 전체 점수의 조건부 관계이고, M3의 계수는 개인 내 상대적 익숙함의 관계다. 세 계수의 비교 단위가 완전히 같지는 않다. 계수 차이를 “개인차가 몇 퍼센트를 설명했다”로 계산하지 않는다.

주 모형의 핵심 설명변수는 다음과 같다.

{term_table}

같은 사람 안에서는 상대적으로 더 강한 냄새를 덜 쾌적하게 평가하는 관계도 나타났다. 개인 평균 익숙함이 높은 사람의 쾌적성 평가도 높은 관계가 있지만, 개인별로 배정된 냄새가 다르므로 이를 순수한 성격이나 타고난 취향의 차이로 해석하지 않는다.

전체 고정효과의 계수와 표준오차, 구간은 [model_coefficients.csv](../tables/model_coefficients.csv), 핵심 익숙함 계수는 [familiarity_effects.csv](../tables/familiarity_effects.csv)에 있다. 매우 작은 p값은 컴퓨터 수치 범위에서 0으로 떨어질 수 있어 해당 숫자 칸은 비워 두고 `p_value_underflow`, `log10_p_value`, `p_value_display`를 함께 기록했다. 표시된 `<0.001`을 p=0으로 해석하지 않는다.

## 분석 설정에 따른 결과

같은 표본에서 강도를 선형으로 표현하거나 제곱항을 추가하고, 냄새를 랜덤효과 또는 고정효과로 반영하는 네 설정을 비교했다.

{sensitivity_table}

네 설정의 추정치는 약 4.02~4.14점으로, 모두 양수이며 95% 신뢰구간이 0을 포함하지 않았다. 따라서 이 자료에서 관찰된 관계는 확인한 네 가지 설정에 걸쳐 유지됐다. 이 검토가 가능한 모든 분석 가정을 검증했다는 의미는 아니다.

추가 보조 분석은 다음과 같다.

- 10건 모두 핵심 점수가 있는 1,042명·10,420건만 사용하면 {complete.estimate:.2f}점, 95% 신뢰구간 {interval(complete)}점이었다.
- 참여자와 냄새 각각에 익숙함의 랜덤 기울기와 절편 간 상관을 허용하면 {slope.estimate:.2f}점, 95% 신뢰구간 {interval(slope)}점이었다. 이 분석은 공통 기울기 가정을 점검하기 위해 추가했으며 최초 네 설정과 구분한다.

## 모형 진단과 해석의 한계

일반 회귀와 혼합모형 및 보조 모형을 합한 {len(models)}개 모형은 모두 수렴했고 설계행렬은 완전 계수였으며 기록된 적합 경고는 없었다. 혼합모형의 특이 적합도 발견되지 않았다. 다만 수렴은 모든 통계적 가정이 만족됐다는 뜻이 아니다.

주 모형의 참여자 랜덤 절편 표준편차는 {info['variance_components']['participant']**0.5:.2f}점, 냄새 랜덤 절편 표준편차는 {info['variance_components']['odor']**0.5:.2f}점, 잔차 표준편차는 {info['variance_components']['residual']**0.5:.2f}점이다. 개인과 냄새별 평가 수준의 차이 및 설명되지 않는 변동이 남아 있다.

조건부 적합값 구간별 잔차 표준편차는 약 {residual_bins.residual_sd.min():.2f}~{residual_bins.residual_sd.max():.2f}점으로 일정하지 않았다. 적합값이 높은 구간과 낮은 구간의 잔차 평균에도 패턴이 있고, 점수는 1~100에 제한돼 있다. 정규성과 등분산성은 완벽하지 않으므로 모형 기반 신뢰구간을 과도하게 정밀한 확정값으로 해석하지 않는다.

사람과 냄새의 랜덤효과를 포함한 조건부 적합값 중 {int(fit.conditional_prediction_outside_1_100_count)}건({fit.conditional_prediction_outside_1_100_count/10805*100:.2f}%)이 1~100 범위 밖이었다. 값을 임의로 잘라 모델을 다시 평가하지 않았다. 선형모형의 범위 제약 한계로 기록했다.

주 모형의 훈련 자료 내 조건부 잔차 RMSE는 {fit.conditional_residual_rmse_training_only:.2f}점이다. 새로운 참여자나 새로운 냄새에 대한 교차검증 성능이 아니며, 개별 쾌적성 점수를 정확히 예측한다고 주장하지 않는다.

핵심 점수가 없는 385건을 제외한 완전 사례 분석이며 결측률은 냄새와 환경에 따라 달랐다. 시료 농도와 보관 조건 등 모든 요인을 조정한 것은 아니다. 일부 참여자의 관측 수가 적고 개인 평균은 평가한 냄새 구성에 의존한다. 관계의 방향이 보조 분석에서 유지돼도 이러한 자료 한계가 사라지는 것은 아니다.

## 그래프와 결과 파일

{figure_table}

발표의 핵심 결과 그림으로는 개인 내 익숙함 관계 그림과 설정별 비교 그림을 우선 사용할 수 있다. 냄새별 전체 분포 그림은 원자료 특성과 평가의 퍼짐을 설명하는 데 사용한다. 그림은 PNG 300dpi와 확대 가능한 SVG를 함께 저장했으며, 세부 통계는 `results/tables`, 모형식과 적합 기록은 `results/models`에 있다.

## 실행과 검증

원자료와 정제 CSV는 변경하지 않았다. 분석 입력 SHA-256은 `{validation['input_sha256']}`이다. 교차 랜덤 절편 모형의 계수, 표준오차와 주변 로그우도를 별도의 희소 Gaussian GLS 행렬 계산으로 대조했다. 최대 계수 차이는 {validation['maximum_absolute_coefficient_difference']:.2e}, 표준오차 차이는 {validation['maximum_absolute_standard_error_difference']:.2e}, 로그우도 차이는 {validation['absolute_log_likelihood_difference']:.2e}로 수치 허용 오차 이내였다.

일반 회귀는 Python statsmodels 0.15.0, 혼합모형은 R 4.5.0의 lme4 1.1.37로 계산했다. 초기 statsmodels 교차모형 시도는 계산 시간이 길어 중단했으며 결과로 사용하지 않았다. 같은 모형식과 ML 기준으로 계산 엔진을 변경했다. 표·그림·검증과 보고서는 저장소의 Python 환경에서 생성했다.

같은 환경에서 `run_analysis.ps1`로 모형, 수치 검증, 그래프와 보고서를 다시 만들 수 있다. 정제부터 다시 하려면 먼저 `run_preparation.ps1`을 실행한다. 분석 조건은 [model_specification.md](../../docs/model_specification.md), 정제 조건은 [data_check.md](data_check.md)에 있다.

방법 구현의 근거는 [lme4의 선형 혼합모형 문서](https://lme4.github.io/lme4/reference/lmer.html)와 [statsmodels의 이원 군집 공분산 문서](https://www.statsmodels.org/stable/generated/statsmodels.stats.sandwich_covariance.cov_cluster_2groups.html)다. 데이터 출처는 [Zenodo v3](https://zenodo.org/records/15657278)다.
'''
    reports = ROOT / 'results/reports'
    reports.mkdir(parents=True, exist_ok=True)
    (reports / 'analysis_results.md').write_text(manuscript, encoding='utf-8')
    print('Saved results/reports/analysis_results.md')


if __name__ == '__main__':
    main()
