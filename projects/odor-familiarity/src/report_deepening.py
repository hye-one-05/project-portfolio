"""Research figures and a numeric, literature-linked extension report."""
from pathlib import Path
import sys, json, hashlib, textwrap
ROOT=Path(__file__).resolve().parents[1]
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import make_figures as style
from scipy import stats
from fit_models import save_csv, save_json
OUT=ROOT/'results/deepening'
FIG=OUT/'figures'; FIG.mkdir(exist_ok=True)
style.FIGURES=FIG

def read(name): return pd.read_csv(OUT/(name+'.csv'))
def load(name): return json.loads((OUT/(name+'.json')).read_text(encoding='utf-8'))
def table(frame):
    return '\n'.join(['| '+' | '.join(map(str,frame.columns))+' |','| '+' | '.join(['---']*len(frame.columns))+' |']+
          ['| '+' | '.join(map(str,row))+' |' for row in frame.itertuples(index=False,name=None)])
def coef(model,term): return next(c for c in load(model)['coefficients'] if c['term']==term)
def ptext(p): return '<0.001' if p<.001 else f'{p:.3f}'

nl=read('nonlinear_curve'); contrasts=read('nonlinear_10point_contrasts')
tests=read('extension_tests'); norms=load('norm_split_summary')
cv=read('cross_validation_metrics').set_index('model')
improve=read('cross_validation_improvements'); retest=load('retest_results')
baseline=coef('D0_linear_random_slopes','familiarity_within_10')
mod=coef('D2b_norm_interaction','familiarity_within_10:valence_z')
modnl=coef('D2d_spline_norm_interaction','familiarity_within_10:valence_z')

fig,axes=plt.subplots(1,2,figsize=(12.7,5.7),gridspec_kw={'width_ratios':[1.45,1]})
ax=axes[0]
ax.fill_between(nl.familiarity,nl.ci_lower,nl.ci_upper,color=style.TEAL,alpha=.18,label='점별 95% CI')
ax.plot(nl.familiarity,nl.difference_from_50,color=style.TEAL,lw=2.5,label='개인 내 스플라인 관련성')
ax.plot(nl.familiarity,baseline['estimate']*(nl.familiarity-50)/10,color=style.BLUE,ls='--',label='선형 비교 모형')
ax.axhline(0,color='#9BA5AD',lw=.8)
ax.set(xlabel='익숙함 원점수',ylabel='익숙함 50점 대비 쾌적성 차이 (점)',xlim=(7,100))
ax.legend(fontsize=9); ax.grid()
ax=axes[1]
for i,row in contrasts.iterrows():
    ax.errorbar(i,row.estimate,yerr=[[row.estimate-row.ci_lower],[row.ci_upper-row.estimate]],fmt='o',color=style.TEAL,capsize=5)
    ax.text(i,row.ci_upper+.22,f'{row.estimate:.2f}',ha='center')
ax.set(xticks=range(3),xticklabels=['10→20','40→50','80→90'],xlabel='익숙함의 10점 차이',ylabel='대응하는 쾌적성 차이 (점)',ylim=(0,8.7))
ax.grid(axis='y')
style.export(fig,'08_nonlinear_familiarity','익숙함과 쾌적성의 관계는 일정한 기울기인가',
 '본 실험 1,094명·10,805건. 자연 3차 스플라인 3자유도, 사람·냄새 랜덤 절편·기울기. 강도·제시 조건 및 개인 평균 조정. CI는 관련성의 점별 Wald 구간이며 개인 예측구간이나 인과효과가 아닙니다.')

mc=read('moderation_curve'); ms=read('moderation_nonlinear_curve')
fig,axes=plt.subplots(1,2,figsize=(12.7,5.7),sharex=True,sharey=True)
for ax,frame,title in zip(axes,[mc,ms],['선형 익숙함 모형','익숙함 비선형성 추가 조정 (40→50점 대비)']):
    ax.fill_between(frame.norm_pleasantness,frame.ci_lower,frame.ci_upper,color=style.BLUE,alpha=.16)
    ax.plot(frame.norm_pleasantness,frame.slope_per10,color=style.BLUE,lw=2.5)
    ax.axhline(0,color='#7F8A94',lw=.9,ls='--'); ax.grid()
    ax.set(title=title,xlabel='다른 참여자가 평가한 냄새 쾌적성 평균 (점)',xlim=(20,76))
axes[0].set_ylabel('익숙함 10점 차이에 대응하는 쾌적성 차이 (점)')
style.export(fig,'09_independent_norm_moderation','전반적으로 쾌적한 냄새에서 관련성이 더 큰가',
 '참조 집단 545명과 검증 집단 549명을 분리했습니다. 냄새 고정효과, 사람 랜덤 절편·기울기와 냄새 랜덤 기울기를 조정했습니다. 음영은 추정한 참조값에 조건부인 95% Wald CI입니다. 두 패널은 서로 다른 조건부 대비입니다.')

fig,axes=plt.subplots(1,2,figsize=(12.7,5.7),gridspec_kw={'width_ratios':[1,1.1]})
order=['baseline','linear','spline']; labels=['강도·조건 기준','선형 익숙함 추가','곡선 익숙함 추가']
for i,(name,label) in enumerate(zip(order,labels)):
    value=cv.loc[name,'rmse']; axes[0].barh(i,value,color=[style.BLUE,style.TEAL,'#215E6C'][i],height=.56)
    axes[0].text(value+.25,i,f'{value:.2f}',va='center')
axes[0].set(yticks=range(3),yticklabels=labels,xlim=(0,30),xlabel='교차검증 RMSE (점, 작을수록 좋음)')
axes[0].invert_yaxis(); axes[0].grid(axis='x')
for i,row in improve.iterrows():
    axes[1].errorbar(row.rmse_improvement,i,xerr=[[row.rmse_improvement-row.ci_lower],[row.ci_upper-row.rmse_improvement]],fmt='o',color=style.TEAL,capsize=4)
    axes[1].text(row.ci_upper+.06,i,f'{row.rmse_improvement:.2f}',va='center')
axes[1].set(yticks=range(3),yticklabels=['기준→선형','기준→곡선','선형→곡선'],xlim=(-.15,3),xlabel='RMSE 감소 (점, 클수록 좋음)')
axes[1].invert_yaxis(); axes[1].axvline(0,color='#7F8A94',lw=.9,ls='--'); axes[1].grid(axis='x')
style.export(fig,'10_new_participant_validation','익숙함 정보는 새 참여자 예측에 얼마나 도움이 되는가',
 '사람 단위 5겹 교차검증, 기존에 관측된 냄새. 익숙함·강도 응답을 이미 얻은 새로운 참여자를 예측합니다. 오른쪽은 같은 참여자의 예측 오차를 함께 재표집한 2,000회 부트스트랩 구간이며 모형 재학습의 불확실성은 포함하지 않습니다.')

rp=read('retest_partial_plot'); x=rp.residual_delta_familiar_10.to_numpy(); y=rp.residual_delta_pleasant.to_numpy()
fig,ax=plt.subplots(figsize=(9.5,6.7))
ax.scatter(x*10,y,s=25,alpha=.45,color=style.BLUE,edgecolors='none')
gx=np.linspace(x.min(),x.max(),150)
lo=np.minimum(retest['ci_lower']*gx,retest['ci_upper']*gx)
hi=np.maximum(retest['ci_lower']*gx,retest['ci_upper']*gx)
ax.fill_between(gx*10,lo,hi,color=style.TEAL,alpha=.18)
ax.plot(gx*10,retest['estimate_per10_change']*gx,color=style.TEAL,lw=2.5)
ax.axhline(0,color='#9AA5AE',lw=.8); ax.axvline(0,color='#9AA5AE',lw=.8)
ax.set(xlabel='익숙함 변화의 조정 잔차 (점)',ylabel='쾌적성 변화의 조정 잔차 (점)')
ax.grid()
ax.text(.03,.97,f"Δ익숙함 10점당 Δ쾌적성 {retest['estimate_per10_change']:.2f}점\n95% CI {retest['ci_lower']:.2f}~{retest['ci_upper']:.2f}",transform=ax.transAxes,va='top',bbox={'facecolor':'white','edgecolor':'none','alpha':.85})
style.export(fig,'11_retest_change','동일한 사람과 냄새의 두 시점 변화도 함께 움직이는가',
 '본 실험과 겹치지 않는 60명·6종·360쌍. 강도 변화와 사람·냄새 고정효과를 조정한 부분 회귀 그림. 구간은 참여자 군집 t(59) 구간입니다. 무작위 노출 대조군이 없는 동반 변화이며 인과효과가 아닙니다.')
save_json(style.MANIFEST,OUT/'figure_manifest.json')

key=tests.set_index('test')
contrast_table=pd.DataFrame({'익숙함 구간':[f'{r["from"]:.0f}→{r["to"]:.0f}' for _,r in contrasts.iterrows()],
    '쾌적성 차이':[f'{r.estimate:.2f}' for _,r in contrasts.iterrows()],
    '95% CI':[f'{r.ci_lower:.2f}~{r.ci_upper:.2f}' for _,r in contrasts.iterrows()]})
normeffect=coef('D2b_norm_interaction','familiarity_within_10')
vc=np.array(load('D2b_norm_interaction')['covariance'])
names=load('D2b_norm_interaction')['coefficient_names']
fi=names.index('familiarity_within_10'); mi=names.index('familiarity_within_10:valence_z')
normcontr=[]
for value in [30,50,70]:
    a=np.zeros(len(names)); a[fi]=1; a[mi]=(value-50)/20
    beta=normeffect['estimate']+(value-50)/20*mod['estimate']; se=np.sqrt(a@vc@a)
    normcontr.append({'norm_pleasantness':value,'estimate':beta,'ci_lower':beta-1.96*se,'ci_upper':beta+1.96*se})
save_csv(pd.DataFrame(normcontr),OUT/'moderation_selected_contrasts.csv')
cvtable=pd.DataFrame({'모형':labels,'RMSE':[f'{cv.loc[x,"rmse"]:.2f}' for x in order],
                     'MAE':[f'{cv.loc[x,"mae"]:.2f}' for x in order]})
var=load('D0_linear_random_slopes')['variance_components']
sd={r['grp']:r['sdcor'] for r in var if r.get('var1')=='familiarity_within_10' and r.get('var2') is None}
nsens=read('moderation_nonlinear_sensitivity_test').iloc[0]
qtest=read('nonlinear_sensitivity_test').iloc[0]
report=f'''# 익숙함과 쾌적성 관계의 심화 연구 결과

2026년 10월 17일. 연구 질문을 **“평균적으로 양의 관계인가”에서 “관계의 형태·냄새 맥락·시간 변화·예측 가치가 어떻게 다른가”로 확장했다.** 기존 결과를 확인한 뒤 문헌을 바탕으로 설계한 탐색적 확장이다. 본 실험과 정제 규칙을 보존하고, 별도의 재검사 자료를 추가로 분석했다.

## 연구의 기여와 선행연구와의 연결

후각의 익숙함–쾌적성 관련성 자체는 새로운 발견이 아니다. Delplanque 등(2008)은 냄새의 정서적 성격에 따라 그 관계가 다름을 보고했고, 2015년 반복 노출 실험에서는 노출 후 쾌적성 변화가 초기 쾌적성에 의존했다. 이번 연구는 공개 자료에서 개인 내 관련성을 분리하고, 관계의 비선형성, 독립 참조 집단을 이용한 맥락 차이, 별도 표본의 시간 변화, 새로운 참여자 예측을 함께 검토한 재분석이다. [2008년 논문](https://doi.org/10.1093/chemse/bjn014), [2015년 논문](https://doi.org/10.3389/fpsyg.2015.00920).

각 분석의 기준과 추가 시점은 [확장 분석 설계](../../docs/deepening_protocol.md)에 정리했다. 자료는 [Bierling 등(2025)](https://doi.org/10.1038/s41597-025-04644-2)의 [Zenodo v3](https://doi.org/10.5281/zenodo.15657278)다.

## 관계는 하나의 직선으로 충분히 설명되지 않았다

본 실험 1,094명·10,805건·73종에서 자연 3차 스플라인 3자유도를 적합했다. 익숙함의 각 기저를 개인별로 중심화했고 개인 평균 익숙함, 강도의 개인 내·간 차이, 세트·제시 순서·그룹을 조정했다. 사람과 냄새 모두의 랜덤 절편·선형 익숙함 기울기를 포함했다. 같은 랜덤 구조의 선형 모형과 비교한 ML 우도비는 χ²(2)={key.loc['familiarity_nonlinearity','lr']:.2f}, 원 p={key.loc['familiarity_nonlinearity','p_value']:.3g}, 세 검정의 Holm 보정 p={key.loc['familiarity_nonlinearity','p_holm']:.3g}였다. AIC는 {key.loc['familiarity_nonlinearity','aic_reduction']:.2f} 감소했다.

{table(contrast_table)}

모든 10점 차이에 동일한 4.14점을 적용하는 표현은 관계를 단순화한다. 선택한 세 구간에서 관련성의 크기가 달랐으며, 중간 구간보다 높은 익숙함 구간에서 더 큰 점수 차이가 추정됐다. 이 곡선을 포화 효과나 특정 신경 기전이라고 단정할 근거는 없다. 응답 척도, 미측정 경험, 표본 구성도 형태에 영향을 줄 수 있다. 강도 제곱항을 추가한 보조 분석에서도 비선형성에 대한 우도비는 {qtest.lr:.2f}, p={qtest.p_value:.3g}였다.

![비선형 관련성과 선택 구간의 대비](../deepening/figures/08_nonlinear_familiarity.png)

## 전반적으로 쾌적한 냄새에서 관련성이 더 컸다

545명·5,381건으로 냄새별 평균 쾌적성 참조값을 만들고, 이들과 겹치지 않는 549명·5,424건에서 상호작용을 검증했다. 냄새당 참조 평가는 최소 39건이었다. 참조 평균은 20.62~75.28점이므로 이 범위 바깥을 해석하지 않는다.

선형 익숙함 모형에서 냄새의 참조 쾌적성이 20점 높을 때 개인 내 익숙함 기울기는 {mod['estimate']:.2f}점 더 컸다(95% CI {mod['ci_lower']:.2f}~{mod['ci_upper']:.2f}). 이는 **익숙함 10점 차이에 대응하는 쾌적성 차이**의 추가 변화다. 상호작용의 χ²(1)={key.loc['independent_norm_moderation','lr']:.2f}, Holm 보정 p={key.loc['independent_norm_moderation','p_holm']:.3g}였다. 예를 들어 참조 쾌적성이 30점인 냄새에서는 기울기 {normcontr[0]['estimate']:.2f}점, 70점에서는 {normcontr[2]['estimate']:.2f}점이 추정됐다.

익숙함 자체의 비선형성을 추가 조정한 민감도 분석에서도 상호작용은 {modnl['estimate']:.2f}점(95% CI {modnl['ci_lower']:.2f}~{modnl['ci_upper']:.2f}), 추가·제거 우도비 p={nsens.p_value:.3g}였다. 따라서 단순히 익숙함 구간이 다르다는 것만으로 설명되지는 않았다. 이 민감도 검정은 추가 탐색으로, 최초 세 검정의 Holm 보정 가족에 포함하지 않았다.

선행연구에서 조사한 냄새별 평균의 상관과 이번 연구에서 추정한 개인 내 기울기는 분석 단위가 다르다. 여기의 참조값은 불변의 ‘본래 쾌적성’이 아니라 다른 참여자들이 보고한 평균이다. 구간은 이 추정 참조값에 조건부이며 참조 집단 재표집의 불확실성을 완전히 포함하지 않는다. 다른 무작위 분할에서의 안정성과 외부 규준을 이용한 검증도 후속 과제다.

![참조 쾌적성에 따른 관계 변화](../deepening/figures/09_independent_norm_moderation.png)

## 별도 재검사 표본에서도 변화량의 관련성이 나타났다

본 실험과 참여자가 겹치지 않는 60명·6종·두 시점 720행을 일대일 연결했다. 360개 사람–냄새 조합 모두 핵심 점수가 완전해 제외된 쌍은 없었다. 쾌적성 변화에 익숙함 변화/10, 강도 변화/10, 사람 고정효과와 냄새 고정효과를 회귀했다. 고정효과 설계행렬은 67열·계수 67로 식별됐다.

익숙함 변화 10점 차이는 쾌적성 변화 **{retest['estimate_per10_change']:.2f}점**과 관련됐다. 참여자 군집 t(59) 95% CI는 {retest['ci_lower']:.2f}~{retest['ci_upper']:.2f}점, 원 p={retest['p_value']:.4f}, Holm 보정 p={key.loc['retest_change_association','p_holm']:.4f}였다. 같은 사람·냄새의 시간에 따라 변하지 않는 차이가 제거된다는 점에서 본 실험의 단면 비교를 보완한다.

그러나 평균 익숙함은 재검사에서 1.66점 낮았고 평균 쾌적성 변화는 +0.13점이었다. **재검사 자체가 전반적으로 익숙함이나 호감을 높였다는 결과가 아니다.** 변화량의 동반 변화를 분석한 것이다. 노출 빈도를 무작위 조작한 대조군이 없고, 변화량의 측정오차·회귀평균·시점별 공통 원인이 남는다. 선정된 여섯 냄새는 본 실험의 중간 평가에 기초하므로 전체 냄새를 대표하는 무작위 표본도 아니다.

![재검사 변화량의 부분 회귀](../deepening/figures/11_retest_change.png)

## 익숙함은 예측에 도움이 됐지만 개인 예측 오차는 남았다

사람 단위 5겹 교차검증을 했다. 모든 사람의 평가가 하나의 검증 겹에만 들어갔고, 각 겹의 검증 냄새는 학습에도 관측됐다. 새로운 사람의 랜덤 절편은 사용하지 않았다. 설명변수의 개인 평균은 익숙함·강도 응답에서 계산하며 쾌적성은 사용하지 않는다. 따라서 이는 **익숙함과 강도 정보를 이미 얻은 새 사람의 기존 냄새 평가**를 예측하는 범위다. [구조화 자료 교차검증의 근거](https://doi.org/10.1111/ecog.02881).

{table(cvtable)}

기준 대비 곡선 모형의 RMSE는 {improve.iloc[1].rmse_improvement:.2f}점, {improve.iloc[1].percent_improvement:.2f}% 감소했다. 참여자 단위 2,000회 짝 부트스트랩의 감소량 95% 구간은 {improve.iloc[1].ci_lower:.2f}~{improve.iloc[1].ci_upper:.2f}점이다. 선형 대비 곡선 모형의 추가 개선은 {improve.iloc[2].rmse_improvement:.2f}점, 약 {improve.iloc[2].percent_improvement:.2f}%로 작았다(95% 구간 {improve.iloc[2].ci_lower:.2f}~{improve.iloc[2].ci_upper:.2f}점). 다섯 겹 모두 곡선 모형의 RMSE가 선형 모형보다 낮았다.

이 구간은 이미 저장한 검증 예측을 사람별로 재표집한 것으로, 매번 학습을 반복하는 구간이 아니다. 겹 분할 변동, 학습 모형 불확실성, 외부 표본 차이를 모두 포함하지 않는다. 곡선 모형에서도 RMSE {cv.loc['spline','rmse']:.2f}점이 남으므로 개인 점수를 정밀하게 맞춘다고 주장할 수 없다. 1~100 범위를 벗어난 검증 예측도 곡선 모형에서 {int(cv.loc['spline','out_of_range_predictions'])}건이었다. 값을 임의로 잘라 오차를 개선하지 않았다.

![새 참여자 교차검증](../deepening/figures/10_new_participant_validation.png)

## 평균 관계의 뒤에 기울기의 변동이 있다

랜덤 기울기를 허용한 선형 비교 모형의 평균 개인 내 기울기는 {baseline['estimate']:.2f}점이다. 사람별 기울기의 추정 표준편차는 {sd['participant_id']:.2f}점, 냄새별 기울기의 추정 표준편차는 {sd['odor_id']:.2f}점이다. 모두 익숙함 10점 단위다. 이는 평균 기울기 추정의 표준오차와 다르다.

사람당 평가가 대부분 10개이므로 개인별 기울기는 부분 풀링으로 추정했다. `random_slope_shrinkage.csv`의 조건부 추정치를 개인별 유의성 검사나 고정된 취향 진단으로 사용하지 않는다. 분산 0의 검정은 모수 공간의 경계 문제를 가지므로 통상적인 카이제곱 우도비 p값을 붙이지 않았다. [혼합모형 근거](https://doi.org/10.18637/jss.v067.i01).

## 검증과 한계

추가 혼합모형과 교차검증 적합 23개는 모두 수렴했고 특이 적합은 없었다. 각 고정효과 설계행렬은 완전 계수였고, 우도비 비교 시 실제 설계공간의 포함 관계를 수치 점검했다. 본 실험 입력 해시는 기존과 같고 정제 CSV 및 기존 결과는 보존했다. 현재 R 4.5.0·lme4 1.1.37과 프로젝트 Python 통계 환경을 사용했다. 실행 로그의 R 로케일 초기화 메시지는 모형의 적합 경고와 구분된다.

신뢰구간과 우도비 검정은 Gaussian 혼합모형의 가정에 의존한다. 기존에 확인한 잔차 이분산성과 1~100 경계 문제를 완전히 해결한 것은 아니다. 결측 선택, 농도·보관 조건, 측정오차와 문화적 표본의 제약도 남는다. 매개효과나 신경 기전은 검증하지 않았다. 추가 검정과 민감도 분석을 탐색적으로 공개하고 결과에 따라 주 모형이나 표본을 유리하게 바꾸지 않았다.

## 포스터와 발표의 중심 문장

“익숙함과 쾌적성의 관계는 양의 평균 기울기로 요약되지만 일정하지 않았다. 관계의 크기는 익숙함 구간과 냄새의 전반적인 쾌적성에 따라 달랐고, 별도 재검사 표본의 변화량에서도 관련성이 관찰됐다. 익숙함 정보는 새 참여자 예측을 개선했으나 곡선 모형의 추가 예측 이득은 작았다.”

이 결과는 단순 노출 효과를 입증했다는 뜻이 아니다. 등록 작품명은 유지하고, 부제로 “비선형성·냄새 맥락·시간 변화와 예측 검증”을 사용할 수 있다.

## 결과 파일과 재실행

추가 표·적합 기록은 `results/deepening`, 새 그래프 네 종의 PNG 300dpi·SVG는 그 안의 `figures`에 있다. 최종 검정 표는 `extension_tests.csv`이며 `primary_tests.csv`는 재검사 분석을 합치기 전 두 검정의 중간 보정표다. 모형식·공분산·경고·R 적합 객체를 함께 보관했다.

현재 환경에서 `run_deepening.ps1`로 추가 모형, 별도 재검사, 부트스트랩 오차 비교와 보고서·그림을 다시 생성한다. 원자료 정제를 다시 하지 않으며 원래 본 실험 결과도 덮어쓰지 않는다.
'''
reports = ROOT / 'results/reports'
reports.mkdir(parents=True, exist_ok=True)
(reports / '심화연구_결과보고서.md').write_text(report,encoding='utf-8')
save_json({'nonlinear_test':key.loc['familiarity_nonlinearity'].to_dict(),
           'moderation':mod,'moderation_after_nonlinearity':modnl,'retest':retest,
           'cv_metrics':cv.reset_index().to_dict(orient='records'),
           'cv_improvements':improve.to_dict(orient='records'),
           'nonlinear_contrasts':contrasts.to_dict(orient='records')},OUT/'headline_results.json')
print('Generated 4 figures (PNG/SVG), headline JSON, and extension report.')
