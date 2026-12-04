"""Readable effect-size comparison, sensitivity figures and conditional prediction report."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1]
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import make_figures as style
from fit_models import save_csv,save_json
OUT=ROOT/'results/food_definition_sensitivity';FIG=OUT/'figures';FIG.mkdir(exist_ok=True)
style.FIGURES=FIG;style.MANIFEST=[]
read=lambda n:pd.read_csv(OUT/f'{n}.csv')
load=lambda n:json.loads((OUT/f'{n}.json').read_text(encoding='utf-8'))
effects=read('effect_size_contrasts');mid=read('midrange_effect_summary');changes=read('effect_size_point_changes')
tests=read('omnibus_interaction_tests');cv=read('cross_validation_metrics');gains=read('cross_validation_improvements')
desc=read('definition_descriptives');support=read('odor_group_support');prov=load('provenance')
scenarios=[('with_spices',False),('with_spices',True),('without_spices',False),('without_spices',True)]
names={'with_spices':'향신료 포함','without_spices':'향신료 제외'}
rowlabels=['향신료 포함 / 평균 조정','향신료 포함 / 기울기 추가','향신료 제외 / 평균 조정','향신료 제외 / 기울기 추가']
order=['familiarity','food_main','food_interaction']
labels=['익숙함 기준','음식 주효과','음식 상호작용']
def select(frame,definition,slopes):return frame[(frame.definition==definition)&(frame.odor_slopes==slopes)].iloc[0]
def ci(r):return f'{r.estimate:.2f} [{r.ci_lower:.2f}, {r.ci_upper:.2f}]'
def mdtable(frame):
 return '\n'.join(['| '+' | '.join(map(str,frame.columns))+' |','| '+' | '.join(['---']*len(frame.columns))+' |']+
  ['| '+' | '.join(map(str,row))+' |' for row in frame.itertuples(index=False,name=None)])

fig,axes=plt.subplots(1,3,figsize=(15.0,6.4),sharey=True)
for panel,(lo,hi) in zip(axes,[(10,20),(40,50),(80,90)]):
 panel.axvline(0,color='#84919B',lw=.9,ls='--')
 lo_all=[];hi_all=[]
 for i,(definition,slopes) in enumerate(scenarios):
  r=select(effects[effects['from'].eq(lo)],definition,slopes)
  color=style.BLUE if definition=='with_spices' else style.TEAL
  panel.errorbar(r.estimate,i,xerr=[[r.estimate-r.ci_lower],[r.ci_upper-r.estimate]],fmt='s' if slopes else 'o',
    color=color,capsize=4,ms=7)
  panel.text(r.ci_upper+.09,i,f'{r.estimate:.2f}',va='center',fontsize=10)
  lo_all.append(r.ci_lower);hi_all.append(r.ci_upper)
 panel.set(title=f'익숙함 {lo}→{hi}점',xlabel='쾌적성 대비의 집단 간 차이 (점)',
   xlim=(min(min(lo_all),0)-.25,max(max(hi_all),0)+.65))
 panel.grid(axis='x')
axes[0].set_yticks(range(4),rowlabels);axes[0].invert_yaxis()
for panel in axes[1:]:panel.tick_params(axis='y',labelleft=False)
style.export(fig,'16_food_definition_effect_sizes','향신료 정의와 냄새별 기울기 조정에 따른 효과 크기',
 '동일 1,090명·10,800건·73종. 효과 크기는 익숙함 10점 대비의 음식 선택-미선택 차이이며 점별 95% 이원 군집 t 구간입니다. 원은 냄새 평균까지 조정, 사각형은 냄새별 선형 익숙함 기울기 추가입니다. 서로 다른 모형 추정치의 차이 자체에 대한 구간은 아닙니다.')

fig,axes=plt.subplots(1,2,figsize=(13.5,6.2),gridspec_kw={'width_ratios':[1.1,1]})
for definition,offset,color in [('with_spices',-.16,style.BLUE),('without_spices',.16,style.TEAL)]:
 vals=[cv[(cv.definition==definition)&(cv.model==m)].iloc[0].rmse for m in order]
 axes[0].barh(np.arange(3)+offset,vals,height=.28,color=color,label=names[definition])
 for i,v in enumerate(vals):axes[0].text(v+.12,i+offset,f'{v:.3f}',va='center',fontsize=10)
axes[0].set(yticks=range(3),yticklabels=labels,xlim=(0,27),xlabel='사람 단위 교차검증 RMSE (점)')
axes[0].invert_yaxis();axes[0].grid(axis='x')
axes[0].legend(loc='lower center',bbox_to_anchor=(.5,1.02),ncol=2,frameon=False,fontsize=10)
direct=gains[gains.reference_definition.ne(gains.added_definition)].copy().reset_index(drop=True)
for i,r in direct.iterrows():
 axes[1].errorbar(r.rmse_improvement,i,xerr=[[r.rmse_improvement-r.ci_lower],[r.ci_upper-r.rmse_improvement]],
  fmt='o',color=style.TEAL,capsize=5)
 axes[1].text(r.ci_upper+.012,i,f'{r.rmse_improvement:.3f}',va='center',fontsize=11)
axes[1].set(yticks=[0,1],yticklabels=['음식 주효과 모형','음식 상호작용 모형'],
  xlim=(-.04,.49),ylim=(1.7,-.7),xlabel='향신료 제외에 따른 RMSE 감소 (점)')
axes[1].axvline(0,color='#84919B',ls='--',lw=.9);axes[1].grid(axis='x')
style.export(fig,'17_food_definition_cross_validation','음식 연상 정의를 바꿨을 때 새 참여자 예측은 달라지는가',
 '동일 관측·사람 단위 5겹 분할. 익숙함 기준 예측은 두 정의에서 동일하게 재사용했습니다. 오른쪽은 향신료 포함 RMSE-제외 RMSE와 고정 검증 예측의 참여자 짝 부트스트랩 2,000회 95% 구간입니다. 이 그래프는 음식 정의 비교이며 냄새별 고정 기울기 전후의 예측 비교는 아닙니다.')
save_json(style.MANIFEST,OUT/'figure_manifest.json')

ko=[];pretty=[]
for definition,slopes in scenarios:
 r=select(mid,definition,slopes)
 ko.append({'음식 연상 정의':names[definition],'냄새별 선형 기울기 추가':slopes,
  '익숙함 40→50점 집단 대비':r.estimate,'표준오차':r.standard_error,'점별 95% CI 하한':r.ci_lower,
  '점별 95% CI 상한':r.ci_upper,'중간 대비 원 p':r.p_value_mid_contrast,
  '조건별 세 대비 Holm p':r.p_holm_within_3,'전체 12개 대비 Holm p':r.p_holm_all_12,
  '전체 곡선 상호작용 원 p':r.p_value_whole_curve,'네 전체 검정 Holm p':r.p_holm_all_4})
 pretty.append({'음식 정의':names[definition],'냄새별 기울기 추가':'있음' if slopes else '없음',
  '40→50점 집단 대비 [95% CI]':ci(r),'표준오차':f'{r.standard_error:.3f}',
  '전체 곡선 원 p':f'{r.p_value_whole_curve:.4f}','전체 곡선 Holm p':f'{r.p_holm_all_4:.4f}'})
save_csv(pd.DataFrame(ko),OUT/'핵심효과크기_비교표.csv')
cvko=[]
for definition in ['with_spices','without_spices']:
 row={'음식 정의':names[definition]}
 for name,label in zip(order,labels):row[label+' RMSE']=cv[(cv.definition==definition)&(cv.model==name)].iloc[0].rmse
 cvko.append(row)
save_csv(pd.DataFrame(cvko),OUT/'음식정의별_교차검증표.csv')

b=select(mid,'with_spices',False);a=select(mid,'with_spices',True)
b0=select(mid,'without_spices',False);a0=select(mid,'without_spices',True)
percent_with=(b.estimate-a.estimate)/b.estimate*100
percent_without=(b0.estimate-a0.estimate)/b0.estimate*100
sewith=(a.standard_error/b.standard_error-1)*100
sewithout=(a0.standard_error/b0.standard_error-1)*100
cvtable=pd.DataFrame([{'음식 정의':r['음식 정의'],**{k:f'{v:.3f}' for k,v in r.items() if k!='음식 정의'}} for r in cvko])
gainrows=[]
for definition in ['with_spices','without_spices']:
 gm=gains[(gains.reference_definition==definition)&(gains.added_definition==definition)&
  (gains.reference_model=='familiarity')&(gains.added_model=='food_main')].iloc[0]
 gi=gains[(gains.reference_definition==definition)&(gains.added_definition==definition)&
  (gains.reference_model=='food_main')&(gains.added_model=='food_interaction')].iloc[0]
 gainrows.append({'음식 정의':names[definition],'주효과 RMSE 감소':f'{gm.rmse_improvement:.3f} ({gm.percent_improvement:.2f}%)',
  '상호작용 추가 감소 [95% 구간]':f'{gi.rmse_improvement:+.3f} [{gi.ci_lower:+.3f}, {gi.ci_upper:+.3f}]'})
gainframe=pd.DataFrame(gainrows)
support_counts=support.groupby('definition').both_at_least_10.sum()
report=f'''# 향신료 정의와 냄새별 기울기 조정 비교

2026년 10월 17일. **향신료를 음식 연상 정의에서 제외해도 중간 익숙함 구간의 집단 간 대비는 유지됐다. 냄새별 선형 기울기를 추가로 조정하면 점추정은 줄었지만 크게 사라지지는 않았다.** 다만 구간별 유의성은 다중검정 가족에 민감하며, 전체 곡선 검정과 특정 구간의 검정을 구분해야 한다.

음식 정의를 비교한 사람 단위 교차검증에서는 향신료 제외 모형의 RMSE가 조금 더 낮았다. 두 정의 모두 상호작용을 추가한 예측 개선은 확인되지 않았다. 이미 기존 결과를 확인한 뒤 추가한 탐색적 민감도 분석이며, 성능이 더 좋은 쪽을 음식 연상의 ‘정답 정의’로 선정한 것은 아니다.

## 같은 행에서 음식 정의만 변경

향신료 포함은 과일·향신료·빵·마늘·생선 중 하나 이상 선택, 제외는 과일·빵·마늘·생선 중 하나 이상 선택으로 정의했다. 관련 항목을 모두 미선택하면 0, 판정 불가이면 결측으로 남겼다.

두 정의 모두 판정 가능한 **1,090명·10,800건·73종**을 사용했다. 향신료 제외는 행 삭제가 아니라 음식 항목 중 향신료만 선택한 **1,999건(전체의 {1999/10800*100:.2f}%)을 음식 선택에서 미선택으로 재분류**하는 것이다. 다른 네 음식 항목도 선택한 경우는 음식 선택으로 유지했다.

| 정의 변경 상태 | 평가 건수 |
| --- | --- |
| 두 정의 모두 음식 미선택 | 3,922 |
| 포함에서는 선택, 제외에서는 미선택 | 1,999 |
| 두 정의 모두 음식 선택 | 4,879 |

향신료 포함의 음식 선택은 6,878건(63.69%), 제외는 4,879건(45.18%)이다. 같은 냄새에서 두 상태가 각 10건 이상인 냄새는 포함 {support_counts['with_spices']:.0f}종, 제외 {support_counts['without_spices']:.0f}종이었다. 사람을 두 집단으로 나눈 것이 아니라 냄새 평가 행의 상태를 바꾼 것이다.

## 효과 크기를 같은 척도로 비교

효과 크기는 **익숙함 10점 차이에 대응하는 쾌적성 대비의 음식 선택−미선택 차이**다. 예를 들어 기존 40→50점의 1.39점은 음식 선택의 익숙함 대비와 미선택의 익숙함 대비를 뺀 값이다. 실제 반복 노출의 인과효과나 두 집단의 단순 평균 차이가 아니다.

네 모형 모두 사람·냄새 고정 절편, 동일한 익숙함 자연 스플라인(3자유도, 매듭 33·67), 강도·강도²·제시 순서를 유지했다. ‘기울기 추가 없음’도 냄새의 평균은 이미 조정한 모형이다. 추가 모형은 냄새마다 선형 익숙함 기울기가 다를 수 있게 했다. 완전히 자유로운 냄새별 비선형 곡선을 적합한 것은 아니다.

{mdtable(pd.DataFrame(pretty))}

표의 신뢰구간은 중간 구간 대비의 점별 95% 이원 군집 t 구간이다. **오른쪽 p값은 세 상호작용 계수를 함께 검정한 전체 곡선 검정이며, 40→50점 대비 자체의 p값과 다르다.** 네 전체 검정을 함께 보정한 Holm p값도 제시했다.

## 냄새별 기울기 조정이 효과와 오차에 미친 변화

- 향신료 포함: 중간 대비 **{b.estimate:.3f}점에서 {a.estimate:.3f}점**으로 {b.estimate-a.estimate:.3f}점 감소했다. 점추정 기준 약 {percent_with:.1f}% 감소이며 표준오차는 {b.standard_error:.3f}에서 {a.standard_error:.3f}으로 약 {sewith:.1f}% 커졌다.
- 향신료 제외: **{b0.estimate:.3f}점에서 {a0.estimate:.3f}점**으로 {b0.estimate-a0.estimate:.3f}점 감소했다. 점추정 기준 약 {percent_without:.1f}% 감소이며 표준오차는 {b0.standard_error:.3f}에서 {a0.standard_error:.3f}으로 약 {sewithout:.1f}% 커졌다.

따라서 기존 포함 정의에서 전체 p값이 0.0037에서 0.0469로 커졌다는 것만 보고 ‘효과가 거의 없어졌다’고 말하는 것은 부정확하다. 중간 구간의 점추정 변화는 약 0.15점이고 불확실성도 조금 커졌다. 다만 전체 곡선 검정은 세 계수와 공분산을 함께 사용하므로 이 한 구간의 추정·오차 변화만으로 전체 p값 변화를 완전히 설명할 수는 없다.

향신료 제외−포함의 중간 대비 점추정 차이는 기울기 추가 전 {b0.estimate-b.estimate:+.3f}점, 추가 후 {a0.estimate-a.estimate:+.3f}점이다. 이는 집단 구성이 달라진 두 정의의 기술적 추정 비교이며, 그 변화량 자체가 통계적으로 유의한지 별도로 검정한 결과는 아니다. 서로 다른 모형 신뢰구간의 겹침만으로 변화의 유의성을 판단하지 않았다.

![세 익숙함 구간의 네 조건 비교](../food_definition_sensitivity/figures/16_food_definition_effect_sizes.png)

세 구간 전체 수치는 `effect_size_contrasts.csv`에 있다. 낮은 10→20점과 높은 80→90점 구간의 집단 간 차이는 네 조건에서 모두 불확실했다.

## 다중검정 범위를 넓혔을 때의 해석

기존 조건별 세 구간의 Holm 보정을 그대로 계산하면 중간 구간 p값은 포함·평균 조정 {b.p_holm_within_3:.4f}, 포함·기울기 추가 {a.p_holm_within_3:.4f}, 제외·평균 조정 {b0.p_holm_within_3:.4f}, 제외·기울기 추가 {a0.p_holm_within_3:.4f}다.

이번 네 조건의 세 구간을 모두 묶은 **12개 대비 Holm 보정**에서는 각각 {b.p_holm_all_12:.4f}, {a.p_holm_all_12:.4f}, {b0.p_holm_all_12:.4f}, {a0.p_holm_all_12:.4f}다. 이 기준에서는 향신료 제외·냄새 평균 조정의 중간 대비만 0.05 미만이다. 보정 가족을 넓혔기 때문에 기존 표의 보정 p와 달라지며, 기존 결과를 잘못 계산했다는 뜻은 아니다. 점별 95% 구간이 0을 포함하지 않아도 다중검정 보정 p는 0.05 이상일 수 있다.

방향과 규모가 대체로 유지된다는 점과 모든 구간·사양에 대해 강한 확증적 근거가 확보됐다는 주장은 구분한다. 이 분석은 원래부터 탐색적 민감도 비교다.

## 음식 정의에 따른 사람 단위 교차검증

기존 동일 사람 단위 5겹 분할과 같은 10,800건을 사용했다. 향신료 포함의 검증 예측과 정의에 의존하지 않는 익숙함 기준 예측은 재사용하고, 향신료 제외의 주효과·상호작용 혼합모형 10개를 새로 학습했다. 사람·냄새 랜덤 절편, 설명변수의 개인 평균·편차, 강도와 제시 조건은 동일하게 적용했다.

{mdtable(cvtable)}

{mdtable(gainframe)}

같은 모형끼리 정의를 바꾸면 음식 주효과 모형의 RMSE는 **{direct.iloc[0].rmse_improvement:.3f}점** 낮아졌다(고정 검증 예측의 참여자 짝 부트스트랩 95% 구간 {direct.iloc[0].ci_lower:.3f}~{direct.iloc[0].ci_upper:.3f}). 상호작용 모형은 {direct.iloc[1].rmse_improvement:.3f}점 낮아졌다({direct.iloc[1].ci_lower:.3f}~{direct.iloc[1].ci_upper:.3f}). 따라서 이 검증 조건에서는 향신료 제외 정의의 예측 오차가 더 작았다.

그러나 제외 정의에서도 주효과에 상호작용을 추가한 이득의 구간은 0을 포함했다. 가장 낮은 RMSE를 기록했다는 사실만으로 상호작용의 추가 가치가 확인됐다고 판단하지 않는다. RMSE 약 24점이 남고, 같은 자료에서 검토한 대안 정의이므로 외부 검증 없이 실용성을 크게 주장할 수 없다.

![음식 정의에 따른 예측 비교](../food_definition_sensitivity/figures/17_food_definition_cross_validation.png)

이 교차검증은 **음식 정의 비교**다. 위 고정효과 추론에서 냄새별 기울기를 추가한 전후의 예측 성능 비교는 하지 않았다. 추론용 고정효과 모형과 예측용 혼합모형의 역할을 혼동하지 않는다. 예측은 익숙함·강도·묘사 응답을 이미 받은 새 사람의 기존 냄새 평가에 한정되고, 구간은 고정된 검증 예측을 사람별로 재표집한 것으로 재학습·겹 재배정·새 냄새의 불확실성을 모두 포함하지 않는다.

## 연구에 반영할 설명

“향신료를 제외한 대안 정의에서도 음식 연상과 익숙함의 관계 차이는 관찰됐고, 중간 구간의 점추정은 비슷한 규모를 유지했다. 냄새별 선형 기울기를 추가로 조정하면 추정치는 다소 감소하고 불확실성은 커졌다. 대안 정의의 예측 오차는 조금 더 작았지만 상호작용의 추가 예측 가치는 여전히 확인되지 않았다. 구간별 통계적 근거는 다중검정 범위에 민감해 탐색적 결과로 해석한다.”

음식 정의를 바꾸면 측정하려는 연상과 집단 구성도 바뀐다. 향신료가 심리적으로 음식인지 아닌지를 통계적으로 판정한 것이 아니며, 결과가 더 좋아 보이는 정의만 남겨서는 비교의 의미가 사라진다. 기존 포스터와 주 분석을 유지하고 두 정의를 함께 민감도 결과로 제시할 수 있다.

## 저장 파일과 재실행

- [고정한 비교 설계](../../docs/food_definition_sensitivity_protocol.md)
- `results/food_definition_sensitivity/핵심효과크기_비교표.csv`, `음식정의별_교차검증표.csv`
- 전체 대비·표준오차·보정: `effect_size_contrasts.csv`, `midrange_effect_summary.csv`, `omnibus_interaction_tests.csv`, `effect_size_point_changes.csv`
- 분류 변경: `classification_audit.csv`, `definition_transition_counts.csv`, `definition_descriptives.csv`, `odor_group_support.csv`
- 새 자료: `data/processed/analysis_food_definition_comparison.csv`
- 적합·예측·불확실성: `models`, `cv_without_spices`, `cross_validation_predictions.csv`, `cross_validation_improvements.csv`, `bootstrap_improvements.csv`
- 그래프: PNG 300dpi·SVG 두 종, `figures` 폴더
- 재실행: `run_food_definition_sensitivity.ps1`, 점검 결과 `validation.json`

주 분석 모형·추론 절차는 [기존 음식 연상 분석](음식연상_분석결과.md)과 같다. 이원 군집 공분산 근거는 [Cameron 등](https://doi.org/10.1198/jbes.2010.07136), 자연 스플라인은 [R 공식 문서](https://search.r-project.org/R/refmans/splines/html/ns.html)를 따른다. 기존 원자료·정제본·결과·포스터·발표 자료는 보존했다.
'''
reports = ROOT / 'results/reports'
reports.mkdir(parents=True, exist_ok=True)
(reports / '향신료정의와_냄새기울기_민감도결과.md').write_text(report,encoding='utf-8')
if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
print('Saved sensitivity report, two Korean summary tables, two PNG/SVG figures.')
