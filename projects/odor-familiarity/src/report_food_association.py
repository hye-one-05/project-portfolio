"""Export Korean scientific figures, readable result tables and a bounded interpretation."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1]
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import make_figures as style
from fit_models import save_csv,save_json
OUT=ROOT/'results/food_association'; FIG=OUT/'figures'; FIG.mkdir(exist_ok=True)
style.FIGURES=FIG; style.MANIFEST=[]
read=lambda n:pd.read_csv(OUT/(n+'.csv'))
load=lambda n:json.loads((OUT/(n+'.json')).read_text(encoding='utf-8'))
labels={0:'음식 묘사 미선택',1:'음식 묘사 선택'}
colors={0:style.BLUE,1:style.CORAL}
model_order=['familiarity','food_main','food_interaction']
model_labels=['익숙함 곡선 기준','음식 연상 주효과 추가','음식 연상 상호작용 추가']
prov=load('input_provenance'); d=read('design_data'); desc=read('group_descriptives').set_index('food')
tests=read('interaction_tests'); primary=tests.iloc[0]
curve=read('adjusted_curves'); gaps=read('food_adjusted_gap_by_familiarity')
contrasts=read('familiarity_10point_contrasts'); diff=read('food_difference_in_10point_contrasts')
cv=read('cross_validation_metrics').set_index('model'); gains=read('cross_validation_improvements')
support=read('odor_group_support'); interval=read('selected_interval_support')
foldmetrics=read('cross_validation_metrics_by_fold')

def errbar(ax,x,y,lo,hi,**kwargs):
    return ax.errorbar(x,y,yerr=np.array([np.asarray(y)-np.asarray(lo),np.asarray(hi)-np.asarray(y)]),**kwargs)

fig,axes=plt.subplots(1,2,figsize=(12.6,6.1),gridspec_kw={'width_ratios':[.85,1.35]})
for s in [0,1]:
    n=desc.loc[s,'n']; axes[0].bar(s,n,color=colors[s],width=.55)
    axes[0].text(s,n+120,f'{n:,.0f}건\n({n/len(d)*100:.1f}%)',ha='center',fontsize=11)
    axes[1].hist(d.loc[d.food.eq(s),'familiarity'],bins=np.arange(.5,101,5),density=True,
      histtype='step',linewidth=2.2,color=colors[s],label=labels[s])
axes[0].set(xticks=[0,1],xticklabels=[labels[0],labels[1]],ylabel='평가 건수',ylim=(0,8200))
axes[1].set(xlabel='익숙함 점수',ylabel='집단 내 확률밀도',xlim=(1,100)); axes[1].legend()
for ax in axes: ax.grid(axis='y')
style.export(fig,'12_food_association_support','음식 관련 묘사 선택과 익숙함의 분포',
 '1,090명·10,800건·73종. 과일·향신료·빵·마늘·생선 중 하나 이상 선택 시 음식 연상으로 정의했습니다. 판정 불가 5건을 제외했습니다. 동일 참여자가 두 집단의 관측에 모두 포함될 수 있습니다. 집단별 평균의 단순 비교는 조정 효과가 아닙니다.')

fig,axes=plt.subplots(1,2,figsize=(13.1,6.4),gridspec_kw={'width_ratios':[1.15,1]})
for s in [0,1]:
    z=curve[curve.food.eq(s)&curve.familiarity.between(10,90)]
    axes[0].fill_between(z.familiarity,z.ci_lower,z.ci_upper,color=colors[s],alpha=.14)
    axes[0].plot(z.familiarity,z.estimate,color=colors[s],lw=2.5,label=labels[s])
axes[0].axhline(0,color='#88939C',lw=.8)
axes[0].set(xlabel='익숙함 점수',ylabel='각 집단의 익숙함 50점 대비 쾌적성 차이 (점)',xlim=(10,90))
axes[0].legend(loc='upper left',fontsize=10)
z=gaps[gaps.familiarity.between(10,90)]
axes[1].fill_between(z.familiarity,z.ci_lower,z.ci_upper,color=style.TEAL,alpha=.16)
axes[1].plot(z.familiarity,z.estimate,color=style.TEAL,lw=2.5)
axes[1].axhline(0,color='#88939C',lw=.8,ls='--')
axes[1].set(xlabel='익숙함 점수',ylabel='같은 익숙함에서 음식 선택 - 미선택의 쾌적성 차이 (점)',xlim=(10,90))
axes[0].set_title('집단별 관련 곡선'); axes[1].set_title('음식 연상 집단 간 조정 차이')
for ax in axes: ax.grid()
style.export(fig,'13_food_moderation_curves','음식 연상에 따라 익숙함과 쾌적성의 관계가 다른가',
 f'참여자·냄새 고정효과, 익숙함 자연 스플라인 3자유도, 강도·강도²·제시 순서 조정. 이원 군집 Wald F(3,72)={primary.f_statistic:.2f}, p={primary.p_value:.4f}. 음영은 점별 95% 군집 t 구간이며 개인 예측구간이 아닙니다. 음식 연상을 조작한 인과효과가 아닙니다.')

fig,axes=plt.subplots(1,2,figsize=(12.9,6.2),gridspec_kw={'width_ratios':[1.2,1]})
for s,offset in [(0,-.12),(1,.12)]:
    z=contrasts[contrasts.food.eq(s)]
    errbar(axes[0],np.arange(3)+offset,z.estimate,z.ci_lower,z.ci_upper,
      fmt='o',capsize=4,color=colors[s],label=labels[s])
    for i,r in enumerate(z.itertuples(index=False)):
        axes[0].text(i+offset,r.ci_upper+.18,f'{r.estimate:.2f}',ha='center',fontsize=10)
axes[0].set(xticks=range(3),xticklabels=['10→20','40→50','80→90'],xlabel='익숙함의 10점 차이',
  ylabel='대응하는 쾌적성 차이 (점)',ylim=(-1,10.3))
axes[0].legend(fontsize=10); axes[0].axhline(0,color='#88939C',lw=.8,ls='--'); axes[0].grid(axis='y')
errbar(axes[1],np.arange(3),diff.estimate,diff.ci_lower,diff.ci_upper,fmt='o',capsize=5,color=style.TEAL)
for i,r in diff.iterrows(): axes[1].text(i,r.ci_upper+.16,f'{r.estimate:+.2f}',ha='center',fontsize=11)
axes[1].set(xticks=range(3),xticklabels=['10→20','40→50','80→90'],xlabel='익숙함의 10점 차이',
  ylim=(-2.8,3.5))
axes[1].set_ylabel('쾌적성 차이의 집단 간 차이 (선택 - 미선택, 점)')
axes[1].axhline(0,color='#88939C',lw=.8,ls='--'); axes[1].grid(axis='y')
style.export(fig,'14_food_familiarity_contrasts','곡선의 차이는 어느 익숙함 구간에서 나타나는가',
 '참여자·냄새 고정효과 주 모형의 조정 대비와 점별 95% 이원 군집 t 구간. 오른쪽은 왼쪽 두 대비의 직접 차이입니다. 미선택 집단 내 비유의성을 집단 간 차이로 해석하지 않습니다. 세 집단 간 대비의 Holm 보정 p는 결과표에 함께 제시했습니다.')

fig,axes=plt.subplots(1,2,figsize=(13.1,6.2),gridspec_kw={'width_ratios':[1.2,1]})
for i,name in enumerate(model_order):
    value=cv.loc[name,'rmse']; axes[0].barh(i,value,color=[style.BLUE,style.TEAL,style.CORAL][i],height=.55)
    axes[0].text(value+.2,i,f'{value:.3f}',va='center',fontsize=11)
axes[0].set(yticks=range(3),yticklabels=model_labels,xlabel='검증 RMSE (점, 작을수록 좋음)',xlim=(0,27))
axes[0].invert_yaxis(); axes[0].grid(axis='x')
for i,r in gains.iterrows():
    axes[1].errorbar(r.rmse_improvement,i,xerr=[[r.rmse_improvement-r.ci_lower],[r.ci_upper-r.rmse_improvement]],
      fmt='o',color=style.TEAL,capsize=4)
    axes[1].text(r.ci_upper+.015,i,f'{r.rmse_improvement:+.3f}',va='center',fontsize=10)
axes[1].set(yticks=range(3),yticklabels=['기준→주효과','기준→상호작용','주효과→상호작용'],
  xlabel='RMSE 감소 (점, 양수이면 개선)',xlim=(-.10,.67))
axes[1].invert_yaxis(); axes[1].axvline(0,color='#88939C',ls='--',lw=.9); axes[1].grid(axis='x')
style.export(fig,'15_food_cross_validation','음식 연상 정보는 새 참여자의 쾌적성 예측을 개선하는가',
 '동일 10,800건의 사람 단위 5겹 교차검증. 설명변수의 개인 평균·편차와 사람·냄새 랜덤 절편을 포함하며 새 사람 효과는 0입니다. 기존 냄새와 익숙함·강도·묘사 응답을 이미 받은 사람의 예측입니다. 오른쪽은 고정 검증 예측의 참여자 짝 부트스트랩 2,000회 구간으로 재학습 변동을 포함하지 않습니다.')
save_json(style.MANIFEST,OUT/'figure_manifest.json')

wide=contrasts.pivot(index=['from','to'],columns='food',values='estimate')
summary=[]
for r in diff.to_dict('records'):
    lo,hi=int(r['from']),int(r['to'])
    summary.append({'익숙함 구간':f'{lo}→{hi}','음식 묘사 미선택 쾌적성 차이':wide.loc[(lo,hi),0],
      '음식 묘사 선택 쾌적성 차이':wide.loc[(lo,hi),1],'집단 간 차이 선택-미선택':r['estimate'],
      '집단 간 차이 95% CI 하한':r['ci_lower'],'집단 간 차이 95% CI 상한':r['ci_upper'],
      '집단 간 차이 p':r['p_value'],'세 대비 Holm 보정 p':r['p_holm_three_contrasts']})
save_csv(pd.DataFrame(summary),OUT/'구간별_핵심결과표.csv')
cvko=pd.DataFrame({'모형':model_labels,'검증 관측 수':[int(cv.loc[n,'n']) for n in model_order],
 'RMSE':[cv.loc[n,'rmse'] for n in model_order],'MAE':[cv.loc[n,'mae'] for n in model_order],
 '1~100 범위 밖 예측 수':[int(cv.loc[n,'out_of_range_predictions']) for n in model_order]})
save_csv(cvko,OUT/'교차검증_결과표.csv')

def mdtable(frame):
    return '\n'.join(['| '+' | '.join(frame.columns)+' |','| '+' | '.join(['---']*len(frame.columns))+' |']+
      ['| '+' | '.join(str(x) for x in row)+' |' for row in frame.itertuples(index=False,name=None)])
def fmtci(r): return f"{r['estimate']:.2f} [{r['ci_lower']:.2f}, {r['ci_upper']:.2f}]"
ct=[]
for r in diff.to_dict('records'):
    group=[]
    for s in [0,1]:
        z=contrasts[(contrasts['from']==r['from'])&(contrasts['to']==r['to'])&(contrasts.food==s)].iloc[0]
        group.append(fmtci(z))
    ct.append({'익숙함 구간':f"{r['from']:.0f}→{r['to']:.0f}",'미선택':group[0],'선택':group[1],
      '선택−미선택':fmtci(r),'Holm p':f"{r['p_holm_three_contrasts']:.4f}"})
mt=pd.DataFrame({'모형':model_labels,'RMSE':[f'{cv.loc[n,"rmse"]:.3f}' for n in model_order],
  'MAE':[f'{cv.loc[n,"mae"]:.3f}' for n in model_order],
  '범위 밖 예측':[int(cv.loc[n,'out_of_range_predictions']) for n in model_order]})
gmain=gains.iloc[0]; gint=gains.iloc[2]; mid=diff[(diff['from']==40)&(diff['to']==50)].iloc[0]
st=tests.copy(); st['설정']=['주 분석','두 집단 각 10건 이상인 냄새','집단별 익숙함 5~95% 공통 범위','냄새별 선형 익숙함 기울기 추가']
st=st[['설정','n','participants','odors','f_statistic','p_value']].rename(columns={'n':'관측','participants':'사람','odors':'냄새','f_statistic':'Wald F','p_value':'p'})
st['Wald F']=st['Wald F'].map(lambda x:f'{x:.3f}'); st['p']=st['p'].map(lambda x:f'{x:.4f}')
byfold=foldmetrics.pivot(index='fold',columns='model',values='rmse')
improved_main=int((byfold.familiarity>byfold.food_main).sum())
improved_int=int((byfold.food_main>byfold.food_interaction).sum())
report=f'''# 음식 연상에 따른 익숙함과 쾌적성 관계 분석

2026년 10월 17일. **음식 관련 묘사 선택 여부에 따라 익숙함과 쾌적성 곡선의 차이가 관찰됐지만, 그 차이를 모형에 추가해도 새 참여자 예측의 RMSE는 개선되지 않았다.** 음식 연상 주효과를 추가한 모형의 예측 이득은 작지만 관찰됐고, 상호작용의 추가 예측 가치는 확인되지 않았다. 기존 결과를 확인한 뒤 설계한 탐색적 확장이며 음식 연상을 무작위로 조작한 실험이 아니다.

## 연구 질문과 자료

질문은 “같은 냄새에서도 음식에 관련된 묘사를 선택했는지에 따라 익숙함과 쾌적성의 관계가 다른가”이다. 원자료의 `fruit`, `spices`, `bakery`, `garlic`, `fish` 중 하나 이상 1이면 선택, 다섯 항목 모두 0이면 미선택으로 정의했다. ‘미선택’은 지정 항목을 고르지 않았다는 뜻이며 그 냄새를 음식으로 전혀 연상하지 않았음을 확정하는 지표가 아니다. 쾌적성·역겨움·섭취 가능성은 집단 정의에 사용하지 않았다.

기존 정제본 1,094명·10,805건에서 판정 불가 5건을 제외한 **1,090명·10,800건·73종**이다. 제외된 5건이 4명의 모든 기존 분석 관측을 포함해 참여자 수가 4명 줄었다. 음식 묘사 선택 {desc.loc[1,'n']:,.0f}건({desc.loc[1,'n']/len(d)*100:.1f}%), 미선택 {desc.loc[0,'n']:,.0f}건({desc.loc[0,'n']/len(d)*100:.1f}%)이다. 참여자는 여러 냄새를 평가하므로 두 집단에 함께 기여할 수 있다.

각 집단의 단순 쾌적성 평균은 선택 {desc.loc[1,'pleasantness_mean']:.2f}점, 미선택 {desc.loc[0,'pleasantness_mean']:.2f}점이다. 이는 사람·냄새·강도 차이가 섞인 기술통계다. 같은 냄새에서도 각 집단이 최소 10건씩 있는 냄새는 {support.both_at_least_10.sum():.0f}종이었다. 아래 조정 분석에서 집단 평균과 관계의 형태 차이를 구분했다.

![음식 묘사와 익숙함 분포](../food_association/figures/12_food_association_support.png)

## 분석 방법

설계는 [음식 연상 분석 계획](../../docs/food_association_protocol.md)에 고정했다. 주 모형은 참여자 고정효과와 냄새 고정효과, 익숙함 자연 3차 스플라인 3자유도(매듭 33·67, 경계 1·100), 강도 선형·제곱, 제시 순서, 음식 연상 주효과 및 익숙함 기저와의 상호작용을 포함한다. 참여자마다 일정한 세트·실험 그룹·개인 평균 차이는 참여자 고정효과에 흡수된다.

사람과 냄새의 이원 군집 강건 공분산으로 반복 평가 및 냄새 내 관련성을 반영했다. 흡수한 참여자 절편도 유한표본 보정의 모수 수에 포함했다. 상호작용 세 계수를 함께 검정하는 근사 Wald F가 주 검정이며 분모 자유도는 냄새 73종−1=72다. [이원 군집 추론의 근거](https://doi.org/10.1198/jbes.2010.07136).

## 관계의 차이

주 검정은 **F(3,72)={primary.f_statistic:.3f}, p={primary.p_value:.4f}**였다. 이는 단순 집단 평균 차이에 더해 익숙함에 따른 곡선의 형태에도 차이가 있다는 통계적 근거다. 음식 연상이 항상 더 가파른 기울기와 관련된다는 뜻은 아니다.

![음식 연상별 조정 곡선](../food_association/figures/13_food_moderation_curves.png)

대표 세 구간을 비교하면 다음과 같다. 수치는 익숙함 10점 차이에 대응하는 쾌적성 차이와 95% 이원 군집 t 구간이다. 집단 간 차이는 두 추정치를 직접 대비한 것으로, 한 집단에서만 유의하다는 이유로 두 집단이 다르다고 판단하지 않았다.

{mdtable(pd.DataFrame(ct))}

익숙함 **40→50점** 구간에서 음식 묘사 선택 집단의 관련 쾌적성 차이는 미선택 집단보다 **{mid.estimate:.2f}점** 컸다(95% CI {mid.ci_lower:.2f}~{mid.ci_upper:.2f}; 세 대비 Holm p={mid.p_holm_three_contrasts:.4f}). 낮은 구간과 높은 구간의 집단 간 차이는 불확실했다. 구간은 앞서 고정한 세 대표 대비이며 유의한 구간을 검색해 선정하지 않았다. 표시한 신뢰구간은 점별 구간이고 세 대비의 유의확률은 Holm 보정했다.

![구간별 관련성과 직접 집단 차이](../food_association/figures/14_food_familiarity_contrasts.png)

## 지지 범위와 민감도

{mdtable(st)}

두 집단이 충분히 관측된 냄새와 공통 익숙함 범위로 제한해도 곡선 차이에 대한 근거는 남았다. 다만 냄새별 선형 익숙함 기울기까지 허용하면 p={tests.iloc[3].p_value:.4f}로 근거가 약해졌다. 따라서 냄새별 관계 차이의 조정 방식에도 민감하며 강한 보편 법칙으로 표현하기 어렵다. 이 검정들은 주 분석을 대체하지 않는 탐색적 민감도 점검이다.

각 대표 구간에는 두 집단 모두 관측이 있었으며 냄새별 두 집단 공존 수는 10→20점 {interval.iloc[0].odors_observed_both_groups:.0f}종, 40→50점 {interval.iloc[1].odors_observed_both_groups:.0f}종, 80→90점 {interval.iloc[2].odors_observed_both_groups:.0f}종이었다. 세부 건수·분위수는 `odor_group_support.csv`와 `selected_interval_support.csv`에 저장했다. 관측 범위의 겹침은 미측정 교란을 제거해 주지는 않는다.

## 새 참여자 교차검증

기존 심화 분석의 사람 단위 5겹 배정을 재사용했다. 동일 사람의 모든 평가가 학습 또는 검증 중 한쪽에만 들어간다. 세 모형 모두 동일 10,800건에서 새로 학습했으며 기존 심화 분석의 24.72점과 직접 같은 모형·표본은 아니다. 이번에는 음식 연상 결측을 제외했고 강도 제곱항과 각 스플라인 기저의 개인 평균·편차를 함께 반영했다.

예측 모형은 세 모형 모두 사람·냄새 랜덤 절편과 동일한 기본 조정 변수를 사용했다. 음식 주효과와 상호작용도 개인 평균·편차로 분해했다. 검증 사람의 평균은 그 사람의 익숙함·강도·묘사 응답으로만 계산하고 쾌적성은 사용하지 않았다. 새 사람의 랜덤효과는 0이며 학습한 냄새 랜덤 절편만 사용했다. 추론용 고정효과 모형과 예측용 혼합모형은 서로 다른 목적의 모형이다.

{mdtable(mt)}

익숙함 기준 대비 음식 연상 주효과 모형의 RMSE는 **{gmain.rmse_improvement:.3f}점({gmain.percent_improvement:.2f}%)** 감소했다. 참여자 짝 부트스트랩 95% 구간은 {gmain.ci_lower:.3f}~{gmain.ci_upper:.3f}점이며 {improved_main}/5겹에서 감소했다.

주효과 모형에 상호작용을 추가했을 때 RMSE 감소량은 **{gint.rmse_improvement:+.3f}점**(95% 구간 {gint.ci_lower:+.3f}~{gint.ci_upper:+.3f})이었다. 평균 RMSE는 약 {abs(gint.rmse_improvement):.3f}점 커졌으며 구간이 0을 포함한다. {improved_int}/5겹에서만 RMSE가 감소했다. MAE는 약 {cv.loc['food_main','mae']-cv.loc['food_interaction','mae']:.3f}점 낮았지만, 고정한 주요 예측 지표 RMSE에서 추가 개선을 확인하지 못했다.

![사람 단위 교차검증](../food_association/figures/15_food_cross_validation.png)

이 결과는 관계의 통계적 차이와 예측의 실질적 이득이 별개임을 보여준다. 익숙함·강도·음식 묘사 정보를 이미 받은 새 사람의 기존 냄새 평가에 대한 검증이며, 새로운 냄새나 사전 응답이 없는 사람의 선호 예측은 아니다. 오차가 약 24점 남으므로 개인 선호를 정밀하게 예측했다고 주장하지 않는다. 범위 밖 예측은 잘라내지 않았다.

부트스트랩은 고정된 검증 예측을 사람별로 2,000회 함께 재표집한 구간이다. 모형 재학습·겹 재배정·새 냄새 표집의 불확실성을 모두 포함하지 않는다. 모든 15개 교차검증 혼합모형은 수렴했고 특이 적합은 없었다.

## 해석과 한계

“음식 관련 묘사와 익숙함의 관계 차이”는 냄새의 의미적 해석을 고려할 근거이지만 인지적 해석의 인과효과를 입증하지 않는다. 음식 묘사와 쾌적성은 동일 평가 상황의 자기보고다. 좋아하는 냄새를 음식으로 더 쉽게 묘사하는 역방향 관련성, 공통 응답 경향, 개인 경험 및 냄새의 미측정 특성이 남는다. 부정적 음식 묘사도 포함했지만 다섯 항목의 묶음이 포괄적인 음식 연상을 측정한다고 단정할 수 없다.

참여자·냄새 고정효과는 각각의 일정한 평균 차이를 제거하며 사람과 냄새 조합에 고유한 경험이나 시간에 따라 변하는 차이까지 제거하지 않는다. 군집 강건 추론은 이분산성과 군집 내 관련성을 반영하지만 1~100 척도의 경계나 곡선 사양 문제를 모두 해결하지 않는다. 냄새별 기울기 민감도와 작은 예측 개선을 함께 보고한다.

동일 냄새에 ‘치즈’ 또는 ‘체취’ 설명을 붙여 평가가 달라진 [de Araujo 등(2005)](https://doi.org/10.1016/j.neuron.2005.04.021)의 실험은 이번 질문의 이론적 근거다. 그러나 이번 음식 묘사는 무작위 설명 조건이 아니다. 묘사로 구성한 의미 공간과 지각 평가를 연결한 [Licón 등(2018)](https://doi.org/10.1038/s41598-018-26510-5)도 관련 선행연구이며, 이번 결과를 새로운 이론의 최초 발견으로 표현하지 않는다.

## 발표에 사용할 결론

“음식 관련 묘사 선택 여부에 따라 익숙함과 쾌적성의 비선형 관계가 달랐다. 대표 대비 중 중간 익숙함 구간에서 차이가 관찰됐지만, 상호작용까지 반영한 모형은 새 참여자 예측을 더 개선하지 못했다. 의미적 연상과의 관련성은 관찰됐으나 인과 기전과 일반적인 예측 이득은 확인되지 않았다.”

## 결과와 재실행

- 추가 정제본: `data/processed/analysis_food_association.csv` — 기존 정제본에 원자료 묘사 다섯 항목·음식 연상 판정·포함 여부 추가. 결측 제외 5건도 추적할 수 있다.
- 읽기 쉬운 표: `results/food_association/구간별_핵심결과표.csv`, `교차검증_결과표.csv`.
- 전체 통계표: `interaction_tests.csv`, `familiarity_10point_contrasts.csv`, `food_difference_in_10point_contrasts.csv`, `cross_validation_metrics*.csv`, `cross_validation_improvements.csv`.
- 점검 자료: 제외 내역, 집단별 기술통계, 냄새별 지지 범위, 설계행렬, 원자료 해시, 고정효과 계수·공분산, 검증 분할·모든 예측, 부트스트랩 감소량, R 적합 객체와 실행 로그.
- 그래프: `results/food_association/figures`의 PNG 300dpi·SVG 네 종.
- 재실행: 프로젝트의 `run_food_association.ps1`. 실행 뒤 `results/food_association/validation.json`에서 수치 검증 결과를 확인한다.

원자료와 기존 정제본·분석 결과·포스터는 보존했다. 자료 출처는 [Bierling 등(2025)](https://doi.org/10.1038/s41597-025-04644-2)의 [Zenodo v3](https://doi.org/10.5281/zenodo.15657278)다.
'''
reports = ROOT / 'results/reports'
reports.mkdir(parents=True, exist_ok=True)
(reports / '음식연상_분석결과.md').write_text(report,encoding='utf-8')
if hasattr(sys.stdout,'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
print('Saved 4 figures (PNG/SVG), Korean summary tables and results/reports/음식연상_분석결과.md')
