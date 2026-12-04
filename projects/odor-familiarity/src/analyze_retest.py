"""Separate temporal sensitivity analysis on the 60-person retest sample."""
from pathlib import Path
import sys, hashlib, json
ROOT=Path(__file__).resolve().parents[1]
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests
from threadpoolctl import threadpool_limits
OUT=ROOT/'results/deepening'
OUT.mkdir(exist_ok=True)
raw_path=ROOT/'data/raw/data.csv'
raw=pd.read_csv(raw_path,sep=';',dtype='string',keep_default_na=False)
raw['source_record_id']=np.arange(1,len(raw)+1)
r=raw.loc[raw.study.eq('retest') & raw.inclusion.eq('1') & raw.sampling_group.isin(['test','retest'])].copy()
assert r['code'].nunique()==60 and len(r)==720
assert not r.duplicated(['code','molcode','sampling_group']).any()
for col in ['pleasant','familiar','intensive']:
    r[col]=pd.to_numeric(r[col].replace('',pd.NA),errors='raise')
    assert r[col].dropna().between(1,100).all()
a=r.loc[r.sampling_group.eq('test')].set_index(['code','molcode'])
b=r.loc[r.sampling_group.eq('retest')].set_index(['code','molcode'])
assert a.index.is_unique and b.index.is_unique and set(a.index)==set(b.index)
b=b.reindex(a.index)
pairs=pd.DataFrame(index=a.index)
for col in ['pleasant','familiar','intensive']:
    pairs[col+'_test']=a[col]
    pairs[col+'_retest']=b[col]
    pairs['delta_'+col]=b[col]-a[col]
pairs['source_id_test']=a.source_record_id
pairs['source_id_retest']=b.source_record_id
pair_before=len(pairs)
pairs=pairs.dropna(subset=[c+'_'+wave for c in ['pleasant','familiar','intensive'] for wave in ['test','retest']]).reset_index()
pairs['delta_familiar_10']=pairs.delta_familiar/10
pairs['delta_intensive_10']=pairs.delta_intensive/10
with threadpool_limits(limits=4):
    fit=smf.ols('delta_pleasant ~ delta_familiar_10 + delta_intensive_10 + C(code) + C(molcode)',data=pairs).fit()
    robust=fit.get_robustcov_results(cov_type='cluster',groups=pairs.code,use_correction=True,use_t=True)
names=fit.params.index.tolist(); idx=names.index('delta_familiar_10')
estimate=float(robust.params[idx]); se=float(robust.bse[idx]); df=pairs.code.nunique()-1
crit=stats.t.ppf(.975,df); p=float(2*stats.t.sf(abs(estimate/se),df))
info={'n_participants':int(pairs.code.nunique()),'n_odors':int(pairs.molcode.nunique()),
      'n_possible_pairs':pair_before,'n_complete_pairs':len(pairs),'n_excluded_pairs':pair_before-len(pairs),
      'estimate_per10_change':estimate,'standard_error':se,'ci_lower':estimate-crit*se,'ci_upper':estimate+crit*se,
      'p_value':p,'cluster_degrees_freedom':df,'design_rank':int(fit.model.rank),
      'design_columns':fit.model.exog.shape[1],
      'formula':'delta pleasantness ~ delta familiarity / 10 + delta intensity / 10 + participant FE + odor FE',
      'interpretation':'within-dyad change association; not a randomized exposure contrast',
      'raw_input_sha256':hashlib.sha256(raw_path.read_bytes()).hexdigest(),
      'participant_overlap_with_main':len(set(pairs.code)&set(pd.read_csv(ROOT/'data/processed/analysis.csv').participant_id))}
assert info['design_rank']==info['design_columns']
assert info['participant_overlap_with_main']==0
(OUT/'retest_results.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
pairs.to_csv(OUT/'retest_complete_pairs.csv',index=False,encoding='utf-8-sig')
summary=[]
for col in ['pleasant','familiar','intensive']:
    first=pairs[col+'_test'].astype(float); second=pairs[col+'_retest'].astype(float)
    summary.append({'variable':col,'mean_test':first.mean(),'mean_retest':second.mean(),
       'mean_change':(second-first).mean(),'sd_change':(second-first).std(),
       'spearman_pooled_descriptive':stats.spearmanr(first,second).statistic})
pd.DataFrame(summary).to_csv(OUT/'retest_descriptives.csv',index=False,encoding='utf-8-sig')
# Remove person- and odor-level change from the plot using Frisch-Waugh-Lovell residuals.
for col in ['delta_pleasant','delta_familiar_10']:
    model=smf.ols(col+' ~ delta_intensive_10 + C(code) + C(molcode)',data=pairs).fit()
    pairs['residual_'+col]=model.resid
pairs[['code','molcode','residual_delta_pleasant','residual_delta_familiar_10']].to_csv(OUT/'retest_partial_plot.csv',index=False,encoding='utf-8-sig')
tests=pd.read_csv(OUT/'primary_tests.csv').drop(columns=['p_holm'])
tests=pd.concat([tests,pd.DataFrame([{'test':'retest_change_association','lr':np.nan,'df':df,
    'p_value':p,'aic_reduction':np.nan,'nesting_max_error':np.nan}])],ignore_index=True)
tests['p_holm']=multipletests(tests.p_value,method='holm')[1]
tests['test_method']=['ML LRT chi-square(2)','ML LRT chi-square(1)','participant-clustered t(59)']
tests.to_csv(OUT/'extension_tests.csv',index=False,encoding='utf-8-sig')
print(json.dumps(info,indent=2))
print(tests.to_string(index=False))
