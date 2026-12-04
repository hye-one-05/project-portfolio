"""Independently reconcile labels, covariance, grouped predictions and exported figures."""
from pathlib import Path
import sys, json, hashlib
ROOT=Path(__file__).resolve().parents[1]
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import cov_cluster_2groups
from statsmodels.stats.multitest import multipletests
from PIL import Image
from fit_models import save_json
from run_food_association import FOOD,BASE,INTER,demean
OUT=ROOT/'results/food_association'
load=lambda n:json.loads((OUT/(n+'.json')).read_text(encoding='utf-8'))
read=lambda n:pd.read_csv(OUT/(n+'.csv'))
hashfile=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

p=load('input_provenance')
assert hashfile(ROOT/'data/processed/analysis.csv')==p['original_clean_sha256']
assert hashfile(ROOT/'data/raw/data.csv')==p['raw_sha256']
assert hashfile(ROOT/'docs/food_association_protocol.md')==p['protocol_sha256']
assert hashfile(ROOT/'src/run_food_association.py')==p['analysis_script_sha256']
assert hashfile(ROOT/'src/food_models.R')==p['r_script_sha256']
aug=pd.read_csv(ROOT/'data/processed/analysis_food_association.csv')
raw=pd.read_csv(ROOT/'data/raw/data.csv',sep=';',usecols=['code','molcode']+FOOD,low_memory=False)
raw.index=np.arange(1,len(raw)+1)
joined=raw.loc[aug.source_record_id]
assert np.array_equal(joined.code.to_numpy(),aug.participant_id.to_numpy())
assert np.array_equal(joined.molcode.to_numpy(),aug.odor_id.to_numpy())
expected=np.select([joined[FOOD].eq(1).any(axis=1),joined[FOOD].eq(0).all(axis=1)],[1.,0.],default=np.nan)
assert np.allclose(expected,aug.food_association,equal_nan=True)
included=aug.food_association.notna()
assert included.sum()==p['n'] and (~included).sum()==p['excluded_n']
assert set(read('exclusions').source_record_id)==set(aug.loc[~included,'source_record_id'])
d=read('design_data'); assert len(d)==p['n'] and d.source_record_id.is_unique
assert d.participant_id.nunique()==p['participants'] and d.odor_id.nunique()==p['odors']
assert set(d.source_record_id)==set(aug.loc[included,'source_record_id'])
grid=read('spline_grid').set_index('familiarity')
assert np.allclose(d[['b1','b2','b3']],grid.loc[d.familiarity,['b1','b2','b3']],atol=1e-12)
for name in ['b1','b2','b3','i10','i10sq','food']+INTER:
    means=d.groupby('participant_id')[name].transform('mean')
    assert np.allclose(d[name+'_b'],means,atol=1e-12)
    assert np.allclose(d[name+'_w'],d[name]-means,atol=1e-12)

# Separate statsmodels pseudoinverse / sandwich implementation, with absorbed FE df restored.
m=load('FE2_food_interaction'); names=BASE+['food']+INTER
pc=pd.factorize(d.participant_id,sort=True)[0]
oc,odors=pd.factorize(d.odor_id,sort=True)
x=np.column_stack([d[names].to_numpy(float),np.eye(len(odors))[oc,1:]])
xw=demean(x,pc); yw=demean(d.pleasantness.to_numpy()[:,None],pc).ravel()
fit=sm.OLS(yw,xw,hasconst=False).fit()
v=cov_cluster_2groups(fit,pc,oc,use_correction=True)[0]
v *= (len(d)-xw.shape[1])/(len(d)-m['full_parameter_count'])
estimate_error=float(np.max(np.abs(fit.params-np.array(m['estimates']))))
covariance_error=float(np.max(np.abs(v-np.array(m['covariance']))))
assert estimate_error<1e-8 and covariance_error<1e-7,(estimate_error,covariance_error)
ix=[m['terms'].index(t) for t in INTER]
theta=np.array(m['estimates'])[ix]; vi=v[np.ix_(ix,ix)]
f=float(theta@np.linalg.solve(vi,theta)/3)
assert np.isclose(f,m['interaction_test']['f_statistic'],atol=1e-9)
assert np.isclose(stats.f.sf(f,3,m['cluster_df']),m['interaction_test']['p_value'],atol=1e-12)
diff=read('food_difference_in_10point_contrasts')
assert np.allclose(multipletests(diff.p_value,method='holm')[1],diff.p_holm_three_contrasts)
for _,row in diff.iterrows():
    a=np.zeros(len(m['terms']))
    for j in range(1,4): a[m['terms'].index(f'food_b{j}')]=grid.loc[row['to'],f'b{j}']-grid.loc[row['from'],f'b{j}']
    assert np.isclose(a@fit.params,row.estimate,atol=1e-9)
    assert np.isclose(np.sqrt(a@v@a),row.standard_error,atol=1e-9)

pred=read('cross_validation_predictions')
assert len(pred)==3*len(d) and not pred.duplicated(['source_record_id','model']).any()
assert set(pred.model)=={'familiarity','food_main','food_interaction'}
assert pred.groupby('participant_id').fold.nunique().max()==1
assert pred.groupby('source_record_id')['observed'].nunique().max()==1
assert pred.groupby('source_record_id').food.nunique().max()==1
assert np.isfinite(pred.prediction).all()
joined_pred=pred.merge(d[['source_record_id','pleasantness','food','fold']],on='source_record_id',suffixes=('','_input'),validate='many_to_one')
assert np.allclose(joined_pred.observed,joined_pred.pleasantness)
assert np.array_equal(joined_pred.food,joined_pred.food_input)
assert np.array_equal(joined_pred.fold,joined_pred.fold_input)
folds=read('participant_cv_folds')
old=pd.read_csv(ROOT/'results/deepening/participant_cv_folds.csv')
assert folds.participant_id.is_unique
join=folds.merge(old,on='participant_id',suffixes=('','_old'),validate='one_to_one')
assert len(join)==len(folds) and (join.fold==join.fold_old).all()
checks=[]
for k in range(1,6):
    train=d[d.fold!=k]; test=d[d.fold==k]
    assert not set(train.participant_id)&set(test.participant_id)
    assert set(test.odor_id)<=set(train.odor_id)
    assert set(pred[pred.fold.eq(k)].source_record_id)==set(test.source_record_id)
    checks.append({'fold':k,'test_n':len(test),'train_n':len(train),'test_people':test.participant_id.nunique()})
metrics=read('cross_validation_metrics').set_index('model')
for name,g in pred.groupby('model'):
    err=g.observed-g.prediction
    assert np.isclose(np.sqrt(np.mean(err**2)),metrics.loc[name,'rmse'],atol=1e-12)
    assert np.isclose(np.mean(abs(err)),metrics.loc[name,'mae'],atol=1e-12)
bs=read('bootstrap_rmse_improvements').to_numpy(); improve=read('cross_validation_improvements')
assert bs.shape==(2000,3)
for j,r in improve.iterrows():
    assert np.isclose(metrics.loc[r.reference,'rmse']-metrics.loc[r.added_model,'rmse'],r.rmse_improvement)
    assert np.allclose(np.quantile(bs[:,j],[.025,.975]),[r.ci_lower,r.ci_upper])
diagnostics=load('cv_model_diagnostics')
assert len(diagnostics)==15
assert all(x['converged'] and x['fixed_rank']==x['fixed_columns'] for x in diagnostics.values())
support=read('odor_group_support').set_index('odor_id')
counts=pd.crosstab(d.odor_id,d.food)
assert np.array_equal(counts.loc[support.index,0],support.n0)
assert np.array_equal(counts.loc[support.index,1],support.n1)
assert load('S1_both_groups_10')['odors']==int(support.both_at_least_10.sum())
assert load('fwl_validation')['max_coefficient_difference']<1e-6
figures=[]
for fig in load('figure_manifest'):
    path=ROOT/fig['path']
    assert path.exists() and hashfile(path)==fig['sha256']
    if path.suffix=='.png':
        with Image.open(path) as im: assert im.width>=1800 and im.height>=1200
    figures.append(fig['path'])
assert len(figures)==8
save_json({'passed':True,'n':len(d),'participants':d.participant_id.nunique(),'odors':d.odor_id.nunique(),
  'food_definition_and_source_join_verified':True,'original_inputs_unchanged':True,
  'basis_and_person_mean_features_verified':True,'statsmodels_max_coefficient_difference':estimate_error,
  'statsmodels_max_covariance_difference':covariance_error,'wald_and_contrasts_recomputed':True,
  'cv_models':len(diagnostics),'all_cv_converged':True,'singular_cv_models':[k for k,x in diagnostics.items() if x['singular']],
  'participant_leakage':False,'known_test_odors_only':True,'cv_folds':checks,
  'paired_bootstrap_quantiles_reconciled':True,'figures_verified':figures},OUT/'validation.json')
print('Food association validation passed.')
