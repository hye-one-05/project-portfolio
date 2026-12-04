"""Independent label, same-row, covariance, CV reuse and export checks."""
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1]
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import cov_cluster_2groups
from statsmodels.stats.multitest import multipletests
from PIL import Image
from fit_models import save_json
from run_food_association import BASE,INTER,demean
OUT=ROOT/'results/food_definition_sensitivity'
load=lambda p:json.loads(p.read_text(encoding='utf-8'))
read=lambda n:pd.read_csv(OUT/f'{n}.csv')
hashfile=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
prov=load(OUT/'provenance.json')
for rel,h in prov['protected_inputs'].items():assert hashfile(ROOT/rel)==h,rel
assert hashfile(ROOT/'docs/food_definition_sensitivity_protocol.md')==prov['protocol_sha256']
assert hashfile(ROOT/'src/run_food_definition_sensitivity.py')==prov['runner_sha256']
assert hashfile(ROOT/'src/food_definition_cv.R')==prov['r_script_sha256']
aug=pd.read_csv(ROOT/'data/processed/analysis_food_definition_comparison.csv')
foodcols=['fruit','spices','bakery','garlic','fish']
raw=pd.read_csv(ROOT/'data/raw/data.csv',sep=';',usecols=['code','molcode']+foodcols,low_memory=False)
raw.index=np.arange(1,len(raw)+1)
joined=raw.loc[aug.source_record_id]
assert np.array_equal(joined.code.to_numpy(),aug.participant_id)
assert np.array_equal(joined.molcode.to_numpy(),aug.odor_id)
assert np.allclose(joined[foodcols],aug[foodcols],equal_nan=True)
for definition,cols in [('with_spices',foodcols),('without_spices',[x for x in foodcols if x!='spices'])]:
 expected=np.select([joined[cols].eq(1).any(axis=1),joined[cols].eq(0).all(axis=1)],[1.,0.],default=np.nan)
 assert np.allclose(expected,aug['food_'+definition],equal_nan=True)
common=aug.food_with_spices.notna()&aug.food_without_spices.notna()
assert np.array_equal(common,aug.definition_common_sample)
assert common.sum()==10800==prov['n']
assert (aug.loc[common,'food_with_spices']!=aug.loc[common,'food_without_spices']).sum()==1999==prov['reclassified_n']
assert not ((aug.food_with_spices==0)&(aug.food_without_spices==1)).any()
data={d:read('design_'+d) for d in ['with_spices','without_spices']}
for definition,d in data.items():
 assert len(d)==10800 and d.participant_id.nunique()==1090 and d.odor_id.nunique()==73
 assert d.source_record_id.is_unique and set(d.source_record_id)==set(aug.loc[common,'source_record_id'])
 lookup=aug.set_index('source_record_id')['food_'+definition]
 assert np.array_equal(d.food,d.source_record_id.map(lookup))
 for col in ['food']+INTER:
  mean=d.groupby('participant_id')[col].transform('mean')
  assert np.allclose(d[col+'_b'],mean,atol=1e-12)
  assert np.allclose(d[col+'_w'],d[col]-mean,atol=1e-12)
 for j in range(1,4):assert np.allclose(d[f'food_b{j}'],d.food*d[f'b{j}'])
baseline_features=['source_record_id','participant_id','odor_id','pleasantness','familiarity','intensity','fold',
 'b1_w','b2_w','b3_w','b1_b','b2_b','b3_b','i10_w','i10_b','i10sq_w','i10sq_b','odor_set','random_group']
pd.testing.assert_frame_equal(data['with_spices'][baseline_features],data['without_spices'][baseline_features])
effects=read('effect_size_contrasts');tests=read('omnibus_interaction_tests')
grid=pd.read_csv(ROOT/'results/food_association/spline_grid.csv').set_index('familiarity')
validation=[]
for definition,d in data.items():
 for slopes in [False,True]:
  name=f'{definition}_{"odor_slopes" if slopes else "intercepts"}'
  m=load(OUT/'models'/f'{name}.json')
  pc=pd.factorize(d.participant_id,sort=True)[0];oc,odors=pd.factorize(d.odor_id,sort=True)
  core=d[BASE+['food']+INTER].to_numpy(float);od=np.eye(len(odors))[oc,1:]
  xs=[core,od]
  if slopes:xs.append(od*d.f10.to_numpy()[:,None])
  x=np.column_stack(xs);xw=demean(x,pc);yw=demean(d.pleasantness.to_numpy()[:,None],pc).ravel()
  fit=sm.OLS(yw,xw,hasconst=False).fit()
  assert int(fit.df_model)==xw.shape[1]==m['rank_after_person_absorption']
  v=cov_cluster_2groups(fit,pc,oc,use_correction=True)[0]
  v*=(len(d)-xw.shape[1])/(len(d)-m['full_parameter_count'])
  error=float(np.max(np.abs(fit.params-np.array(m['estimates']))))
  verr=float(np.max(np.abs(v-np.array(m['covariance']))))
  assert error<1e-8 and verr<1e-7,(name,error,verr)
  ix=[m['terms'].index(t) for t in INTER];vi=v[np.ix_(ix,ix)]
  assert np.linalg.eigvalsh(vi).min()>0
  f=float(fit.params[ix]@np.linalg.solve(vi,fit.params[ix])/3)
  assert np.isclose(f,m['interaction_test']['f_statistic'],atol=1e-9)
  for _,r in effects[(effects.definition==definition)&(effects.odor_slopes==slopes)].iterrows():
   a=np.zeros(len(m['terms']))
   for j in range(1,4):a[m['terms'].index(f'food_b{j}')]=grid.loc[r['to'],f'b{j}']-grid.loc[r['from'],f'b{j}']
   estimate=float(a@fit.params);se=float(np.sqrt(a@v@a));q=stats.t.ppf(.975,m['cluster_df'])
   assert np.allclose([estimate,se,estimate-q*se,estimate+q*se],
    [r.estimate,r.standard_error,r.ci_lower,r.ci_upper],atol=1e-8)
   assert np.isclose(2*stats.t.sf(abs(estimate/se),m['cluster_df']),r.p_value,atol=1e-12)
  validation.append({'model':name,'max_coefficient_difference':error,'max_covariance_difference':verr})
assert len(effects)==12 and len(tests)==4
assert np.allclose(multipletests(effects.p_value,method='holm')[1],effects.p_holm_all_12)
assert np.allclose(multipletests(tests.p_value,method='holm')[1],tests.p_holm_all_4)
for _,g in effects.groupby(['definition','odor_slopes']):
 assert np.allclose(multipletests(g.p_value,method='holm')[1],g.p_holm_within_3)
assert effects[effects['from'].ne(40)].ci_lower.le(0).all() and effects[effects['from'].ne(40)].ci_upper.ge(0).all()
pred=read('cross_validation_predictions')
assert len(pred)==6*10800 and not pred.duplicated(['definition','model','source_record_id']).any()
assert pred.groupby('source_record_id')['observed'].nunique().max()==1
assert np.isfinite(pred.prediction).all()
old=pd.read_csv(ROOT/'results/food_association/cross_validation_predictions.csv')
keys=['source_record_id','model']
oldmatch=old.merge(pred[pred.definition.eq('with_spices')],on=keys,suffixes=('_old','_new'),validate='one_to_one')
assert len(oldmatch)==len(old) and np.allclose(oldmatch.prediction_old,oldmatch.prediction_new,atol=0,rtol=0)
base=pred[pred.model.eq('familiarity')].pivot(index='source_record_id',columns='definition',values='prediction')
assert np.array_equal(base.with_spices,base.without_spices)
folds=[]
for definition,d in data.items():
 p=pred[pred.definition==definition]
 assert p.groupby('participant_id').fold.nunique().max()==1
 target=p.merge(d[['source_record_id','pleasantness','food','fold']],on='source_record_id',suffixes=('','_input'),validate='many_to_one')
 assert np.allclose(target.observed,target.pleasantness)
 assert np.array_equal(target.food,target.food_input) and np.array_equal(target.fold,target.fold_input)
 for k in range(1,6):
  tr=d[d.fold!=k];te=d[d.fold==k]
  assert not set(tr.participant_id)&set(te.participant_id)
  assert set(te.odor_id)<=set(tr.odor_id)
  assert set(p[p.fold.eq(k)].source_record_id)==set(te.source_record_id)
  folds.append({'definition':definition,'fold':k,'train_n':len(tr),'test_n':len(te)})
metrics=read('cross_validation_metrics').set_index(['definition','model'])
for key,g in pred.groupby(['definition','model']):
 e=g.observed-g.prediction
 assert np.isclose(np.sqrt(np.mean(e**2)),metrics.loc[key,'rmse'],atol=1e-12)
 assert np.isclose(np.mean(abs(e)),metrics.loc[key,'mae'],atol=1e-12)
diags=load(OUT/'cv_without_spices/model_diagnostics.json')
assert len(diags)==10 and all(x['converged'] and x['fixed_rank']==x['fixed_columns'] for x in diags.values())
bs=read('bootstrap_improvements').to_numpy();gains=read('cross_validation_improvements')
assert bs.shape==(2000,8)
for j,r in gains.iterrows():
 gain=metrics.loc[(r.reference_definition,r.reference_model),'rmse']-metrics.loc[(r.added_definition,r.added_model),'rmse']
 assert np.isclose(gain,r.rmse_improvement,atol=1e-12)
 assert np.allclose(np.quantile(bs[:,j],[.025,.975]),[r.ci_lower,r.ci_upper],atol=1e-12)
# Independently reproduce the first paired participant draw, including definition comparisons.
pred['sq']=(pred.observed-pred.prediction)**2
cols=[(d,m) for d in ['with_spices','without_spices'] for m in ['familiarity','food_main','food_interaction']]
sums=pred.groupby(['participant_id','definition','model']).sq.sum().unstack(['definition','model']).reindex(columns=pd.MultiIndex.from_tuples(cols))
counts=data['with_spices'].groupby('participant_id').size().reindex(sums.index).to_numpy()
ix=np.random.default_rng(20261019).integers(0,len(sums),len(sums));rm=np.sqrt(sums.to_numpy()[ix].sum(axis=0)/counts[ix].sum())
first=[rm[cols.index((r.reference_definition,r.reference_model))]-rm[cols.index((r.added_definition,r.added_model))] for r in gains.itertuples(index=False)]
assert np.allclose(first,bs[0],atol=1e-12)
figures=load(OUT/'figure_manifest.json')
assert len(figures)==4
for f in figures:
 path=ROOT/f['path'];assert hashfile(path)==f['sha256']
 if path.suffix=='.png':
  with Image.open(path) as im:assert im.width>=1800 and im.height>=1200
save_json({'passed':True,'n':10800,'participants':1090,'odors':73,'reclassified_n':1999,
 'protected_originals_unchanged':True,'raw_source_join_and_definitions_verified':True,'same_sample_and_baseline_features':True,
 'independent_statsmodels_checks':validation,'contrasts_and_holm_recomputed':True,
 'old_predictions_identical':True,'baseline_predictions_identical_between_definitions':True,
 'new_cv_models':10,'all_new_cv_converged':True,'singular_new_cv_models':[k for k,x in diags.items() if x['singular']],
 'participant_leakage':False,'known_odors_only':True,'cv_fold_checks':folds,
 'paired_bootstrap_draw_and_intervals_verified':True,'figures_verified':4},OUT/'validation.json')
if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
print('Food definition sensitivity validation passed.')
