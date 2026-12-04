"""Same-row sensitivity to spice classification and odor-specific linear slopes."""
from pathlib import Path
import sys,os,json,hashlib,shutil,tempfile,subprocess
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('OMP_NUM_THREADS','4')
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
import run_food_association as legacy
from fit_models import save_csv,save_json
from r_backend import rscript_path
OUT=ROOT/'results/food_definition_sensitivity'; OUT.mkdir(parents=True, exist_ok=True)
MODELS=OUT/'models'; MODELS.mkdir(exist_ok=True)
CV=OUT/'cv_without_spices'; CV.mkdir(exist_ok=True)
legacy.OUT=MODELS
if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
hashfile=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
load=lambda p:json.loads(p.read_text(encoding='utf-8'))
DEFINITIONS=['with_spices','without_spices']
MODEL_NAMES=['familiarity','food_main','food_interaction']

def setup():
    protected=[ROOT/p for p in ['data/raw/data.csv','data/processed/analysis.csv','data/processed/analysis_food_association.csv',
      'results/food_association/design_data.csv','results/food_association/FE2_food_interaction.json',
      'results/food_association/S3_odor_linear_slopes.json','results/food_association/cross_validation_predictions.csv',
      'results/food_association/validation.json','results/food_association/spline_grid.csv',
      'results/food_association/participant_cv_folds.csv','src/run_food_association.py','src/food_models.R']]
    provenance={'created_utc':datetime.now(timezone.utc).isoformat(),
      'protected_inputs':{str(p.relative_to(ROOT)).replace('\\','/'):hashfile(p) for p in protected},
      'protocol_sha256':hashfile(ROOT/'docs/food_definition_sensitivity_protocol.md'),
      'runner_sha256':hashfile(Path(__file__)),'r_script_sha256':hashfile(ROOT/'src/food_definition_cv.R')}
    assert load(ROOT/'results/food_association/validation.json')['passed']
    aug=pd.read_csv(ROOT/'data/processed/analysis_food_association.csv')
    cols=['fruit','bakery','garlic','fish']
    aug['food_with_spices']=aug.food_association
    aug['food_without_spices']=np.select([aug[cols].eq(1).any(axis=1),aug[cols].eq(0).all(axis=1)],[1.,0.],default=np.nan)
    aug['definition_common_sample']=aug.food_with_spices.notna()&aug.food_without_spices.notna()
    common=aug[aug.definition_common_sample].copy()
    x=pd.read_csv(ROOT/'results/food_association/design_data.csv')
    assert set(x.source_record_id)==set(common.source_record_id)
    labels=common.set_index('source_record_id')
    assert np.array_equal(x.food,labels.loc[x.source_record_id,'food_with_spices'])
    save_csv(aug,ROOT/'data/processed/analysis_food_definition_comparison.csv')
    reclass=common[['source_record_id','participant_id','odor_id','spices']+cols+['food_with_spices','food_without_spices']].copy()
    reclass['reclassified']=reclass.food_with_spices.ne(reclass.food_without_spices)
    save_csv(reclass,OUT/'classification_audit.csv')
    transition=common.groupby(['food_with_spices','food_without_spices']).size().rename('n').reset_index()
    save_csv(transition,OUT/'definition_transition_counts.csv')
    data={'with_spices':x.copy(),'without_spices':x.copy()}
    data['without_spices']['food']=labels.loc[x.source_record_id,'food_without_spices'].to_numpy(dtype=int)
    for definition,d in data.items():
        for j in range(1,4):d[f'food_b{j}']=d.food*d[f'b{j}']
        for col in ['food','food_b1','food_b2','food_b3']:
            mean=d.groupby('participant_id')[col].transform('mean')
            d[col+'_b']=mean;d[col+'_w']=d[col]-mean
        save_csv(d,OUT/f'design_{definition}.csv')
    baseline_features=['source_record_id','participant_id','odor_id','pleasantness','familiarity','intensity','fold',
      'b1_w','b2_w','b3_w','b1_b','b2_b','b3_b','i10_w','i10_b','i10sq_w','i10sq_b','order_c','odor_set','random_group']
    pd.testing.assert_frame_equal(data['with_spices'][baseline_features],data['without_spices'][baseline_features])
    summary=[];support=[]
    for definition,d in data.items():
        for food,g in d.groupby('food'):
            summary.append({'definition':definition,'food':food,'n':len(g),'participants':g.participant_id.nunique(),
              'odors':g.odor_id.nunique(),'familiarity_mean':g.familiarity.mean(),'pleasantness_mean':g.pleasantness.mean()})
        for odor,g in d.groupby('odor_id'):
            c=g.food.value_counts()
            support.append({'definition':definition,'odor_id':odor,'n0':int(c.get(0,0)),'n1':int(c.get(1,0)),
              'both_at_least_10':c.get(0,0)>=10 and c.get(1,0)>=10})
    save_csv(pd.DataFrame(summary),OUT/'definition_descriptives.csv')
    save_csv(pd.DataFrame(support),OUT/'odor_group_support.csv')
    provenance.update({'n':len(x),'participants':x.participant_id.nunique(),'odors':x.odor_id.nunique(),
      'excluded_n':int((~aug.definition_common_sample).sum()),'reclassified_n':int(reclass.reclassified.sum()),
      'baseline_features_identical':True,'fixed_effect_models_reused':2,'fixed_effect_models_new':2,
      'cv_fits_reused':15,'cv_fits_new':10})
    save_json(provenance,OUT/'provenance.json')
    return data

def fe_models(data):
    models={}
    for slopes,old in [(False,'FE2_food_interaction'),(True,'S3_odor_linear_slopes')]:
        name=f'with_spices_{"odor_slopes" if slopes else "intercepts"}'
        src=ROOT/f'results/food_association/{old}.json'
        shutil.copy2(src,MODELS/f'{name}.json');models[('with_spices',slopes)]=load(src)
    for slopes in [False,True]:
        name=f'without_spices_{"odor_slopes" if slopes else "intercepts"}'
        models[('without_spices',slopes)]=legacy.fit_fe(data['without_spices'],name,odor_slopes=slopes)
    grid=pd.read_csv(ROOT/'results/food_association/spline_grid.csv').set_index('familiarity')
    rows=[];curve_rows=[];tests=[]
    for (definition,slopes),m in models.items():
        tests.append({'definition':definition,'odor_slopes':slopes,'n':m['n'],'participants':m['participants'],
          'odors':m['odors'],**m['interaction_test']})
        for lo,hi in [(10,20),(40,50),(80,90)]:
            a=np.zeros(len(m['terms']))
            for j in range(1,4):a[m['terms'].index(f'food_b{j}')]=grid.loc[hi,f'b{j}']-grid.loc[lo,f'b{j}']
            r=legacy.contrast(m,a)
            rows.append({'definition':definition,'odor_slopes':slopes,'from':lo,'to':hi,**r})
        for f in range(10,91):
            a=np.zeros(len(m['terms']))
            for j in range(1,4):a[m['terms'].index(f'food_b{j}')]=grid.loc[f,f'b{j}']
            curve_rows.append({'definition':definition,'odor_slopes':slopes,'familiarity':f,**legacy.contrast(m,a)})
    rows=pd.DataFrame(rows)
    rows['p_holm_within_3']=rows.groupby(['definition','odor_slopes']).p_value.transform(lambda s:multipletests(s,method='holm')[1])
    rows['p_holm_all_12']=multipletests(rows.p_value,method='holm')[1]
    tests=pd.DataFrame(tests);tests['p_holm_all_4']=multipletests(tests.p_value,method='holm')[1]
    save_csv(rows,OUT/'effect_size_contrasts.csv');save_csv(tests,OUT/'omnibus_interaction_tests.csv')
    save_csv(pd.DataFrame(curve_rows),OUT/'moderation_difference_from_50.csv')
    changes=[]
    for definition in DEFINITIONS:
        for lo,hi in [(10,20),(40,50),(80,90)]:
            b=rows[(rows.definition==definition)&(~rows.odor_slopes)&(rows['from']==lo)].iloc[0]
            a=rows[(rows.definition==definition)&rows.odor_slopes&(rows['from']==lo)].iloc[0]
            changes.append({'comparison':'odor_slopes_added','definition':definition,'odor_slopes':None,'from':lo,'to':hi,
              'estimate_before':b.estimate,'estimate_after':a.estimate,'point_change':a.estimate-b.estimate,
              'se_before':b.standard_error,'se_after':a.standard_error,'se_ratio':a.standard_error/b.standard_error,
              'change_inference':'descriptive point-estimate change only; no separate test of cross-model change'})
    for slopes in [False,True]:
        for lo,hi in [(10,20),(40,50),(80,90)]:
            b=rows[(rows.definition=='with_spices')&(rows.odor_slopes==slopes)&(rows['from']==lo)].iloc[0]
            a=rows[(rows.definition=='without_spices')&(rows.odor_slopes==slopes)&(rows['from']==lo)].iloc[0]
            changes.append({'comparison':'spices_removed_from_definition','definition':None,'odor_slopes':slopes,'from':lo,'to':hi,
              'estimate_before':b.estimate,'estimate_after':a.estimate,'point_change':a.estimate-b.estimate,
              'se_before':b.standard_error,'se_after':a.standard_error,'se_ratio':a.standard_error/b.standard_error,
              'change_inference':'different group contrasts; descriptive cross-definition change only'})
    save_csv(pd.DataFrame(changes),OUT/'effect_size_point_changes.csv')
    mid=rows[rows['from'].eq(40)].merge(tests[['definition','odor_slopes','f_statistic','p_value','p_holm_all_4']],
      on=['definition','odor_slopes'],suffixes=('_mid_contrast','_whole_curve'),validate='one_to_one')
    save_csv(mid,OUT/'midrange_effect_summary.csv')
    print(mid[['definition','odor_slopes','estimate','standard_error','ci_lower','ci_upper','p_value_whole_curve']].to_string(index=False),flush=True)

def run_cv(data):
    with tempfile.TemporaryDirectory(prefix='olfaction_spice_') as temp:
        stage=Path(temp);data['without_spices'].to_csv(stage/'data.csv',index=False,encoding='ascii')
        shutil.copy2(ROOT/'src/food_definition_cv.R',stage/'food_definition_cv.R')
        with (CV/'execution.log').open('wb') as log:
            result=subprocess.run([rscript_path(),'--vanilla',str(stage/'food_definition_cv.R'),str(stage)],
              cwd=stage,stdout=log,stderr=subprocess.STDOUT,timeout=1200)
        for f in (stage/'output').glob('*'):shutil.copy2(f,CV/f.name)
        if result.returncode:raise RuntimeError('Spice CV failed; inspect log')
    old=pd.read_csv(ROOT/'results/food_association/cross_validation_predictions.csv')
    old['definition']='with_spices'
    baseline=old[old.model.eq('familiarity')].copy();baseline['definition']='without_spices'
    labels=data['without_spices'].set_index('source_record_id').food
    baseline['food']=baseline.source_record_id.map(labels)
    new=pd.read_csv(CV/'predictions.csv');new['definition']='without_spices'
    allpred=pd.concat([old,baseline,new],ignore_index=True)
    assert len(allpred)==6*len(data['with_spices'])
    assert not allpred.duplicated(['definition','model','source_record_id']).any()
    save_csv(allpred,OUT/'cross_validation_predictions.csv')
    def metric(g):
        e=g.observed-g.prediction
        return {'n':len(g),'rmse':np.sqrt(np.mean(e**2)),'mae':np.mean(abs(e)),
          'out_of_range_predictions':int(((g.prediction<1)|(g.prediction>100)).sum())}
    metrics=pd.DataFrame([{'definition':definition,'model':model,**metric(g)}
      for (definition,model),g in allpred.groupby(['definition','model'])])
    save_csv(metrics,OUT/'cross_validation_metrics.csv')
    save_csv(pd.DataFrame([{'definition':definition,'model':model,'fold':fold,**metric(g)}
      for (definition,model,fold),g in allpred.groupby(['definition','model','fold'])]),OUT/'cross_validation_metrics_by_fold.csv')
    allpred['squared_error']=(allpred.observed-allpred.prediction)**2
    sums=allpred.groupby(['participant_id','definition','model']).squared_error.sum().unstack(['definition','model'])
    keys=[(definition,model) for definition in DEFINITIONS for model in MODEL_NAMES]
    sums=sums.reindex(columns=pd.MultiIndex.from_tuples(keys))
    counts=data['with_spices'].groupby('participant_id').size().reindex(sums.index).to_numpy()
    comparisons=[]
    for definition in DEFINITIONS:
        for a,b in [('familiarity','food_main'),('familiarity','food_interaction'),('food_main','food_interaction')]:
            comparisons.append((definition,a,definition,b))
    for model in ['food_main','food_interaction']:comparisons.append(('with_spices',model,'without_spices',model))
    arr=sums.to_numpy();rng=np.random.default_rng(20261019);boot=[]
    for k in range(2000):
        ix=rng.integers(0,len(sums),len(sums));rm=np.sqrt(arr[ix].sum(axis=0)/counts[ix].sum())
        boot.append([rm[keys.index((a,b))]-rm[keys.index((c,e))] for a,b,c,e in comparisons])
    boot=np.asarray(boot);rmlookup=metrics.set_index(['definition','model']).rmse
    result=[]
    for j,(a,b,c,e) in enumerate(comparisons):
        gain=rmlookup[a,b]-rmlookup[c,e]
        result.append({'reference_definition':a,'reference_model':b,'added_definition':c,'added_model':e,
          'rmse_improvement':gain,'ci_lower':np.quantile(boot[:,j],.025),'ci_upper':np.quantile(boot[:,j],.975),
          'percent_improvement':gain/rmlookup[a,b]*100,'bootstrap_replicates':2000,'seed':20261019,
          'uncertainty':'paired participant bootstrap of fixed OOF predictions; no refit'})
    save_csv(pd.DataFrame(result),OUT/'cross_validation_improvements.csv')
    save_csv(pd.DataFrame(boot,columns=[f'comparison_{j+1}' for j in range(len(comparisons))]),OUT/'bootstrap_improvements.csv')
    print(metrics.to_string(index=False),flush=True)
    print(pd.DataFrame(result).iloc[-2:].to_string(index=False),flush=True)

def main():
    data=setup();fe_models(data);run_cv(data)

if __name__=='__main__':main()
