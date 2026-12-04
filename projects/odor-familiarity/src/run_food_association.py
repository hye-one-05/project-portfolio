"""Fixed food association definition, two-way FE inference and participant-disjoint CV."""
from pathlib import Path
import sys, os, json, hashlib, tempfile, shutil, subprocess
from datetime import datetime, timezone
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('OMP_NUM_THREADS','4')
import numpy as np
import pandas as pd
from scipy import linalg, stats
from statsmodels.stats.multitest import multipletests
from threadpoolctl import threadpool_limits
from fit_models import prepare_data,save_csv,save_json
from r_backend import rscript_path
threadpool_limits(limits=4)
if hasattr(sys.stdout,'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
OUT=ROOT/'results/food_association'; OUT.mkdir(parents=True, exist_ok=True)
FOOD=['fruit','spices','bakery','garlic','fish']
BASE=['b1','b2','b3','i10','i10sq','order_c']
INTER=['food_b1','food_b2','food_b3']
hashfile=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()

def prepare():
    d,clean_hash=prepare_data()
    raw=pd.read_csv(ROOT/'data/raw/data.csv',sep=';',usecols=['code','molcode']+FOOD,low_memory=False)
    raw['source_record_id']=np.arange(1,len(raw)+1)
    extra=raw[['source_record_id','code','molcode']+FOOD]
    a=d.merge(extra,on='source_record_id',validate='one_to_one',how='left',indicator=True)
    assert a['_merge'].eq('both').all()
    assert a['participant_id'].astype(str).eq(a['code']).all()
    assert a['odor_id'].astype(str).eq(a['molcode']).all()
    assert a[FOOD].isin([0,1]).where(a[FOOD].notna(),True).all().all()
    any_one=a[FOOD].eq(1).any(axis=1)
    all_zero=a[FOOD].eq(0).all(axis=1)
    a['food_association']=np.select([any_one,all_zero],[1.,0.],default=np.nan)
    a['food_association_rule']='any fruit/spices/bakery/garlic/fish=1; all zero=0; otherwise missing'
    a['food_analysis_included']=a.food_association.notna()
    a=a.drop(columns=['_merge','code','molcode'])
    save_csv(a,ROOT/'data/processed/analysis_food_association.csv')
    excluded=a.loc[~a.food_analysis_included,['source_record_id','participant_id','odor_id']+FOOD].copy()
    excluded['reason']='food association not classifiable; no selected item and at least one missing'
    save_csv(excluded,OUT/'exclusions.csv')
    valid=a.loc[a.food_analysis_included].copy()
    valid['food']=valid.food_association.astype(int)
    folds=pd.read_csv(ROOT/'results/deepening/participant_cv_folds.csv')
    assert folds.participant_id.is_unique
    valid=valid.merge(folds[['participant_id','fold']],on='participant_id',validate='many_to_one',how='left')
    assert valid.fold.notna().all()
    for c in ['participant_id','odor_id','odor_set','random_group']: valid[c]=valid[c].astype(str)
    save_csv(valid[['participant_id','odor_set','fold']].drop_duplicates(),OUT/'participant_cv_folds.csv')
    provenance={'created_utc':datetime.now(timezone.utc).isoformat(),'original_clean_sha256':clean_hash,
      'raw_sha256':hashfile(ROOT/'data/raw/data.csv'),
      'protocol_sha256':hashfile(ROOT/'docs/food_association_protocol.md'),
      'fold_assignment_sha256':hashfile(ROOT/'results/deepening/participant_cv_folds.csv'),
      'input_n':len(a),'excluded_n':len(excluded),'n':len(valid),'participants':valid.participant_id.nunique(),
      'odors':valid.odor_id.nunique(),'food_items':FOOD,
      'analysis_script_sha256':hashfile(Path(__file__)),
      'r_script_sha256':hashfile(ROOT/'src/food_models.R')}
    save_json(provenance,OUT/'input_provenance.json')
    return valid

def run_r(d):
    selected=['source_record_id','participant_id','odor_id','odor_set','random_group',
      'pleasantness','familiarity','intensity','order_c','food','fold']
    with tempfile.TemporaryDirectory(prefix='olfaction_food_') as temp:
        stage=Path(temp)
        d[selected].to_csv(stage/'data.csv',index=False,encoding='ascii')
        shutil.copy2(ROOT/'src/food_models.R',stage/'food_models.R')
        with (OUT/'execution.log').open('wb') as log:
            result=subprocess.run([rscript_path(),'--vanilla',str(stage/'food_models.R'),str(stage)],
                cwd=stage,stdout=log,stderr=subprocess.STDOUT,timeout=1800)
        for p in (stage/'output').glob('*'): shutil.copy2(p,OUT/p.name)
        if result.returncode: raise RuntimeError('R fitting failed; see results/food_association/execution.log')

def demean(a,codes):
    sizes=np.bincount(codes)
    sums=np.column_stack([np.bincount(codes,weights=a[:,j]) for j in range(a.shape[1])])
    return a-sums[codes]/sizes[codes,None]

def cluster_meat(x,e,codes,kfull):
    g=int(codes.max()+1); n=len(e)
    scores=np.zeros((g,x.shape[1])); np.add.at(scores,codes,x*e[:,None])
    correction=g/(g-1)*(n-1)/(n-kfull)
    return (scores.T@scores)*correction,g

def fit_fe(d,name,include_food=True,interaction=True,odor_slopes=False):
    d=d.reset_index(drop=True)
    pc,pnames=pd.factorize(d.participant_id,sort=True)
    oc,onames=pd.factorize(d.odor_id,sort=True)
    names=BASE.copy()+(['food'] if include_food else [])+(INTER if interaction else [])
    core=d[names].to_numpy(dtype=float)
    od=np.eye(len(onames))[oc,1:]
    xs=[core,od]; terms=names+[f'odor::{o}' for o in onames[1:]]
    if odor_slopes:
        xs.append(od*d.f10.to_numpy()[:,None]); terms += [f'odor_linear::{o}' for o in onames[1:]]
    x=np.column_stack(xs); y=d.pleasantness.to_numpy()
    xw=demean(x,pc); yw=demean(y[:,None],pc).ravel()
    beta,_,rank,_=linalg.lstsq(xw,yw,lapack_driver='gelsy')
    assert rank==xw.shape[1],(name,rank,xw.shape[1])
    e=yw-xw@beta; n=len(y); fullk=len(pnames)+rank
    assert n>fullk
    bread=linalg.inv(xw.T@xw)
    mc,gc=cluster_meat(xw,e,pc,fullk)
    mo,go=cluster_meat(xw,e,oc,fullk)
    pair,_=pd.factorize(pd.MultiIndex.from_arrays([pc,oc]),sort=True)
    mi,gi=cluster_meat(xw,e,pair,fullk)
    v=bread@(mc+mo-mi)@bread
    v=(v+v.T)/2
    df=min(gc,go)-1
    model={'name':name,'n':n,'participants':len(pnames),'odors':len(onames),
      'terms':terms,'estimates':beta,'covariance':v,'cluster_df':df,'rank_after_person_absorption':rank,
      'full_parameter_count':fullk,'residual_df':n-fullk,'sse':float(e@e),
      'cluster_counts':{'participant':gc,'odor':go,'intersection':gi},
      'covariance_method':'CGM two-way cluster sandwich with per-component finite sample correction; absorbed person intercepts counted',
      'odor_linear_slopes':odor_slopes,'reference_odor':str(onames[0]),
      'max_person_residual_mean':float(np.max(np.abs(np.bincount(pc,weights=e)/np.bincount(pc))))}
    if interaction:
        ix=[terms.index(t) for t in INTER]; b=beta[ix]; vi=v[np.ix_(ix,ix)]
        eig=np.linalg.eigvalsh(vi); assert eig.min()>0,(name,eig)
        w=float(b@linalg.solve(vi,b,assume_a='pos')); f=w/3
        model['interaction_test']={'test':'food_by_familiarity_spline','f_statistic':f,
          'numerator_df':3,'denominator_df':df,'p_value':float(stats.f.sf(f,3,df)),
          'interaction_covariance_min_eigenvalue':float(eig.min())}
    save_json(model,OUT/(name+'.json'))
    se=np.sqrt(np.maximum(np.diag(v),0))
    table=pd.DataFrame({'term':terms,'estimate':beta,'standard_error_two_way_cluster':se,
      'ci_lower':beta-stats.t.ppf(.975,df)*se,'ci_upper':beta+stats.t.ppf(.975,df)*se})
    table.loc[np.diag(v)<0,['standard_error_two_way_cluster','ci_lower','ci_upper']]=np.nan
    save_csv(table,OUT/(name+'_coefficients.csv'))
    return model

def contrast(m,a):
    b=np.array(m['estimates']); v=np.array(m['covariance']); a=np.asarray(a)
    var=float(a@v@a); assert var>-1e-8,var
    se=np.sqrt(max(var,0)); value=float(a@b); q=stats.t.ppf(.975,m['cluster_df'])
    p=float(2*stats.t.sf(abs(value/se),m['cluster_df'])) if se>0 else np.nan
    return {'estimate':value,'standard_error':se,'ci_lower':value-q*se,'ci_upper':value+q*se,'p_value':p}

def contrast_tables(m):
    grid=pd.read_csv(OUT/'spline_grid.csv').set_index('familiarity')
    curves=[]; selected=[]; differences=[]
    for food in [0,1]:
        for f,row in grid.iterrows():
            a=np.zeros(len(m['terms']))
            for j in range(1,4):
                a[m['terms'].index(f'b{j}')]=row[f'b{j}']
                a[m['terms'].index(f'food_b{j}')]=food*row[f'b{j}']
            curves.append({'food':food,'familiarity':f,**contrast(m,a)})
        for lo,hi in [(10,20),(40,50),(80,90)]:
            a=np.zeros(len(m['terms']))
            for j in range(1,4):
                delta=grid.loc[hi,f'b{j}']-grid.loc[lo,f'b{j}']
                a[m['terms'].index(f'b{j}')]=delta
                a[m['terms'].index(f'food_b{j}')]=food*delta
            selected.append({'food':food,'from':lo,'to':hi,**contrast(m,a)})
    for lo,hi in [(10,20),(40,50),(80,90)]:
        a=np.zeros(len(m['terms']))
        for j in range(1,4): a[m['terms'].index(f'food_b{j}')]=grid.loc[hi,f'b{j}']-grid.loc[lo,f'b{j}']
        differences.append({'from':lo,'to':hi,**contrast(m,a)})
    differences=pd.DataFrame(differences)
    differences['p_holm_three_contrasts']=multipletests(differences.p_value,method='holm')[1]
    save_csv(pd.DataFrame(curves),OUT/'adjusted_curves.csv')
    save_csv(pd.DataFrame(selected),OUT/'familiarity_10point_contrasts.csv')
    save_csv(differences,OUT/'food_difference_in_10point_contrasts.csv')
    gaps=[]
    for f,row in grid.iterrows():
        a=np.zeros(len(m['terms'])); a[m['terms'].index('food')]=1
        for j in range(1,4): a[m['terms'].index(f'food_b{j}')]=row[f'b{j}']
        gaps.append({'familiarity':f,**contrast(m,a)})
    save_csv(pd.DataFrame(gaps),OUT/'food_adjusted_gap_by_familiarity.csv')

def descriptive_and_support(d):
    desc=d.groupby('food').agg(n=('food','size'),participants=('participant_id','nunique'),
      odors=('odor_id','nunique'),familiarity_mean=('familiarity','mean'),familiarity_sd=('familiarity','std'),
      pleasantness_mean=('pleasantness','mean'),pleasantness_sd=('pleasantness','std'),intensity_mean=('intensity','mean')).reset_index()
    save_csv(desc,OUT/'group_descriptives.csv')
    support=[]
    for odor,g in d.groupby('odor_id'):
        r={'odor_id':odor}
        for s in [0,1]:
            z=g.loc[g.food.eq(s),'familiarity']
            r.update({f'n{s}':len(z),f'min{s}':z.min(),f'q05_{s}':z.quantile(.05),
              f'q95_{s}':z.quantile(.95),f'max{s}':z.max()})
        r['both_at_least_10']=r['n0']>=10 and r['n1']>=10
        r['overlap_lower']=max(r['q05_0'],r['q05_1'])
        r['overlap_upper']=min(r['q95_0'],r['q95_1'])
        support.append(r)
    support=pd.DataFrame(support); save_csv(support,OUT/'odor_group_support.csv')
    bins=d.assign(familiarity_bin=((d.familiarity-1)//10*10+1).astype(int)).groupby(['familiarity_bin','food']).size().rename('n').reset_index()
    save_csv(bins,OUT/'familiarity_bin_counts.csv')
    interval=[]
    for lo,hi in [(10,20),(40,50),(80,90)]:
        sub=d[d.familiarity.between(lo,hi)]
        counts=pd.crosstab(sub.odor_id,sub.food).reindex(columns=[0,1],fill_value=0)
        interval.append({'from':lo,'to':hi,'n_food0':int(sub.food.eq(0).sum()),'n_food1':int(sub.food.eq(1).sum()),
          'odors_observed_both_groups':int(counts.gt(0).all(axis=1).sum())})
    save_csv(pd.DataFrame(interval),OUT/'selected_interval_support.csv')
    return support

def validate_fwl(d,m):
    names=BASE+['food']+INTER
    a=np.column_stack([d.pleasantness.to_numpy(),d[names].to_numpy(dtype=float)])
    pc=pd.factorize(d.participant_id,sort=True)[0]; oc=pd.factorize(d.odor_id,sort=True)[0]
    for iteration in range(10000):
        old=a.copy(); a=demean(demean(a,pc),oc)
        change=float(np.max(np.abs(a-old)))
        if change<1e-10: break
    else: raise RuntimeError('Alternating FE projection did not converge')
    beta,_,rank,_=linalg.lstsq(a[:,1:],a[:,0],lapack_driver='gelsy')
    reference=np.array(m['estimates'])[[m['terms'].index(x) for x in names]]
    delta=float(np.max(np.abs(beta-reference))); assert delta<1e-6,(delta,rank)
    save_json({'max_coefficient_difference':delta,'iterations':iteration+1,'projection_tolerance':change,
      'rank':rank,'columns':len(names)},OUT/'fwl_validation.json')

def cv_metrics():
    p=pd.read_csv(OUT/'cross_validation_predictions.csv')
    def metric(g):
        err=g.observed-g.prediction
        return {'n':len(g),'rmse':float(np.sqrt(np.mean(err**2))),'mae':float(np.mean(abs(err))),
          'out_of_range_predictions':int(((g.prediction<1)|(g.prediction>100)).sum())}
    allm=pd.DataFrame([{'model':name,**metric(g)} for name,g in p.groupby('model')])
    save_csv(allm,OUT/'cross_validation_metrics.csv')
    save_csv(pd.DataFrame([{'fold':k,'model':name,**metric(g)} for (k,name),g in p.groupby(['fold','model'])]),OUT/'cross_validation_metrics_by_fold.csv')
    save_csv(pd.DataFrame([{'food':s,'model':name,**metric(g)} for (s,name),g in p.groupby(['food','model'])]),OUT/'cross_validation_metrics_by_food.csv')
    order=['familiarity','food_main','food_interaction']
    p['squared_error']=(p.observed-p.prediction)**2
    sums=p.groupby(['participant_id','model']).squared_error.sum().unstack().reindex(columns=order)
    counts=p[p.model.eq('familiarity')].groupby('participant_id').size().reindex(sums.index).to_numpy()
    values=sums.to_numpy(); rng=np.random.default_rng(20261018); bs=[]
    for i in range(2000):
        ix=rng.integers(0,len(sums),len(sums)); rmses=np.sqrt(values[ix].sum(axis=0)/counts[ix].sum())
        bs.append([rmses[0]-rmses[1],rmses[0]-rmses[2],rmses[1]-rmses[2]])
    bs=np.array(bs); rm=allm.set_index('model').rmse
    improvements=[]
    for j,(a,b) in enumerate([('familiarity','food_main'),('familiarity','food_interaction'),('food_main','food_interaction')]):
        improvements.append({'reference':a,'added_model':b,'rmse_improvement':rm[a]-rm[b],
          'ci_lower':np.quantile(bs[:,j],.025),'ci_upper':np.quantile(bs[:,j],.975),
          'percent_improvement':100*(rm[a]-rm[b])/rm[a],'bootstrap_replicates':2000,'bootstrap_seed':20261018,
          'uncertainty':'participant paired percentile bootstrap of fixed OOF predictions; no refit'})
    save_csv(pd.DataFrame(improvements),OUT/'cross_validation_improvements.csv')
    save_csv(pd.DataFrame(bs,columns=['familiarity_to_food_main','familiarity_to_food_interaction','food_main_to_interaction']),OUT/'bootstrap_rmse_improvements.csv')
    print(allm.to_string(index=False),flush=True)
    print(pd.DataFrame(improvements).to_string(index=False),flush=True)

def main():
    d=prepare(); print('Prepared',len(d),'rows;',d.participant_id.nunique(),'people',flush=True)
    run_r(d)
    x=pd.read_csv(OUT/'design_data.csv')
    support=descriptive_and_support(x)
    models=[fit_fe(x,'FE0_familiarity',False,False),fit_fe(x,'FE1_food_main',True,False)]
    primary=fit_fe(x,'FE2_food_interaction'); models.append(primary)
    validate_fwl(x,primary); contrast_tables(primary)
    eligible=support.loc[support.both_at_least_10,'odor_id']
    subset=x[x.odor_id.isin(eligible)].copy()
    models.append(fit_fe(subset,'S1_both_groups_10'))
    bounds=support.set_index('odor_id')
    overlap=subset.familiarity.ge(subset.odor_id.map(bounds.overlap_lower)) & subset.familiarity.le(subset.odor_id.map(bounds.overlap_upper))
    models.append(fit_fe(subset[overlap].copy(),'S2_common_familiarity_support'))
    models.append(fit_fe(x,'S3_odor_linear_slopes',odor_slopes=True))
    tests=pd.DataFrame([{'model':m['name'],'n':m['n'],'participants':m['participants'],'odors':m['odors'],**m['interaction_test']}
      for m in models if 'interaction_test' in m])
    save_csv(tests,OUT/'interaction_tests.csv')
    save_csv(pd.DataFrame([{k:m[k] for k in ['name','n','participants','odors','rank_after_person_absorption','full_parameter_count','residual_df','cluster_df','sse']}
      for m in models]),OUT/'fixed_effect_model_summary.csv')
    cv_metrics()
    print(tests.to_string(index=False),flush=True)

if __name__=='__main__': main()
