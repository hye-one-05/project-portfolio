"""Independent reconciliations for the research extension."""
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1]
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests
OUT=ROOT/'results/deepening'
p=pd.read_csv(OUT/'retest_partial_plot.csv')
rt=json.loads((OUT/'retest_results.json').read_text())
x=p.residual_delta_familiar_10.to_numpy(); y=p.residual_delta_pleasant.to_numpy()
assert abs((x@y)/(x@x)-rt['estimate_per10_change'])<1e-9
assert rt['n_complete_pairs']==360 and rt['participant_overlap_with_main']==0
pred=pd.read_csv(OUT/'cross_validation_predictions.csv')
d=pd.read_csv(ROOT/'data/processed/analysis.csv')
metrics=pd.read_csv(OUT/'cross_validation_metrics.csv').set_index('model')
for name,g in pred.groupby('model'):
    assert len(g)==len(d) and set(g.source_record_id)==set(d.source_record_id)
    joined=g.merge(d[['source_record_id','pleasantness']],on='source_record_id',validate='one_to_one')
    assert np.allclose(joined.observed,joined.pleasantness)
    assert abs(np.sqrt(np.mean((g.prediction-g.observed)**2))-metrics.loc[name,'rmse'])<1e-10
split=pd.read_csv(OUT/'participant_norm_split.csv')
norm_ids=set(split.loc[split.norm,'participant_id'])
reference=d.loc[d.participant_id.isin(norm_ids)].groupby('odor_id').pleasantness.mean()
saved=pd.read_csv(OUT/'independent_odor_norms.csv').set_index('odor_id')['mean']
assert np.allclose(reference.reindex(saved.index),saved)
tests=pd.read_csv(OUT/'extension_tests.csv')
assert np.allclose(multipletests(tests.p_value,method='holm')[1],tests.p_holm)
new=json.loads((OUT/'D0_linear_random_slopes.json').read_text())
old=json.loads((ROOT/'results/models/S6_random_slopes.json').read_text())
value=lambda m: next(c['estimate'] for c in m['coefficients'] if c['term']=='familiarity_within_10')
assert abs(value(new)-value(old))<1e-5
validation=json.loads((OUT/'validation.json').read_text())
validation.update({'retest_fwl_crosscheck':True,'cv_observations_reconciled':True,
    'norm_means_recomputed':True,'holm_recomputed':True,
    'previous_s6_coefficient_difference':abs(value(new)-value(old)),
    'protocol_sha256':hashlib.sha256((ROOT/'docs/deepening_protocol.md').read_bytes()).hexdigest()})
(OUT/'validation.json').write_text(json.dumps(validation,indent=2),encoding='utf-8')
print('Extended analysis reconciliation passed.')
