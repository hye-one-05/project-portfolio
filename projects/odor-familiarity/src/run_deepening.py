"""Run the literature-motivated extension without changing the prior analysis."""
from pathlib import Path
import sys
import os
import tempfile
import shutil
import subprocess
import json
import hashlib

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
import numpy as np
import pandas as pd
from fit_models import prepare_data, save_json, save_csv
from r_backend import rscript_path

OUT = ROOT / 'results' / 'deepening'
OUT.mkdir(parents=True, exist_ok=True)
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
d, input_hash = prepare_data()
selected = ['source_record_id', 'participant_id', 'odor_id', 'odor_set', 'random_group',
            'pleasantness', 'familiarity', 'familiarity_within_10', 'familiarity_between_10',
            'intensity_within_10', 'intensity_between_10', 'intensity_sq_within',
            'intensity_sq_between', 'order_c']
with tempfile.TemporaryDirectory(prefix='olfaction_deepening_') as temp:
    stage = Path(temp)
    d[selected].to_csv(stage / 'data.csv', index=False, encoding='ascii')
    shutil.copy2(ROOT / 'src/deepen_models.R', stage / 'deepen_models.R')
    log = OUT / 'execution.log'
    with log.open('wb') as handle:
        result = subprocess.run([rscript_path(), '--vanilla',
                                 str(stage / 'deepen_models.R'), str(stage)],
                                cwd=stage, stdout=handle, stderr=subprocess.STDOUT, timeout=1200)
    # Preserve partial results on failure for diagnosis.
    for f in (stage / 'output').glob('*'):
        shutil.copy2(f, OUT / f.name)
    if result.returncode:
        raise RuntimeError(f'Extended analysis failed; inspect {log}')

pred = pd.read_csv(OUT / 'cross_validation_predictions.csv')
assert len(pred) == 3 * len(d)
assert not pred.duplicated(['source_record_id', 'model']).any()
folds = pd.read_csv(OUT / 'participant_cv_folds.csv')
assert folds['participant_id'].is_unique
assert set(folds['participant_id']) == set(d['participant_id'].astype(str))
assert pred.groupby('participant_id')['fold'].nunique().max() == 1
diagnostics = json.loads((OUT / 'model_diagnostics.json').read_text())
assert all(info['converged'] for info in diagnostics.values())
assert all(info['fixed_rank'] == info['fixed_columns'] for info in diagnostics.values())

def metric(frame):
    err = frame['observed'] - frame['prediction']
    return {'n': len(frame), 'rmse': np.sqrt(np.mean(err**2)), 'mae': np.mean(np.abs(err)),
            'out_of_range_predictions': int(((frame['prediction'] < 1) | (frame['prediction'] > 100)).sum())}

overall = pd.DataFrame([{'model': name, **metric(g)} for name, g in pred.groupby('model')])
byfold = pd.DataFrame([{'fold': fold, 'model': name, **metric(g)}
                      for (fold, name), g in pred.groupby(['fold', 'model'])])
save_csv(overall, OUT / 'cross_validation_metrics.csv')
save_csv(byfold, OUT / 'cross_validation_metrics_by_fold.csv')
wide = pred.pivot(index=['source_record_id', 'participant_id'], columns='model', values='prediction')
observed = pred.drop_duplicates('source_record_id').set_index('source_record_id')['observed']
for name in ['baseline', 'linear', 'spline']:
    wide[name + '_sq'] = (wide[name] - observed.reindex(wide.index.get_level_values(0)).to_numpy())**2
parts = wide.groupby('participant_id').agg(n=('baseline_sq', 'size'),
           baseline=('baseline_sq', 'sum'), linear=('linear_sq', 'sum'), spline=('spline_sq', 'sum'))
arr = parts.to_numpy(); rng = np.random.default_rng(20261017)
improvements = []
for b in range(2000):
    sample = arr[rng.integers(0, len(arr), len(arr))].sum(axis=0)
    rmses = np.sqrt(sample[1:] / sample[0])
    improvements.append([rmses[0]-rmses[1], rmses[0]-rmses[2], rmses[1]-rmses[2]])
improvements = np.asarray(improvements)
obs = overall.set_index('model')['rmse']
comparisons = []
for j, (a, b) in enumerate([('baseline','linear'),('baseline','spline'),('linear','spline')]):
    comparisons.append({'reference': a, 'added_model': b, 'rmse_improvement': obs[a]-obs[b],
       'ci_lower': np.quantile(improvements[:,j], .025), 'ci_upper': np.quantile(improvements[:,j], .975),
       'percent_improvement': 100*(obs[a]-obs[b])/obs[a],
       'bootstrap_unit': 'participant', 'bootstrap_replicates': 2000,
       'uncertainty': 'paired percentile bootstrap of fixed out-of-fold predictions; no refitting'})
save_csv(pd.DataFrame(comparisons), OUT / 'cross_validation_improvements.csv')
save_json({'input_sha256': input_hash, 'protocol_sha256': hashlib.sha256((ROOT/'docs/deepening_protocol.md').read_bytes()).hexdigest(),
           'models': len(diagnostics), 'all_converged': True,
           'singular_models': [k for k,v in diagnostics.items() if v['singular']],
           'cv_participant_leakage': False, 'prediction_rows_per_model': len(d),
           'source_unchanged': hashlib.sha256((ROOT/'data/processed/analysis.csv').read_bytes()).hexdigest()==input_hash},
          OUT / 'validation.json')
print(overall.to_string(index=False))
print(pd.read_csv(OUT/'primary_tests.csv').to_string(index=False))
print(pd.DataFrame(comparisons).to_string(index=False))
