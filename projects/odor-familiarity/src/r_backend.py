"""Efficient lme4 execution for the same prespecified mixed models."""
import csv
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
def rscript_path():
    configured = os.environ.get('RSCRIPT', 'Rscript')
    executable = shutil.which(configured)
    if executable is None:
        raise FileNotFoundError('Add Rscript to PATH or set RSCRIPT to its executable path.')
    return executable


def fit(formula, data, crossed, name, random_slopes=False):
    with tempfile.TemporaryDirectory(prefix='olfactory_fit_') as scratch:
        staging = Path(scratch)
        formula_r = re.sub(r'C\((\w+)\)', r'\1', formula)
        (staging / 'config.json').write_text(json.dumps({'formula': formula_r, 'crossed': crossed, 'random_slopes': random_slopes}), encoding='ascii')
        selected = ['source_record_id', 'participant_id', 'odor_id', 'odor_set', 'random_group',
                    'pleasantness', 'familiarity_10', 'intensity_10', 'familiarity_within_10',
                    'familiarity_between_10', 'intensity_within_10', 'intensity_between_10',
                    'intensity_sq_within', 'intensity_sq_between', 'order_c']
        data[selected].to_csv(staging / 'data.csv', index=False, encoding='ascii')
        shutil.copy2(ROOT / 'src/fit_mixed.R', staging / 'fit_mixed.R')
        result = subprocess.run([rscript_path(), '--vanilla', str(staging / 'fit_mixed.R'), str(staging)],
                                cwd=staging, capture_output=True, timeout=300)
        (ROOT / f'results/models/{name}_execution.log').write_bytes(result.stdout + result.stderr)
        if result.returncode:
            raise RuntimeError(f'R model failed: {name}; see execution log')
        output = json.loads((staging / 'result.json').read_text(encoding='utf-8'))
        with (staging / 'predictions.csv').open(newline='', encoding='ascii') as handle:
            predictions = list(csv.DictReader(handle))
        output['predictions'] = predictions
        output['summary_text'] = (staging / 'summary.txt').read_text(encoding='utf-8', errors='replace')
        return output


def normalize_term(term):
    if term == '(Intercept)':
        return 'Intercept'
    for column in ['odor_set', 'random_group', 'odor_id']:
        if term.startswith(column):
            return f'C({column})[T.{term[len(column):]}]'
    return term
