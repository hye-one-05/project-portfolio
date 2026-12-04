"""Run the independent R check through an ASCII scratch path on Windows."""
from pathlib import Path
import csv
import shutil
import subprocess
import tempfile

from r_backend import rscript_path

ROOT = Path(__file__).resolve().parents[1]

(ROOT / 'results/models').mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory(prefix='olfactory_check_') as scratch:
    staging = Path(scratch)
    (staging / 'data/processed').mkdir(parents=True)
    (staging / 'results/models').mkdir(parents=True)
    fields = ['source_record_id', 'participant_id', 'odor_id', 'odor_set', 'random_group', 'odor_order',
              'pleasantness', 'familiarity_within', 'familiarity_person_mean',
              'intensity_within', 'intensity_person_mean']
    with (ROOT / 'data/processed/analysis.csv').open(encoding='utf-8-sig', newline='') as source:
        rows = [{key: row[key] for key in fields} for row in csv.DictReader(source)]
    with (staging / 'data/processed/analysis.csv').open('w', encoding='ascii', newline='') as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    shutil.copy2(ROOT / 'src/crosscheck_main.R', staging / 'crosscheck_main.R')
    result = subprocess.run([rscript_path(), '--vanilla', str(staging / 'crosscheck_main.R'), str(staging)],
                            cwd=staging, capture_output=True, timeout=240)
    (ROOT / 'results/models/lme4_execution.log').write_bytes(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError('Independent R fit failed; see lme4_execution.log')
    shutil.copy2(staging / 'results/models/main_lme4_crosscheck.json', ROOT / 'results/models/main_lme4_crosscheck.json')
    print(result.stdout.decode('utf-8', errors='replace'))
