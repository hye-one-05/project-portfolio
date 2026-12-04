"""Fit the prespecified OLS and crossed mixed models, retaining diagnostics."""
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels
import statsmodels.formula.api as smf
from statsmodels.stats.sandwich_covariance import cov_cluster_2groups
from threadpoolctl import threadpool_limits
from r_backend import fit as fit_r_backend, normalize_term

TABLES = ROOT / 'results' / 'tables'
MODELS = ROOT / 'results' / 'models'
CONTEXT = 'C(odor_set) + order_c + C(random_group)'
POOLED = 'pleasantness ~ familiarity_10 + intensity_10 + ' + CONTEXT
WITHIN = ('pleasantness ~ familiarity_within_10 + familiarity_between_10 + '
          'intensity_within_10 + intensity_between_10 + ' + CONTEXT)
QUADRATIC = WITHIN + ' + intensity_sq_within + intensity_sq_between'
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')


def safe_json(obj):
    if isinstance(obj, dict):
        return {str(k): safe_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [safe_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return safe_json(obj.tolist())
    if isinstance(obj, (np.integer, np.bool_)):
        return obj.item()
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    return obj


def save_json(value, path):
    path.write_text(json.dumps(safe_json(value), ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def save_csv(frame, path):
    frame.to_csv(path, index=False, encoding='utf-8-sig', lineterminator='\n')


def annotate_pvalues(frame, degrees=None):
    frame = frame.copy()
    statistic = np.abs(frame['estimate'].to_numpy() / frame['standard_error'].to_numpy())
    log_p = np.log(2) + (stats.norm.logsf(statistic) if degrees is None else stats.t.logsf(statistic, degrees))
    frame['log10_p_value'] = log_p / np.log(10)
    frame['p_value'] = np.exp(log_p)
    frame['p_value_underflow'] = frame['p_value'].eq(0)
    frame.loc[frame['p_value_underflow'], 'p_value'] = np.nan
    frame['p_value_display'] = ['<0.001' if value < np.log(0.001) else f'{np.exp(value):.4f}' for value in log_p]
    return frame


def prepare_data():
    path = ROOT / 'data' / 'processed' / 'analysis.csv'
    cleaning = json.loads((TABLES / 'cleaning_summary.json').read_text(encoding='utf-8'))
    expected = cleaning['outputs']['data/processed/analysis.csv']['sha256']
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError('The cleaned input changed; repeat cleaning or resolve provenance first')
    data = pd.read_csv(path)
    for col in ['participant_id', 'odor_id', 'odor_set', 'random_group']:
        data[col] = data[col].astype('category')
    data['familiarity_10'] = (data['familiarity'] - 50) / 10
    data['intensity_10'] = (data['intensity'] - 50) / 10
    for col in ['familiarity', 'intensity']:
        data[col + '_within_10'] = data[col + '_within'] / 10
        data[col + '_between_10'] = (data[col + '_person_mean'] - 50) / 10
    data['order_c'] = data['odor_order'] - 5.5
    intensity_sq = data['intensity_10'] ** 2
    data['intensity_sq_between'] = intensity_sq.groupby(data['participant_id'], observed=True).transform('mean')
    data['intensity_sq_within'] = intensity_sq - data['intensity_sq_between']
    data['_one_group'] = 1
    return data, expected


def fit_with_r(name, formula, data, crossed):
    started = time.perf_counter()
    print(f'START {name} n={len(data)} engine=lme4', flush=True)
    output = fit_r_backend(formula, data, crossed, name, random_slopes=name == 'S6_random_slopes')
    terms = [normalize_term(term) for term in output['coefficient_order']]
    estimates = np.asarray(output['estimates'])
    se = np.asarray(output['standard_errors'])
    cov = np.asarray(output['covariance'])
    if not output['converged'] or output['singular']:
        save_json(output, MODELS / f'{name}_failure.json')
        raise ValueError(f'{name} did not produce a nonsingular converged fit')
    original_design = smf.ols(formula, data=data, missing='raise').exog
    rank = int(np.linalg.matrix_rank(original_design))
    assert rank == original_design.shape[1] == len(terms) == output['fixed_effect_rank']
    assert np.isfinite(se).all() and (se > 0).all()
    assert np.allclose(np.sqrt(np.diag(cov)), se)
    coefficients = pd.DataFrame({
        'model': name, 'term': terms, 'estimate': estimates, 'standard_error': se,
        'ci_lower': estimates - stats.norm.ppf(0.975) * se,
        'ci_upper': estimates + stats.norm.ppf(0.975) * se,
        'p_value': 2 * stats.norm.sf(np.abs(estimates / se)),
        'uncertainty': 'model-based Wald normal',
    })
    coefficients = annotate_pvalues(coefficients)
    predictions = pd.DataFrame(output['predictions'])
    for column in predictions:
        predictions[column] = pd.to_numeric(predictions[column], errors='raise')
    assert predictions['source_record_id'].is_unique
    assert set(predictions['source_record_id']) == set(data['source_record_id'])
    predictions = predictions.set_index('source_record_id').loc[data['source_record_id']]
    fixed_prediction = predictions['fixed_prediction'].to_numpy()
    conditional_prediction = predictions['conditional_prediction'].to_numpy()
    residual = data['pleasantness'].to_numpy() - conditional_prediction
    groups = {'participant_id': 'participant', 'odor_id': 'odor', 'Residual': 'residual'}
    variance = {}
    for row in output['variance_components']:
        group = groups[row['grp']]
        if row.get('var2'):
            variance[group + '_intercept_slope_covariance'] = row['vcov']
        elif row.get('var1') not in [None, '(Intercept)']:
            variance[group + '_familiarity_slope'] = row['vcov']
        else:
            variance[group] = row['vcov']
    warning_list = output['warnings'] if isinstance(output['warnings'], list) else [output['warnings']]
    info = {
        'model': name, 'formula': formula, 'fit_method': 'ML',
        'engine': output['engine'], 'engine_version': output['engine_version'], 'r_version': output['r_version'],
        'random_structure': ('crossed participant and odor intercepts and familiarity slopes' if name == 'S6_random_slopes' else
                             'crossed participant and odor intercepts' if crossed else 'participant intercept; odor fixed effects'),
        'n_rows': len(data), 'n_participants': int(data['participant_id'].nunique()), 'n_odors': int(data['odor_id'].nunique()),
        'fixed_effect_columns': len(terms), 'fixed_effect_rank': rank,
        'converged': True, 'singular': False, 'warnings': warning_list,
        'optimizer_attempts': [{'method': 'bobyqa', 'converged': True, 'log_likelihood': output['log_likelihood']}],
        'log_likelihood': output['log_likelihood'], 'aic': output['aic'], 'bic': output['bic'],
        'variance_components': variance, 'uncertainty': 'model-based Wald normal',
        'elapsed_seconds': time.perf_counter()-started, 'coefficient_covariance': cov,
        'coefficient_order': terms, 'coefficients': coefficients.to_dict(orient='records'),
        'diagnostics': {
            'conditional_residual_rmse_training_only': float(np.sqrt(np.mean(residual**2))),
            'conditional_residual_skewness': float(stats.skew(residual)),
            'conditional_residual_excess_kurtosis': float(stats.kurtosis(residual)),
            'conditional_prediction_outside_1_100_count': int(((conditional_prediction < 1) | (conditional_prediction > 100)).sum()),
            'fixed_prediction_outside_1_100_count': int(((fixed_prediction < 1) | (fixed_prediction > 100)).sum()),
            'absolute_residual_fitted_spearman': float(stats.spearmanr(np.abs(residual), conditional_prediction).statistic),
        },
    }
    save_csv(coefficients, TABLES / f'{name}_coefficients.csv')
    save_json(info, MODELS / f'{name}.json')
    (MODELS / f'{name}_summary.txt').write_text(output['summary_text'], encoding='utf-8')
    if name == 'M3_within_between':
        table = data[['source_record_id', 'participant_id', 'odor_id', 'pleasantness', 'familiarity_within']].copy()
        table['fixed_prediction'] = fixed_prediction
        table['conditional_prediction'] = conditional_prediction
        table['conditional_residual'] = residual
        save_csv(table, TABLES / 'main_model_predictions.csv')
    term = 'familiarity_10' if name == 'M2_crossed' else 'familiarity_within_10'
    main = coefficients.loc[coefficients['term'].eq(term)].iloc[0]
    print(f'DONE {name} effect10={main.estimate:.6f} CI=[{main.ci_lower:.6f}, {main.ci_upper:.6f}] seconds={info["elapsed_seconds"]:.1f}', flush=True)
    return info, coefficients


def fit_one(name, formula, data, crossed=True, ols=False, engine='lme4'):
    if name == 'S6_random_slopes' and engine != 'lme4':
        raise ValueError('The random-slope sensitivity is implemented with lme4 only')
    if not ols and engine == 'lme4':
        return fit_with_r(name, formula, data, crossed)
    started = time.perf_counter()
    print(f'START {name} n={len(data)}', flush=True)
    warning_text, attempts = [], []
    if ols:
        model = smf.ols(formula, data=data, missing='raise')
        result = model.fit()
        cov, _, _ = cov_cluster_2groups(result, data['participant_id'].cat.codes.to_numpy(), data['odor_id'].cat.codes.to_numpy(), use_correction=True)
        degrees = min(data['participant_id'].nunique(), data['odor_id'].nunique()) - 1
        se = np.sqrt(np.diag(cov))
        critical = stats.t.ppf(0.975, degrees)
        pvalues = 2 * stats.t.sf(np.abs(result.params.to_numpy() / se), degrees)
        uncertainty = f'two-way cluster t, df={degrees}'
        variance = {}
        converged = True
    else:
        if crossed:
            model = smf.mixedlm(formula, data=data, groups='_one_group', re_formula='0',
                                vc_formula={'participant': '0 + C(participant_id)', 'odor': '0 + C(odor_id)'},
                                use_sparse=True, missing='raise')
        else:
            model = smf.mixedlm(formula, data=data, groups='participant_id', re_formula='1', missing='raise')
        result = None
        for method in ['lbfgs', 'powell']:
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter('always')
                try:
                    fit = model.fit(reml=False, method=method, maxiter=500, full_output=True, disp=False)
                    attempts.append({'method': method, 'converged': bool(fit.converged), 'log_likelihood': float(fit.llf)})
                    if result is None or (fit.converged and not result.converged) or (fit.converged == result.converged and fit.llf > result.llf):
                        result = fit
                except Exception as error:
                    attempts.append({'method': method, 'error': repr(error)})
                warning_text.extend(str(w.message) for w in captured)
            if result is not None and result.converged:
                break
        if result is None or not result.converged:
            save_json({'model': name, 'status': 'failed', 'attempts': attempts, 'warnings': warning_text}, MODELS / f'{name}_failure.json')
            raise RuntimeError(f'{name} did not converge; see saved attempts')
        cov = result.cov_params().loc[result.fe_params.index, result.fe_params.index].to_numpy()
        se = np.sqrt(np.diag(cov))
        critical = stats.norm.ppf(0.975)
        pvalues = 2 * stats.norm.sf(np.abs(result.fe_params.to_numpy() / se))
        uncertainty = 'model-based Wald normal'
        variance = dict(zip(model.exog_vc.names, map(float, result.vcomp)))
        if not crossed:
            variance['participant'] = float(result.cov_re.iloc[0, 0])
        variance['residual'] = float(result.scale)
        converged = bool(result.converged)
    params = result.params if ols else result.fe_params
    if not np.isfinite(se).all() or (se <= 0).any():
        raise ValueError(f'{name} has invalid coefficient standard errors')
    rank = int(np.linalg.matrix_rank(model.exog))
    if rank != model.exog.shape[1]:
        raise ValueError(f'{name} fixed effects are not identifiable')
    coefficients = pd.DataFrame({
        'model': name, 'term': params.index, 'estimate': params.to_numpy(), 'standard_error': se,
        'ci_lower': params.to_numpy() - critical * se, 'ci_upper': params.to_numpy() + critical * se,
        'p_value': pvalues, 'uncertainty': uncertainty,
    })
    if ols:
        coefficients['standard_error_independent_ols'] = result.bse.to_numpy()
    coefficients = annotate_pvalues(coefficients, degrees if ols else None)
    fixed_prediction = model.exog @ params.to_numpy()
    conditional_prediction = np.asarray(result.fittedvalues)
    residual = data['pleasantness'].to_numpy() - conditional_prediction
    diagnostics = {
        'conditional_residual_rmse_training_only': float(np.sqrt(np.mean(residual ** 2))),
        'conditional_residual_skewness': float(stats.skew(residual)),
        'conditional_residual_excess_kurtosis': float(stats.kurtosis(residual)),
        'conditional_prediction_outside_1_100_count': int(((conditional_prediction < 1) | (conditional_prediction > 100)).sum()),
        'fixed_prediction_outside_1_100_count': int(((fixed_prediction < 1) | (fixed_prediction > 100)).sum()),
        'absolute_residual_fitted_spearman': float(stats.spearmanr(np.abs(residual), conditional_prediction).statistic),
    }
    info = {
        'model': name, 'formula': formula, 'fit_method': 'OLS' if ols else 'ML',
        'engine': 'statsmodels', 'engine_version': statsmodels.__version__,
        'random_structure': 'none' if ols else ('crossed participant and odor intercepts' if crossed else 'participant intercept; odor fixed effects'),
        'n_rows': len(data), 'n_participants': int(data['participant_id'].nunique()),
        'n_odors': int(data['odor_id'].nunique()), 'fixed_effect_columns': model.exog.shape[1],
        'fixed_effect_rank': rank, 'converged': converged, 'warnings': list(dict.fromkeys(warning_text)),
        'optimizer_attempts': attempts, 'log_likelihood': float(result.llf),
        'aic': float(result.aic), 'bic': float(result.bic), 'variance_components': variance,
        'uncertainty': uncertainty, 'elapsed_seconds': time.perf_counter() - started,
        'coefficient_covariance': cov, 'coefficient_order': params.index.tolist(),
        'coefficients': coefficients.to_dict(orient='records'), 'diagnostics': diagnostics,
    }
    save_csv(coefficients, TABLES / f'{name}_coefficients.csv')
    save_json(info, MODELS / f'{name}.json')
    summary_note = ('OLS coefficients below use conventional independent-observation standard errors. '
                    'Use the coefficient CSV for the reported two-way clustered standard errors and t confidence intervals.\n\n') if ols else ''
    (MODELS / f'{name}_summary.txt').write_text(summary_note + str(result.summary()) + '\n', encoding='utf-8')
    if name == 'M3_within_between':
        predictions = data[['source_record_id', 'participant_id', 'odor_id', 'pleasantness', 'familiarity_within']].copy()
        predictions['fixed_prediction'] = fixed_prediction
        predictions['conditional_prediction'] = conditional_prediction
        predictions['conditional_residual'] = residual
        save_csv(predictions, TABLES / 'main_model_predictions.csv')
    focus = 'familiarity_10' if ols or name == 'M2_crossed' else 'familiarity_within_10'
    focus_row = coefficients.loc[coefficients['term'].eq(focus)].iloc[0]
    print(f'DONE {name} effect10={focus_row.estimate:.6f} CI=[{focus_row.ci_lower:.6f}, {focus_row.ci_upper:.6f}] seconds={info["elapsed_seconds"]:.1f}', flush=True)
    return info, coefficients


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', nargs='*', help='Optional model names, otherwise run the full prespecified set')
    parser.add_argument('--engine', choices=['lme4', 'statsmodels'], default='lme4')
    parser.add_argument('--refresh-tables', action='store_true', help='Rebuild tables from saved fits without refitting')
    args = parser.parse_args()
    for directory in (TABLES, MODELS):
        directory.mkdir(parents=True, exist_ok=True)
    data, input_hash = prepare_data()
    definitions = {
        'M1_ols': (POOLED, True, True, data),
        'M2_crossed': (POOLED, True, False, data),
        'M3_within_between': (WITHIN, True, False, data),
        'S2_quadratic_random_odor': (QUADRATIC, True, False, data),
        'S3_linear_fixed_odor': (WITHIN + ' + C(odor_id)', False, False, data),
        'S4_quadratic_fixed_odor': (QUADRATIC + ' + C(odor_id)', False, False, data),
        'S5_complete10': (WITHIN, True, False, data.loc[data['n_ratings'].eq(10)].copy()),
        'S6_random_slopes': (WITHIN, True, False, data),
    }
    selected = [] if args.refresh_tables else (args.models or list(definitions))
    with threadpool_limits(limits=4):
        for name in selected:
            formula, crossed, ols, selected_data = definitions[name]
            fit_one(name, formula, selected_data, crossed=crossed, ols=ols, engine=args.engine)
    all_results = []
    coefficient_frames, focused = [], []
    for name in definitions:
        path = MODELS / f'{name}.json'
        if not path.exists():
            continue
        info = json.loads(path.read_text(encoding='utf-8'))
        info['input_sha256'] = input_hash
        all_results.append(info)
        coefficients = pd.DataFrame(info['coefficients'])
        coefficients = annotate_pvalues(coefficients, min(info['n_participants'], info['n_odors']) - 1 if name == 'M1_ols' else None)
        info['coefficients'] = coefficients.to_dict(orient='records')
        save_json(info, path)
        save_csv(coefficients, TABLES / f'{name}_coefficients.csv')
        coefficient_frames.append(coefficients)
        term = 'familiarity_10' if name in ['M1_ols', 'M2_crossed'] else 'familiarity_within_10'
        row = coefficients.loc[coefficients['term'].eq(term)].iloc[0].to_dict()
        row.update({'n_rows': info['n_rows'], 'n_participants': info['n_participants'], 'n_odors': info['n_odors'],
                    'converged': info['converged'], 'estimand': 'pooled familiarity' if term == 'familiarity_10' else 'within-person familiarity'})
        focused.append(row)
    save_csv(pd.concat(coefficient_frames, ignore_index=True), TABLES / 'model_coefficients.csv')
    save_csv(pd.DataFrame(focused), TABLES / 'familiarity_effects.csv')
    comparison = [{k: info[k] for k in ['model', 'n_rows', 'n_participants', 'n_odors', 'fixed_effect_columns', 'fixed_effect_rank',
                  'converged', 'log_likelihood', 'aic', 'bic', 'elapsed_seconds']} | {
                  'participant_variance': info['variance_components'].get('participant'),
                  'odor_variance': info['variance_components'].get('odor'),
                  'residual_variance': info['variance_components'].get('residual'),
                  'warning_count': len(info['warnings']), **info['diagnostics']} for info in all_results]
    save_csv(pd.DataFrame(comparison), TABLES / 'model_comparison.csv')
    environment = {package: importlib.metadata.version(package) for package in [
        'numpy', 'pandas', 'statsmodels', 'scipy', 'patsy', 'matplotlib', 'threadpoolctl']}
    save_json({'generated_at_utc': datetime.now(timezone.utc).isoformat(), 'input_sha256': input_hash,
               'specification_sha256': hashlib.sha256((ROOT / 'docs/model_specification.md').read_bytes()).hexdigest(),
               'versions': environment, 'models_completed': [info['model'] for info in all_results]}, MODELS / 'analysis_manifest.json')


if __name__ == '__main__':
    main()
