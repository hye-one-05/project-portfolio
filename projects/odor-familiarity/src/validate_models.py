"""Independently verify the main lme4 fit using sparse Gaussian GLS algebra."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
import json
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import splu
from threadpoolctl import threadpool_limits
from fit_models import prepare_data, WITHIN
import statsmodels.formula.api as smf


def main():
    d, digest = prepare_data()
    info = json.loads((ROOT / 'results/models/M3_within_between.json').read_text(encoding='utf-8'))
    design = smf.ols(WITHIN, data=d, missing='raise')
    x = pd.DataFrame(design.exog, columns=design.exog_names)[info['coefficient_order']].to_numpy()
    y = d['pleasantness'].to_numpy()
    people = d.participant_id.cat.codes.to_numpy(dtype=np.int64)
    odors = d.odor_id.cat.codes.to_numpy(dtype=np.int64)
    nparticipant, nodor, n = d.participant_id.nunique(), d.odor_id.nunique(), len(d)
    z = sparse.coo_matrix((np.ones(2*n),
                           (np.r_[np.arange(n), np.arange(n)], np.r_[people, nparticipant+odors])),
                          shape=(n,nparticipant+nodor)).tocsc()
    components = info['variance_components']
    variance = np.r_[np.repeat(components['participant'], nparticipant), np.repeat(components['odor'], nodor)]
    sigma2 = components['residual']
    a = z.T @ z / sigma2 + sparse.diags(1/variance, format='csc')
    factor = splu(a.tocsc())
    def vinv(matrix):
        return matrix/sigma2 - z @ factor.solve(z.T @ matrix) / (sigma2**2)
    vx = vinv(x)
    covariance = np.linalg.inv(x.T @ vx)
    beta = covariance @ (x.T @ vinv(y))
    residual = y-x@beta
    logdet_v = n*np.log(sigma2)+np.log(variance).sum()+np.log(np.abs(factor.U.diagonal())).sum()
    log_likelihood = -0.5*(n*np.log(2*np.pi)+logdet_v+residual@vinv(residual))
    expected = np.array([row['estimate'] for row in info['coefficients']])
    se_expected = np.array([row['standard_error'] for row in info['coefficients']])
    differences = {
        'maximum_absolute_coefficient_difference': float(np.max(np.abs(beta-expected))),
        'maximum_absolute_standard_error_difference': float(np.max(np.abs(np.sqrt(np.diag(covariance))-se_expected))),
        'absolute_log_likelihood_difference': float(abs(log_likelihood-info['log_likelihood'])),
    }
    assert differences['maximum_absolute_coefficient_difference'] < 1e-6
    assert differences['maximum_absolute_standard_error_difference'] < 1e-6
    assert differences['absolute_log_likelihood_difference'] < 1e-6
    all_models = pd.read_csv(ROOT / 'results/tables/model_comparison.csv')
    assert all_models['converged'].all() and all_models['warning_count'].eq(0).all()
    assert all_models['fixed_effect_columns'].eq(all_models['fixed_effect_rank']).all()
    assert all_models.loc[~all_models.model.eq('S5_complete10'),'n_rows'].eq(len(d)).all()
    output = {'method': 'independent sparse Gaussian GLS at the fitted variance components',
              'input_sha256': digest, 'n_rows': n, 'random_effect_columns': z.shape[1],
              'models_checked': len(all_models), 'all_models_converged_without_warnings': True,
              'all_fixed_designs_full_rank': True, **differences, 'passed': True}
    (ROOT / 'results/models/numerical_validation.json').write_text(json.dumps(output, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
