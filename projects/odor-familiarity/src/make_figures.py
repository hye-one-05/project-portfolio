"""Create exportable research figures and the descriptive source tables."""
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ['MPLCONFIGDIR'] = str(ROOT / '.plot_cache')
import hashlib
import json
import textwrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd
from scipy import stats

TABLES = ROOT / 'results/tables'
FIGURES = ROOT / 'results/figures'
default_font = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts' / 'malgun.ttf'
font_path = Path(os.environ.get('KOREAN_FONT_PATH', str(default_font)))
if not font_path.is_file():
    raise FileNotFoundError('Set KOREAN_FONT_PATH to a Korean font file.')
font_manager.fontManager.addfont(str(font_path))
korean_font = font_manager.FontProperties(fname=str(font_path)).get_name()
plt.rcParams.update({
    'font.family': korean_font, 'font.size': 11, 'axes.titlesize': 13,
    'axes.labelsize': 11, 'axes.unicode_minus': False, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.edgecolor': '#A6ADB4', 'axes.labelcolor': '#24323E',
    'text.color': '#24323E', 'xtick.color': '#465360', 'ytick.color': '#465360',
    'axes.axisbelow': True, 'grid.alpha': 0.25, 'grid.color': '#B7C2CB',
    'savefig.facecolor': 'white', 'svg.fonttype': 'path', 'figure.dpi': 120,
})
BLUE, TEAL, CORAL = '#3F68A6', '#087E8B', '#C65F47'
MANIFEST = []


def export(fig, name, title, caption, rect=(0, 0.06, 1, 0.94)):
    fig.suptitle(title, fontsize=18, fontweight='bold', y=0.985)
    wrapped_caption = textwrap.fill(caption, width=int(fig.get_figwidth()*7.5))
    fig.text(0.015, 0.012, wrapped_caption, fontsize=9, va='bottom', linespacing=1.35)
    bottom = max(rect[1], (len(wrapped_caption.splitlines())*0.17+0.15)/fig.get_figheight())
    fig.tight_layout(rect=(rect[0], bottom, rect[2], rect[3]))
    for suffix in ['png', 'svg']:
        destination = FIGURES / f'{name}.{suffix}'
        fig.savefig(destination, dpi=300)
        MANIFEST.append({'figure': name, 'format': suffix, 'title': title,
                         'path': str(destination.relative_to(ROOT)).replace('\\', '/'),
                         'sha256': hashlib.sha256(destination.read_bytes()).hexdigest()})
    plt.close(fig)


def csv(frame, filename):
    frame.to_csv(TABLES / filename, index=False, encoding='utf-8-sig', lineterminator='\n')


def descriptives(d):
    summary = d[['familiarity', 'intensity', 'pleasantness']].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).T.reset_index(names='variable')
    csv(summary, 'descriptive_summary.csv')
    odors = d.groupby(['odor_id', 'odor_name'], sort=True).agg(
        n=('pleasantness', 'size'), pleasantness_mean=('pleasantness', 'mean'),
        pleasantness_median=('pleasantness', 'median'), pleasantness_sd=('pleasantness', 'std'),
        pleasantness_q25=('pleasantness', lambda x: x.quantile(0.25)),
        pleasantness_q75=('pleasantness', lambda x: x.quantile(0.75)),
        familiarity_mean=('familiarity', 'mean'), intensity_mean=('intensity', 'mean'),
    ).reset_index()
    csv(odors, 'odor_summary.csv')
    within_p = d['pleasantness'] - d.groupby('participant_id')['pleasantness'].transform('mean')
    correlations = [
        ('individual_rating', 'familiarity', 'pleasantness', len(d), stats.pearsonr(d.familiarity, d.pleasantness).statistic),
        ('individual_rating', 'intensity', 'pleasantness', len(d), stats.pearsonr(d.intensity, d.pleasantness).statistic),
        ('person_centered_rating', 'familiarity_within', 'pleasantness_within', len(d), stats.pearsonr(d.familiarity_within, within_p).statistic),
        ('odor_mean_unweighted', 'familiarity_mean', 'pleasantness_mean', len(odors), stats.pearsonr(odors.familiarity_mean, odors.pleasantness_mean).statistic),
    ]
    csv(pd.DataFrame(correlations, columns=['unit', 'x', 'y', 'n_units', 'pearson_r_descriptive']), 'descriptive_correlations.csv')

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
    for ax, column, label, color in zip(axes, ['familiarity', 'intensity', 'pleasantness'], ['익숙함', '강도', '쾌적성'], [TEAL, BLUE, CORAL]):
        ax.hist(d[column], bins=np.arange(0.5, 101, 5), color=color, alpha=0.85, edgecolor='white', linewidth=0.5)
        ax.axvline(d[column].median(), color='#27333E', linestyle='--', linewidth=1.3)
        ax.set(xlim=(0, 101), xlabel=f'{label} 점수', title=label)
        ax.grid(axis='y')
        ax.text(0.03, 0.96, f'평균 {d[column].mean():.2f}\n중앙값 {d[column].median():.0f}',
                transform=ax.transAxes, va='top', fontsize=10)
    axes[0].set_ylabel('평가 건수')
    export(fig, '01_score_distributions', '익숙함과 강도 및 쾌적성의 분포',
           '1,094명 · 10,805건 · 73종  |  점수 범위 1~100  |  점선은 중앙값. 반복 평가를 합친 기술통계입니다.')

    ordered = odors.sort_values(['pleasantness_mean', 'odor_id'])
    parts = np.array_split(ordered['odor_id'].to_numpy(), 2)
    fig, axes = plt.subplots(1, 2, figsize=(16, 18.5), sharex=True)
    lookup = odors.set_index('odor_id')
    for ax, codes in zip(axes, parts):
        values = [d.loc[d.odor_id.eq(code), 'pleasantness'].to_numpy() for code in codes]
        labels = [f'{textwrap.shorten(str(lookup.loc[code,"odor_name"]).strip(), width=32, placeholder="…")} (n={lookup.loc[code,"n"]})' for code in codes]
        boxes = ax.boxplot(values, orientation='horizontal', tick_labels=labels, patch_artist=True,
                           widths=0.6, showfliers=True,
                           medianprops={'color': '#21333F', 'linewidth': 1.1},
                           flierprops={'marker': '.', 'markersize': 2, 'alpha': 0.3, 'markeredgecolor': TEAL},
                           whiskerprops={'color': '#7A9298'}, capprops={'color': '#7A9298'})
        for patch in boxes['boxes']:
            patch.set(facecolor='#CBE5E6', edgecolor=TEAL, linewidth=0.8)
        ax.set(xlim=(0, 101), xlabel='쾌적성 점수')
        ax.tick_params(axis='y', labelsize=8)
        ax.grid(axis='x')
    export(fig, '02_odor_pleasantness_boxplots', '냄새별 쾌적성 평가의 분포',
           '평균 쾌적성 순서로 왼쪽 열 아래부터 오른쪽 열 위까지 배열. 상자는 25~75백분위, 선은 중앙값, 수염은 1.5 IQR 이내, 점은 바깥 관측입니다.',
           rect=(0, 0.035, 1, 0.965))

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    specifications = [
        (axes[0, 0], d.familiarity, d.pleasantness, '익숙함 점수', '쾌적성 점수', '개별 평가', (0, 101), (0, 101)),
        (axes[1, 0], d.familiarity_within, within_p, '자기 평균 대비 익숙함', '자기 평균 대비 쾌적성', '개인 평균을 뺀 평가', (-100, 100), (-100, 100)),
        (axes[1, 1], d.intensity, d.pleasantness, '강도 점수', '쾌적성 점수', '강도와 쾌적성', (0, 101), (0, 101)),
    ]
    for ax, x, y, xlabel, ylabel, title, xlim, ylim in specifications:
        scatter = ax.hexbin(x, y, gridsize=38, mincnt=1, bins='log', cmap='Blues', linewidths=0)
        ax.set(xlabel=xlabel, ylabel=ylabel, title=f'{title}  r={stats.pearsonr(x,y).statistic:.3f}', xlim=xlim, ylim=ylim)
        fig.colorbar(scatter, ax=ax, label='셀 안 평가 건수', fraction=0.04, pad=0.02)
    ax = axes[0, 1]
    ax.scatter(odors.familiarity_mean, odors.pleasantness_mean, s=32, alpha=0.8, color=TEAL)
    ax.set(xlabel='냄새별 평균 익숙함', ylabel='냄새별 평균 쾌적성', xlim=(0, 101), ylim=(0, 101),
           title=f'냄새별 평균  r={stats.pearsonr(odors.familiarity_mean,odors.pleasantness_mean).statistic:.3f}')
    ax.grid()
    export(fig, '03_descriptive_relationships', '분석 단위에 따른 익숙함과 쾌적성의 관계',
           '개별 평가 10,805건, 냄새 평균 73개. r은 기술적 Pearson 상관계수입니다. 강도나 냄새 차이를 조정한 모형 결과와 구분해야 합니다.')
    return odors


def forest(effects, codes, labels, filename, title, caption):
    selected = effects.set_index('model').loc[codes]
    fig, ax = plt.subplots(figsize=(10.5, max(4.2, len(codes)*0.65+1.8)))
    positions = np.arange(len(codes))[::-1]
    for position, (code, row) in zip(positions, selected.iterrows()):
        color = CORAL if code == 'M3_within_between' else TEAL
        ax.errorbar(row.estimate, position, xerr=[[row.estimate-row.ci_lower], [row.ci_upper-row.estimate]],
                    fmt='o', color=color, markersize=7, capsize=4, linewidth=2)
        ax.text(row.ci_upper+0.08, position, f'{row.estimate:.2f} [{row.ci_lower:.2f}, {row.ci_upper:.2f}]', va='center', fontsize=10)
    ax.set_yticks(positions, labels)
    ax.axvline(0, color='#6A7885', linestyle='--', linewidth=1)
    ax.set(xlim=(0, max(selected.ci_upper)+2.1), xlabel='익숙함 10점 차이에 대응하는 쾌적성 점수 차이')
    ax.grid(axis='x')
    export(fig, filename, title, caption)


def model_figures(d):
    effects = pd.read_csv(TABLES / 'familiarity_effects.csv')
    forest(effects, ['M1_ols', 'M2_crossed', 'M3_within_between'],
           ['M1 일반 회귀 · 전체 점수', 'M2 사람·냄새 혼합모형 · 전체 점수', 'M3 주 모형 · 개인 내 익숙함'],
           '04_model_familiarity_estimates', '모형별 익숙함 계수',
           '점은 추정치, 선은 95% 신뢰구간. M1은 이원 군집 t 구간, M2·M3는 모형 기반 Wald 구간입니다. M3의 비교 단위는 개인 내 익숙함입니다.')
    main = effects.set_index('model').loc['M3_within_between']
    lo, hi = np.quantile(d.familiarity_within, [0.05, 0.95])
    x = np.linspace(np.floor(lo/5)*5, np.ceil(hi/5)*5, 161)
    estimate = main.estimate*x/10
    ends = np.stack([main.ci_lower*x/10, main.ci_upper*x/10])
    curve = pd.DataFrame({'familiarity_within_difference': x, 'pleasantness_difference': estimate,
                          'ci_lower': ends.min(axis=0), 'ci_upper': ends.max(axis=0)})
    csv(curve, 'within_familiarity_effect_curve.csv')
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.fill_between(x, curve.ci_lower, curve.ci_upper, color=TEAL, alpha=0.2, label='95% 신뢰구간')
    ax.plot(x, estimate, color=TEAL, linewidth=2.5, label='주 모형의 추정 관계')
    ax.axhline(0, color='#8B969F', linewidth=0.8)
    ax.axvline(0, color='#8B969F', linewidth=0.8)
    ax.scatter([10], [main.estimate], color=CORAL, zorder=5, s=60)
    ax.annotate(f'익숙함 +10점\n쾌적성 +{main.estimate:.2f}점\n95% CI {main.ci_lower:.2f}~{main.ci_upper:.2f}',
                xy=(10, main.estimate), xytext=(8, 13), fontsize=11,
                arrowprops={'arrowstyle': '-', 'color': CORAL})
    ax.set(xlabel='자기 평균 대비 익숙함 차이 (점)', ylabel='익숙함 차이와 관련된 쾌적성 점수 차이')
    ax.grid()
    ax.legend(loc='upper left', frameon=False)
    export(fig, '05_adjusted_within_familiarity', '같은 사람 안에서 더 익숙한 냄새를 더 쾌적하게 평가',
           'M3: 강도의 개인 내·개인 간 차이, 세트·순서·무작위 그룹, 사람·냄새 랜덤 절편을 반영. 음영은 계수의 불확실성이며 개별 점수의 예측구간이 아닙니다.')
    forest(effects, ['M3_within_between', 'S2_quadratic_random_odor', 'S3_linear_fixed_odor', 'S4_quadratic_fixed_odor', 'S5_complete10', 'S6_random_slopes'],
           ['강도 선형 · 냄새 랜덤효과', '강도 곡선 · 냄새 랜덤효과', '강도 선형 · 냄새 고정효과',
            '강도 곡선 · 냄새 고정효과', '평가 10건 완전한 참여자만', '사람·냄새별 익숙함 기울기 허용'],
           '06_sensitivity_comparison', '분석 설정별 개인 내 익숙함 계수',
           '점과 선은 추정치와 모형 기반 95% 신뢰구간. 위 네 설정과 마지막 기울기 모형은 10,805건, 완전 평가 모형은 10,420건을 사용했습니다.')
    predictions = pd.read_csv(TABLES / 'main_model_predictions.csv')
    fitted, residual = predictions.conditional_prediction, predictions.conditional_residual
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.1))
    axes[0].hexbin(fitted, residual, gridsize=40, mincnt=1, bins='log', cmap='Blues', linewidths=0)
    axes[0].axhline(0, color=CORAL, linewidth=1)
    axes[0].set(xlabel='조건부 적합값', ylabel='조건부 잔차', title='잔차와 적합값')
    osm, osr = stats.probplot(residual, fit=False)
    axes[1].scatter(osm, osr, s=3, alpha=0.35, color=TEAL, rasterized=True)
    slope, intercept, _ = stats.probplot(residual)[1]
    axes[1].plot([min(osm), max(osm)], [intercept+slope*min(osm), intercept+slope*max(osm)], color=CORAL, linewidth=1)
    axes[1].set(xlabel='정규분포 이론 분위수', ylabel='잔차 분위수', title='잔차 Q–Q 그림')
    diagnostic_bins = predictions.assign(bin=pd.qcut(fitted, 10, duplicates='drop')).groupby('bin', observed=True).agg(
        mean_fitted=('conditional_prediction', 'mean'), residual_mean=('conditional_residual', 'mean'),
        residual_sd=('conditional_residual', 'std'), n=('conditional_residual', 'size'),
    ).reset_index()
    diagnostic_bins['bin'] = diagnostic_bins['bin'].astype(str)
    csv(diagnostic_bins, 'main_model_residual_bins.csv')
    axes[2].plot(diagnostic_bins.mean_fitted, diagnostic_bins.residual_sd, 'o-', color=TEAL)
    axes[2].set(xlabel='적합값 구간별 평균', ylabel='잔차 표준편차', title='적합값에 따른 잔차 크기')
    for ax in axes:
        ax.grid(alpha=0.2)
    export(fig, '07_main_model_diagnostics', '주 혼합효과모형의 잔차 진단',
           '조건부 적합값은 사람·냄새 랜덤효과를 포함합니다. 점수의 상하한과 잔차 분산 차이가 있으며, 그래프를 근거로 모형 가정의 한계를 함께 해석합니다.')


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(ROOT / 'data/processed/analysis.csv')
    descriptives(d)
    model_figures(d)
    csv(pd.DataFrame(MANIFEST), 'figure_manifest.csv')
    print(f'Saved {len(MANIFEST)//2} figures in PNG and SVG format.')


if __name__ == '__main__':
    main()
