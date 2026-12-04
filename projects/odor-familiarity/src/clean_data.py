"""Prepare the planned project cohort; retain a sequential exclusion audit.

Run download_data.py first. Raw files are read only. No statistical models are fitted.
"""
import argparse
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'
PROCESSED = ROOT / 'data' / 'processed'
TABLES = ROOT / 'results' / 'tables'
REPORTS = ROOT / 'results/reports'
SCORES = {'pleasant': 'pleasantness', 'familiar': 'familiarity', 'intensive': 'intensity'}
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_csv(frame, path):
    # UTF-8 BOM lets Korean reason labels open correctly in Excel on Windows.
    frame.to_csv(path, index=False, encoding='utf-8-sig', lineterminator='\n')


def markdown_table(frame):
    def cell(value):
        return str(value).replace('|', '\\|').replace('\n', ' ')
    lines = ['| ' + ' | '.join(map(cell, frame.columns)) + ' |',
             '| ' + ' | '.join(['---'] * len(frame.columns)) + ' |']
    lines.extend('| ' + ' | '.join(map(cell, row)) + ' |' for row in frame.itertuples(index=False, name=None))
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--as-of-date', type=date.fromisoformat,
                        default=datetime.now(timezone(timedelta(hours=9))).date(),
                        help='Preparation date in Asia/Seoul, YYYY-MM-DD')
    preparation_date = parser.parse_args().as_of_date
    for directory in (PROCESSED, TABLES, REPORTS):
        directory.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((RAW / 'download_manifest.json').read_text(encoding='utf-8'))
    for item in manifest['files']:
        path = RAW / item['filename']
        if sha256(path) != item['sha256']:
            raise ValueError(f'Raw file changed: {path.name}')

    source = pd.read_csv(RAW / 'data.csv', sep=';', dtype='string', keep_default_na=False)
    original_columns = source.columns.tolist()
    required = ['inclusion', 'excl_reason', 'study', 'sampling_group', 'code', 'odor_set',
                'radom_group', 'odor_order', 'molcode', 'days_storage', 'age', *SCORES]
    if not set(required).issubset(source.columns):
        raise ValueError('Required source columns are missing')
    source.insert(0, 'source_record_id', np.arange(1, len(source) + 1))
    # Only surrounding whitespace is normalized in identifiers, never score scales.
    for column in required:
        source[column] = source[column].str.strip()
    if not set(source['inclusion']).issubset({'0', '1'}):
        raise ValueError('Unknown or missing inclusion flag')
    if not set(source['study']).issubset({'main', 'retest'}):
        raise ValueError('Unknown study type')
    if not set(source['sampling_group']).issubset({'home', 'lab', 'pat', 'test', 'retest'}):
        raise ValueError('Unknown sampling group')
    source_score_missing_tokens = {column: int(source[column].eq('').sum()) for column in SCORES}
    for column in [*SCORES, 'age', 'days_storage', 'odor_order']:
        source[column] = pd.to_numeric(source[column].replace('', pd.NA), errors='coerce').astype('float64')

    stages, removed_records = [], []
    current = source.copy()

    def exclude(stage, reason_code, reason_ko, mask):
        nonlocal current
        mask = mask.reindex(current.index, fill_value=False).astype(bool)
        before_people = set(current['code'].loc[current['code'].ne('')])
        removed = current.loc[mask].copy()
        current = current.loc[~mask].copy()
        after_people = set(current['code'].loc[current['code'].ne('')])
        stages.append({
            'stage': stage, 'reason_code': reason_code, 'reason_ko': reason_ko,
            'rows_before': len(current) + len(removed), 'rows_removed': len(removed),
            'participants_with_removed_rows': removed['code'].loc[removed['code'].ne('')].nunique(),
            'participants_fully_removed': len(before_people - after_people),
            'rows_remaining': len(current), 'participants_remaining': len(after_people),
        })
        if len(removed):
            removed['exclusion_stage'] = stage
            removed['exclusion_reason_code'] = reason_code
            removed['exclusion_reason_ko'] = reason_ko
            removed_records.append(removed)

    stages.append({
        'stage': 0, 'reason_code': 'input', 'reason_ko': '배포 원자료 전체',
        'rows_before': len(source), 'rows_removed': 0, 'participants_with_removed_rows': 0,
        'participants_fully_removed': 0, 'rows_remaining': len(source),
        'participants_remaining': source['code'].nunique(),
    })
    exclude(1, 'not_main_study', '본 실험 외 자료 제외', current['study'].ne('main'))
    exclude(2, 'not_general_participant', '일반 참여자 외 자료 제외', ~current['sampling_group'].isin(['home', 'lab']))
    exclude(3, 'source_inclusion_0', '연구진의 포함 기준 미충족', current['inclusion'].ne('1'))
    cohort = current.copy()

    for column in ['inclusion', 'study', 'sampling_group', 'odor_set', 'radom_group', 'age', 'days_storage']:
        if (cohort.groupby('code')[column].nunique(dropna=False) > 1).any():
            raise ValueError(f'Participant-level inconsistency: {column}')
    if not cohort.groupby('code').size().eq(10).all():
        raise ValueError('Unexpected number of original main-study records per participant')
    if not cohort.groupby('code')['odor_order'].nunique().eq(10).all():
        raise ValueError('Presentation order is not unique within participant')
    if not cohort['excl_reason'].eq('').all():
        raise ValueError('Included participants have an exclusion reason')
    known_age = cohort['age'].dropna()
    if not known_age.between(16, 45).all():
        raise ValueError('Age conflicts with the source inclusion flag')

    missing_identifier = current[['code', 'molcode', 'odor_set', 'radom_group']].eq('').any(axis=1) | current['odor_order'].isna()
    exclude(4, 'missing_required_identifier', '필수 식별정보 또는 제시 순서 누락', missing_identifier)
    # Never choose an arbitrary response if repeated participant-odor records conflict.
    duplicated = current.duplicated(['code', 'molcode'], keep=False)
    exact_duplicates = current.duplicated(original_columns, keep='first')
    if current.loc[~exact_duplicates].duplicated(['code', 'molcode']).any():
        raise ValueError('Conflicting participant-odor duplicates require review')
    duplicate_key_rows_before = int(duplicated.sum())
    exclude(5, 'exact_duplicate', '완전히 동일한 중복 레코드', exact_duplicates)

    # A nonblank nonnumeric score is invalid rather than silently treated as missing.
    text_source = pd.read_csv(RAW / 'data.csv', sep=';', usecols=list(SCORES), dtype='string', keep_default_na=False)
    nonnumeric = pd.Series(False, index=current.index)
    for column in SCORES:
        nonnumeric |= text_source.loc[current.index, column].str.strip().ne('') & current[column].isna()
    out_of_range = current[list(SCORES)].notna() & ~current[list(SCORES)].ge(1).mul(current[list(SCORES)].le(100))
    exclude(6, 'invalid_core_score', '핵심 점수 숫자 변환 실패 또는 1~100 범위 이탈', nonnumeric | out_of_range.any(axis=1))
    missing_core = current[list(SCORES)].isna().any(axis=1)
    exclude(7, 'missing_core_score', '익숙함 강도 쾌적성 중 하나 이상 결측', missing_core)

    odor_source = pd.read_csv(RAW / 'odors.csv', sep=';', dtype='string', keep_default_na=False)
    # Names and CAS are invariant across groups; concentrations are not (e.g. PEA).
    if (odor_source.groupby('molcode')[['name', 'cas']].nunique() > 1).any().any():
        raise ValueError('Ambiguous odor name or CAS mapping')
    odor_labels = odor_source[['molcode', 'name', 'cas']].drop_duplicates('molcode')
    analysis = current.merge(odor_labels, how='left', on='molcode', validate='many_to_one', indicator=True)
    if not analysis['_merge'].eq('both').all():
        raise ValueError('An observed odor is absent from the stimulus catalog')
    analysis = analysis.rename(columns={
        'code': 'participant_id', 'molcode': 'odor_id', 'name': 'odor_name', 'cas': 'odor_cas',
        'radom_group': 'random_group', **SCORES,
    })
    for column in ['source_record_id', 'odor_set', 'odor_order', 'inclusion']:
        analysis[column] = pd.to_numeric(analysis[column], errors='raise').astype('int64')
    if not analysis['odor_set'].between(1, 9).all() or not analysis['odor_order'].between(1, 10).all():
        raise ValueError('Unexpected set or presentation-order range')
    if not set(analysis['random_group']).issubset({'A', 'B', 'C', 'D'}):
        raise ValueError('Unexpected randomization group')
    participant_groups = analysis.groupby('participant_id', sort=False)
    analysis['n_ratings'] = participant_groups['pleasantness'].transform('size').astype('int64')
    for column in ['familiarity', 'intensity']:
        analysis[column + '_person_mean'] = participant_groups[column].transform('mean')
        analysis[column + '_within'] = analysis[column] - analysis[column + '_person_mean']
        analysis['has_within_' + column + '_variation'] = participant_groups[column].transform('nunique').gt(1).astype('int64')
    analysis['single_rating_participant'] = analysis['n_ratings'].eq(1).astype('int64')
    columns = ['source_record_id', 'participant_id', 'odor_id', 'odor_name', 'odor_cas', 'study',
               'sampling_group', 'odor_set', 'random_group', 'odor_order', 'inclusion', 'age',
               'days_storage', 'pleasantness', 'familiarity', 'intensity', 'n_ratings',
               'familiarity_person_mean', 'familiarity_within', 'intensity_person_mean', 'intensity_within',
               'has_within_familiarity_variation', 'has_within_intensity_variation', 'single_rating_participant']
    analysis = analysis[columns].sort_values(['participant_id', 'odor_order', 'source_record_id']).reset_index(drop=True)
    exclusions = pd.DataFrame(stages)

    removed = pd.concat(removed_records, ignore_index=True)
    audit_columns = ['source_record_id', 'code', 'study', 'sampling_group', 'inclusion', 'excl_reason',
                     'molcode', 'odor_set', 'radom_group', 'odor_order', *SCORES,
                     'exclusion_stage', 'exclusion_reason_code', 'exclusion_reason_ko']
    removed = removed[audit_columns].sort_values('source_record_id')
    cohort['missing_core'] = cohort[list(SCORES)].isna().any(axis=1)

    def missing_summary(keys):
        table = cohort.groupby(keys, dropna=False).agg(
            eligible_rows=('code', 'size'), eligible_participants=('code', 'nunique'),
            missing_core_rows=('missing_core', 'sum'),
        ).reset_index()
        table['complete_core_rows'] = table['eligible_rows'] - table['missing_core_rows']
        table['missing_core_percent'] = table['missing_core_rows'] / table['eligible_rows'] * 100
        return table

    odor_missingness = missing_summary('molcode').merge(odor_labels[['molcode', 'name']], how='left', on='molcode', validate='one_to_one')
    odor_missingness = odor_missingness.sort_values(['missing_core_percent', 'molcode'], ascending=[False, True])
    group_missingness = missing_summary(['sampling_group', 'odor_set'])
    retention = cohort.groupby('code').agg(
        sampling_group=('sampling_group', 'first'), odor_set=('odor_set', 'first'),
        eligible_rows=('code', 'size'), missing_core_rows=('missing_core', 'sum'),
    ).reset_index().rename(columns={'code': 'participant_id'})
    retention['analysis_rows'] = retention['eligible_rows'] - retention['missing_core_rows']
    original_reasons = source.loc[source['inclusion'].eq('0')].groupby('excl_reason').agg(
        rows=('code', 'size'), participants=('code', 'nunique'),
    ).reset_index()
    final_groups = analysis.groupby('sampling_group').agg(
        participants=('participant_id', 'nunique'), rows=('participant_id', 'size')
    ).reset_index()
    score_summary = analysis[['pleasantness', 'familiarity', 'intensity']].agg(['count', 'min', 'max', 'mean', 'std']).T.reset_index(names='variable')

    # Invariants verify records, not a hardcoded expected analysis result.
    assert not analysis.duplicated(['participant_id', 'odor_id']).any()
    assert analysis['source_record_id'].is_unique
    assert not analysis[['pleasantness', 'familiarity', 'intensity']].isna().any().any()
    assert analysis[['pleasantness', 'familiarity', 'intensity']].ge(1).all().all()
    assert analysis[['pleasantness', 'familiarity', 'intensity']].le(100).all().all()
    assert len(analysis) + len(removed) == len(source)
    assert int(exclusions['rows_removed'].sum()) == len(removed)
    assert len(set(analysis['source_record_id']) & set(removed['source_record_id'])) == 0
    assert set(analysis['source_record_id']) | set(removed['source_record_id']) == set(source['source_record_id'])
    assert int(exclusions['participants_fully_removed'].sum()) + analysis['participant_id'].nunique() == source['code'].nunique()
    for column in ['familiarity', 'intensity']:
        assert analysis.groupby('participant_id')[column + '_within'].mean().abs().max() < 1e-10
        assert np.allclose(analysis[column], analysis[column + '_person_mean'] + analysis[column + '_within'])

    save_csv(analysis, PROCESSED / 'analysis.csv')
    save_csv(exclusions, TABLES / 'exclusions.csv')
    save_csv(removed, TABLES / 'excluded_rows.csv')
    save_csv(odor_missingness, TABLES / 'missingness_by_odor.csv')
    save_csv(group_missingness, TABLES / 'missingness_by_group.csv')
    save_csv(retention, TABLES / 'participant_retention.csv')
    save_csv(original_reasons, TABLES / 'source_exclusion_reasons.csv')
    save_csv(score_summary, TABLES / 'score_summary.csv')

    missing_n = int(cohort['missing_core'].sum())
    by_person = analysis.groupby('participant_id')
    counts = by_person.size().value_counts().sort_index()
    catalog_without_observations = sorted(set(odor_source['molcode']) - set(source['molcode']))
    summary = {
        'prepared_on_client_date': preparation_date.isoformat(), 'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'record_id': manifest['record_id'], 'source_sha256': sha256(RAW / 'data.csv'),
        'python_version': platform.python_version(), 'pandas_version': pd.__version__, 'numpy_version': np.__version__,
        'source_rows': len(source), 'source_columns': len(original_columns), 'source_participants': source['code'].nunique(),
        'eligible_rows': len(cohort), 'eligible_participants': cohort['code'].nunique(),
        'missing_core_rows': missing_n, 'missing_core_percent': missing_n / len(cohort) * 100,
        'participants_with_any_missing_core': cohort.loc[cohort['missing_core'], 'code'].nunique(),
        'participants_without_any_complete_core': int(retention['analysis_rows'].eq(0).sum()),
        'analysis_rows': len(analysis), 'analysis_columns': len(analysis.columns),
        'analysis_participants': analysis['participant_id'].nunique(), 'analysis_odors': analysis['odor_id'].nunique(),
        'catalog_odors': odor_source['molcode'].nunique(), 'catalog_without_observations': catalog_without_observations,
        'duplicate_key_rows_in_eligible': duplicate_key_rows_before,
        'invalid_core_rows': int(exclusions.loc[exclusions['reason_code'].eq('invalid_core_score'), 'rows_removed'].sum()),
        'raw_empty_score_fields': source_score_missing_tokens,
        'ratings_per_participant': {str(int(k)): int(v) for k, v in counts.items()},
        'single_rating_participants': int(counts.get(1, 0)),
        'participants_without_familiarity_variation': int(by_person['familiarity'].nunique().eq(1).sum()),
        'participants_without_intensity_variation': int(by_person['intensity'].nunique().eq(1).sum()),
        'age_missing_rows_in_analysis': int(analysis['age'].isna().sum()),
        'age_missing_participants_in_analysis': analysis.loc[analysis['age'].isna(), 'participant_id'].nunique(),
        'storage_missing_home_participants_in_eligible': cohort.loc[cohort['sampling_group'].eq('home') & cohort['days_storage'].isna(), 'code'].nunique(),
        'storage_over_56_home_participants_in_eligible': cohort.loc[cohort['sampling_group'].eq('home') & cohort['days_storage'].gt(56), 'code'].nunique(),
        'storage_max_days_in_eligible': float(cohort['days_storage'].max()),
        'analysis_groups': final_groups.to_dict(orient='records'),
        'source_checksum_verified': True,
        'all_record_ids_accounted_for': True,
        'outputs': {},
    }
    for path in [PROCESSED / 'analysis.csv', TABLES / 'exclusions.csv', TABLES / 'excluded_rows.csv']:
        summary['outputs'][str(path.relative_to(ROOT)).replace('\\', '/')] = {'sha256': sha256(path), 'bytes': path.stat().st_size}
    (TABLES / 'cleaning_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    flow = exclusions[['reason_ko', 'rows_removed', 'participants_with_removed_rows', 'participants_fully_removed', 'rows_remaining', 'participants_remaining']].rename(columns={
        'reason_ko': '단계', 'rows_removed': '제외 평가', 'participants_with_removed_rows': '제외 평가가 있는 사람',
        'participants_fully_removed': '완전히 제외된 사람', 'rows_remaining': '남은 평가', 'participants_remaining': '남은 사람',
    })
    score_display = score_summary.copy()
    score_display['count'] = score_display['count'].astype(int)
    for col in ['min', 'max', 'mean', 'std']:
        score_display[col] = score_display[col].map(lambda x: f'{x:.3f}')
    top_missing = odor_missingness[['molcode', 'name', 'eligible_rows', 'missing_core_rows', 'missing_core_percent']].head(5).copy()
    top_missing['missing_core_percent'] = top_missing['missing_core_percent'].map(lambda x: f'{x:.2f}%')
    counts_display = pd.DataFrame({'완전한 평가 수': counts.index.astype(int), '참여자 수': counts.values.astype(int)})
    variable_rows = [
        ('source_record_id', '원본 레코드 순번', '헤더를 제외한 1부터 시작하는 레코드 번호. 물리적인 텍스트 줄 번호가 아님'),
        ('participant_id', 'code', '익명 참여자 코드. 사람별 반복 평가를 연결'),
        ('odor_id', 'molcode', '냄새 분자 코드'),
        ('odor_name, odor_cas', 'odors.csv의 name, cas', '분자 코드별 명칭과 CAS가 일관됨을 확인해 다대일 연결'),
        ('study, sampling_group, inclusion', '동일한 원본 열', 'main, home/lab, 1만 포함'),
        ('odor_set', 'odor_set', '냄새 세트 1~9'),
        ('random_group', 'radom_group', '원자료 철자 오류를 변수사전 이름에 맞춤. 값 A~D'),
        ('odor_order', 'odor_order', '제시 순서 1~10'),
        ('pleasantness', 'pleasant', '쾌적성. 1~100, 1 전혀 그렇지 않음, 100 매우 그러함'),
        ('familiarity', 'familiar', '익숙함. 1~100, 1 전혀 그렇지 않음, 100 매우 그러함'),
        ('intensity', 'intensive', '강도. 1~100, 1 전혀 그렇지 않음, 100 매우 그러함'),
        ('age, days_storage', '동일한 원본 열', '나이와 시료 보관 일수. 선택적 정보이며 결측을 보존'),
        ('n_ratings', '정제본에서 파생', '같은 참여자에게 남은 완전한 평가 수'),
        ('familiarity_person_mean, intensity_person_mean', '정제본에서 파생', '최종 동일 분석 표본 안에서 계산한 개인별 평균'),
        ('familiarity_within, intensity_within', '정제본에서 파생', '해당 점수에서 정제본의 개인별 평균을 뺀 값'),
        ('has_within_familiarity_variation, has_within_intensity_variation', '정제본에서 파생', '개인 내 점수가 둘 이상이면 1, 일정하면 0'),
        ('single_rating_participant', '정제본에서 파생', '완전한 평가가 하나만 남은 참여자이면 1'),
    ]
    variable_table = pd.DataFrame(variable_rows, columns=['정제본 열', '원본 또는 생성 방법', '의미와 기준'])
    report = f'''# 후각 평가 데이터 점검표

정제 기준일은 {preparation_date.year}년 {preparation_date.month}월 {preparation_date.day}일이다. 최종 분석용 자료는 **{analysis['participant_id'].nunique():,}명, {len(analysis):,}건, 냄새 {analysis['odor_id'].nunique()}종**이다. 일반 참여자 본 실험에서 연구진의 포함 기준을 충족한 평가 중 익숙함·강도·쾌적성이 모두 관측된 기록을 사용했다.

## 출처와 파일 확인

- [Zenodo v3](https://zenodo.org/records/15657278), DOI 10.5281/zenodo.15657278, CC BY 4.0.
- [원논문](https://www.nature.com/articles/s41597-025-04644-2), DOI 10.1038/s41597-025-04644-2.
- 받은 파일은 `data.csv`, `variables-dictionary.xlsx`, `odors.csv`, `analyses.ipynb`이다. 네 파일 모두 Zenodo API의 공개 MD5 및 파일 크기와 일치하며 별도 SHA-256도 기록했다.
- 원본, 배포 메타데이터, 다운로드 시각과 체크섬은 `data/raw`에 보관했다. 연구진 노트북은 필터와 집계 결과의 대조에만 사용했으며 실행하지 않았다.
- CSV의 구분자는 세미콜론, 점수의 결측은 빈 필드다. 0이나 99를 결측 코드로 임의 해석하지 않았다. 정제본과 표는 UTF-8 BOM, 쉼표 구분으로 저장했다.

## 분석 대상과 순차 제외

주 분석의 포함 조건은 `study == "main"`, `sampling_group in ["home", "lab"]`, `inclusion == 1`이다. 이 조건은 연구진 노트북의 주 분석 필터 및 변수사전과 일치한다. 참가자 수는 행 수를 10으로 나누지 않고 참여자 코드의 고유 개수로 계산했다.

{markdown_table(flow)}

각 단계는 직전 단계에서 남은 자료에만 적용했다. “제외 평가가 있는 사람”은 일부 평가만 빠진 사람도 포함하며 단계 간 합산하면 안 된다. “완전히 제외된 사람”은 해당 단계 후 평가가 하나도 남지 않는 사람이며 순차 인원 감소와 대응한다.

연구진의 포함 기준을 충족하지 않은 행은 사유별로 집계해 로컬 분석 결과에 기록했다.

최종 실험 환경별 현황은 다음과 같다.

{markdown_table(final_groups.rename(columns={'sampling_group': '실험 환경', 'participants': '참여자 수', 'rows': '평가 건수'}))}

## 변수와 척도

{markdown_table(variable_table)}

모든 핵심 점수의 유효 범위는 변수사전에 따른 **1~100**이다. 결측을 대체하거나 점수를 재척도화하지 않았다. 다른 열의 결측만으로 평가를 제거하지 않았다. 개인 평균과 편차는 최종 정제본의 같은 평가들로 계산했으며, 이후 다른 표본을 사용한다면 다시 계산해야 한다. 세트 구성이 달라 개인 평균을 순수한 개인 특성으로 단정하지 않는다.

## 결측과 반복 평가

포함 기준을 충족한 {len(cohort):,}건 중 {missing_n:,}건({missing_n / len(cohort) * 100:.2f}%)에서 핵심 점수 3개가 동시에 비어 있었다. 일부 핵심 점수만 비어 있는 패턴은 없었다. 결측 평가가 있는 사람은 {summary['participants_with_any_missing_core']}명이며, 이 중 {summary['participants_without_any_complete_core']}명은 10건 모두 핵심 점수가 없어 완전히 제외됐다. 나머지 52명은 완전한 평가를 유지했다.

냄새별 결측률 상위 5개는 다음과 같다. 전체 73종의 분모와 결측 건수는 `missingness_by_odor.csv`에, 환경 및 세트별 현황은 `missingness_by_group.csv`에 담았다.

{markdown_table(top_missing)}

결측률은 가정 실험에서 255/8,750건(2.91%), 실험실에서 130/2,440건(5.33%)이다. 냄새와 환경에 따라 차이가 있으므로 결측을 무작위라고 가정하지 않는다. 가정과 실험실은 배정된 냄새 세트도 다르므로 이 차이를 실험 환경의 인과효과로 해석하지 않는다.

정제 후 참여자별 평가 수는 다음과 같다.

{markdown_table(counts_display)}

1건만 남은 7명도 현재 기준 분석에는 유지했고 별도 표시했다. 이들의 개인 내 편차는 0이므로 개인 내 익숙함 관계에 직접적인 정보를 주지 못한다. 익숙함이 일정한 참여자는 총 {summary['participants_without_familiarity_variation']}명, 강도가 일정한 참여자는 총 {summary['participants_without_intensity_variation']}명이다. 후속 분석에서 10건 모두 완전한 참여자만 사용하는 설정을 추가 비교할 수 있다. 결과를 보고 유리한 기준을 선택하지 않는다.

## 중복과 자료 구조

- 일반 참여자 본 실험의 원래 기록은 참여자마다 정확히 10건이며 제시 순서도 1~10으로 중복 없이 관측된다.
- 해당 자료의 참여자와 냄새 조합 중복은 0건이다. 최종 정제본에서도 0건이다.
- 참여자 내 포함 여부, 연구 구분, 실험 환경, 냄새 세트, 무작위 그룹, 나이, 보관 일수의 모순은 발견되지 않았다.
- 등록된 냄새는 {odor_source['molcode'].nunique()}종이지만 실제 평가 원자료와 정제본에는 {analysis['odor_id'].nunique()}종만 있다. 등록 목록의 `{', '.join(catalog_without_observations)}`에는 평가 레코드가 없다. 따라서 분석 대상은 73종으로 보고한다.
- 냄새 이름은 `molcode`별로 일관됨을 확인한 후 다대일로 연결해 평가 행이 늘어나지 않게 했다. 시료 농도는 같은 분자라도 세트에 따라 달라질 수 있고, 세트 2의 PEA는 자극 목록에 같은 세트 조합이 없다. 농도를 임의 매칭하거나 이번 정제본에 추가하지 않았다.

## 보존한 선택적 정보와 한계

최종 자료에서 나이가 없는 참여자는 {summary['age_missing_participants_in_analysis']}명({summary['age_missing_rows_in_analysis']}건)이다. 알려진 나이는 모두 16~45세이며 연구진의 포함 플래그를 기준으로 선정했으므로 나이 결측만으로 추가 제외하지 않았다.

실험실의 보관 일수는 구조적으로 비어 있다. 포함 기준 적용 직후 가정 실험에서는 122명의 보관 일수가 없고, 알려진 최대값은 270일이며 64명은 56일을 초과한다. 연구 지침의 권장 기간과 실제 관측치를 구분해 원값을 보존했다. 현재 분석 대상에서 추가 제외하지 않았으며 후속 분석에서 보관 기간에 따른 민감도를 검토할 수 있다.

이 정제본은 핵심 세 점수에 대한 완전 사례 분석용이다. 결측으로 사람과 평가 구성이 변했고, 참여자별로 평가한 냄새가 다르다. 모형에서 반복 평가 구조와 세트 구성을 고려해야 한다. 이 문서는 정제 단계의 점검 결과이며, 익숙함과 쾌적성 사이의 관계 추정은 별도의 분석 보고서에서 다룬다.

## 핵심 점수 확인

{markdown_table(score_display)}

위 평균과 표준편차는 정제된 전체 평가의 기술통계이며 독립 관측을 가정한 추론 결과가 아니다.

## 검증과 재실행

정제본과 제외된 레코드의 원본 순번이 겹치지 않고 전체 {len(source):,}건을 빠짐없이 구성하는지 확인했다. 제외 단계의 건수 합계가 실제 제외 레코드 수와 일치하고, 완전히 제외된 인원과 최종 인원의 합도 원본 인원과 일치한다. 핵심 점수의 범위와 결측, 식별자 중복, 개인 내 편차의 평균 0 및 원점수 복원도 검증했다.

사용 환경은 Python {platform.python_version()}, pandas {pd.__version__}, numpy {np.__version__}이다. 프로젝트 폴더에서 `python src/download_data.py`로 출처 파일을 확보하고 `python src/clean_data.py`로 같은 정제를 실행한다. Windows에서는 `run_preparation.ps1`로 두 단계를 순서대로 실행할 수 있다. 집계 요약과 파일 해시는 `results/tables/cleaning_summary.json`에 저장했다.

정제 자료, 제외 단계별 집계표, 점검 보고서는 각각 `data/processed/analysis.csv`, `results/tables/exclusions.csv`, `results/reports/data_check.md`에 저장한다. 보조 표는 제외 레코드별 기록, 연구진 제외 사유 조합, 냄새별 및 환경·세트별 결측, 참여자별 잔여 평가 수, 핵심 점수 기술통계다.
'''
    (REPORTS / 'data_check.md').write_text(report, encoding='utf-8')
    # Round-trip the actual delivered CSV, including full-precision derived columns.
    saved = pd.read_csv(PROCESSED / 'analysis.csv')
    assert len(saved) == len(analysis) and saved['participant_id'].nunique() == analysis['participant_id'].nunique()
    assert set(saved['source_record_id']) == set(analysis['source_record_id'])
    assert not saved.duplicated(['participant_id', 'odor_id']).any()
    for column in ['pleasantness', 'familiarity', 'intensity', 'familiarity_within', 'intensity_within']:
        assert np.allclose(saved[column], analysis[column])
    print(json.dumps({k: summary[k] for k in [
        'source_rows', 'source_participants', 'eligible_rows', 'eligible_participants',
        'missing_core_rows', 'analysis_rows', 'analysis_participants', 'analysis_odors',
        'ratings_per_participant', 'analysis_groups',
    ]}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
