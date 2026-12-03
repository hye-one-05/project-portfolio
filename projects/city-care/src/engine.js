// A resident's historical records and recent observations are ordered oldest first.
// Each record is one local calendar day. Use a null activity for an unobserved day.
(function (root) {
  'use strict';

  const MAX_HISTORY_DAYS = 28;
  const MIN_OBSERVED_DAYS = 7;
  const labels = Object.freeze({
    paused: '참여 중지', away: '외출 등록', help: '직접 연락 요청', data_gap: '기기 수신 확인',
    learning: '생활 기준 학습 중', routine: '일상 범위', watch: '추이 관찰', callback: '안부 전화 후보'
  });

  function activityOf(day) {
    return day && Number.isInteger(day.activity) && day.activity >= 0 && day.activity <= 48 ? day.activity : null;
  }

  function median(values) {
    const ordered = values.slice().sort((a, b) => a - b);
    const mid = Math.floor(ordered.length / 2);
    return ordered.length % 2 === 0 ? (ordered[mid - 1] + ordered[mid]) / 2 : ordered[mid];
  }

  function fit(history) {
    const recent = history.slice(-MAX_HISTORY_DAYS);
    // A withdrawal resets the earlier reference period, even if participation resumes.
    const start = recent.map(day => day?.consent === false).lastIndexOf(true) + 1;
    const values = recent.slice(start)
      .filter(day => day && !day.away && day.checkin !== 'help')
      .map(activityOf).filter(value => value !== null);
    if (values.length < MIN_OBSERVED_DAYS) {
      return {usableDays: values.length, baseline: null, threshold: null};
    }
    const baseline = median(values);
    const mad = median(values.map(value => Math.abs(value - baseline)));
    const drop = Math.max(2, baseline * 0.25, 2 * 1.4826 * mad);
    // Negative thresholds intentionally disable an uninformative low-activity signal.
    return {usableDays: values.length, baseline, threshold: Math.floor(baseline - drop)};
  }

  function assess(history = [], recent = []) {
    const today = recent[recent.length - 1] || {};
    const previous = recent[recent.length - 2];
    // Use only reference days before the two-day scoring window.
    const reference = history.concat(recent.slice(0, -2));
    const model = today.consent === false || previous?.consent === false ? fit([]) : fit(reference);
    const current = today.consent === false ? null : activityOf(today);
    const result = (state, reason) => ({state, label: labels[state], reason, ...model, current});

    if (today.consent === false) return result('paused', '참여가 중지되어 오늘의 신호를 사용하지 않습니다.');
    if (today.checkin === 'help') return result('help', '주민이 직접 연락을 요청했습니다. 담당자가 요청을 확인합니다.');
    if (today.away) return result('away', '주민이 외출을 등록해 오늘은 집 안 활동을 비교하지 않습니다.');
    if (current === null) return result('data_gap', '오늘의 활동 집계가 없습니다. 기기 수신 상태를 확인합니다.');
    if (model.baseline === null) return result('learning', `유효 기록 ${model.usableDays}일입니다. 개인 기준을 만들려면 최소 ${MIN_OBSERVED_DAYS}일이 필요합니다.`);
    if (today.checkin === 'ok') return result('routine', '주민이 오늘 안부를 확인했습니다.');

    const low = current <= model.threshold;
    const previousValue = activityOf(previous);
    const previousLow = previous && previous.consent !== false && !previous.away && previous.checkin !== 'help'
      && previousValue !== null && previousValue <= model.threshold;
    if (low && previousLow && today.checkin === 'missed') {
      return result('callback', `이틀 연속 활동 구간이 개인 하한(${model.threshold}개) 이하이고, 오늘 예정된 안부 응답이 없습니다.`);
    }
    if (low) return result('watch', '활동 구간이 개인 하한 이하입니다. 다음 기록과 약속한 안부 응답을 함께 살핍니다.');
    if (today.checkin === 'missed') return result('watch', '오늘 예정된 안부 응답이 없습니다. 활동 기록은 개인 하한보다 높습니다.');
    return result('routine', '오늘 기록에서 안부 전화 후보 조건이 관찰되지 않았습니다.');
  }

  const api = Object.freeze({assess});
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  if (root) root.CityCareAI = api;
})(typeof window !== 'undefined' ? window : undefined);
