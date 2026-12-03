'use strict';

// Run "node evaluate.cjs" from any directory. No package installation or network access.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const {assess} = require('./engine.js');

const seed = 20261201;
const householdsPerGroup = 180;
const profiles = [
  {id: 'quiet', label: '평소 활동 구간이 적은 집', center: 8},
  {id: 'middle', label: '중간 집', center: 18},
  {id: 'active', label: '평소 활동 구간이 많은 집', center: 31}
];
function seededRandom(initial) {
  let state = initial;
  return () => {
    state = (state + 0x6D2B79F5) >>> 0;
    let x = Math.imul(state ^ (state >>> 15), 1 | state);
    x ^= x + Math.imul(x ^ (x >>> 7), 61 | x);
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
  };
}
const random = seededRandom(seed);
function normal() {
  return Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
}
const clip = value => Math.max(0, Math.min(48, Math.round(value)));
const day = (activity, checkin = 'none', extras = {}) => ({activity, checkin, ...extras});

// Freeze the reference history before generating either evaluation window.
// Paired arms share environmental noise and data availability. The desired contact
// is specified by the simulator independently of the scoring function.
function pairedEpisodes(profile) {
  const center = profile.center * (0.83 + random() * 0.34);
  const spread = 1 + center * (0.06 + random() * 0.07);
  const history = Array.from({length: 21}, (_, i) => {
    const rhythm = 1.4 * Math.cos(i * 2 * Math.PI / 7);
    const value = clip(center + spread * normal() + rhythm);
    return day(random() < 0.06 ? null : value, 'none', {away: random() < 0.08});
  });
  const shortSetup = random() < 0.04;
  const reference = shortSetup ? history.slice(-6) : history;
  const backgroundDip = random() < 0.20 ? 0.55 + random() * 0.30 : 1;
  const needMultiplier = 0.38 + random() * 0.59;
  const onset = random() < 0.18 ? 1 : 0;
  const pairNoise = [normal() * spread, normal() * spread];
  const gaps = [random() < 0.045, random() < 0.045];
  const awayYesterday = random() < 0.07;
  const scheduled = random() < 0.92;
  const reply = random();
  return [false, true].map(need => {
    const rows = pairNoise.map((noise, i) => {
      const impact = need && i >= onset ? needMultiplier : 1;
      const activity = gaps[i] ? null : clip(center * backgroundDip * impact + noise);
      const missedProbability = need ? 0.78 : backgroundDip < 1 ? 0.50 : 0.25;
      const checkin = i === 0 || !scheduled ? 'none' : reply < missedProbability ? 'missed' : 'ok';
      return day(activity, checkin, {away: i === 0 && awayYesterday});
    });
    return {need, reference, rows, profile: profile.id};
  });
}

function regressionChecks() {
  const reference = Array.from({length: 14}, (_, i) => day([19, 20, 21][i % 3]));
  const twoLow = [day(5), day(4, 'missed')];
  const tests = [
    ['이틀 연속 감소 및 미응답', reference, twoLow, 'callback'],
    ['한 번의 감소', reference, [day(20), day(4, 'missed')], 'watch'],
    ['직접 확인한 날', reference, [day(5), day(4, 'ok')], 'routine'],
    ['안부 약속 없는 날', reference, [day(5), day(4)], 'watch'],
    ['평소 범위', reference, [day(20), day(20)], 'routine'],
    ['기기 누락', reference, [day(5), day(null, 'missed')], 'data_gap'],
    ['실측 0회', reference, [day(0), day(0, 'missed')], 'callback'],
    ['어제 기기 누락', reference, [day(null), day(4, 'missed')], 'watch'],
    ['어제 외출', reference, [day(4, 'none', {away: true}), day(4, 'missed')], 'watch'],
    ['오늘 외출', reference, [day(4), day(null, 'missed', {away: true})], 'away'],
    ['기록 없어도 직접 연락 요청', [], [day(null, 'help', {away: true})], 'help'],
    ['참여 중지 우선', reference, [day(4, 'help', {consent: false})], 'paused'],
    ['재참여 다음날 기준 초기화', reference, [day(4, 'none', {consent: false}), day(4, 'missed')], 'learning'],
    ['참여 중지 이전 학습 데이터 제외', reference.concat(day(4, 'none', {consent: false}), day(4)), twoLow, 'learning'],
    ['유효일 6일', reference.slice(0, 6), twoLow, 'learning'],
    ['유효일 7일', reference.slice(0, 7), twoLow, 'callback'],
    ['센서 범위 밖 활동 구간', reference, [day(53)], 'data_gap'],
    ['어제와 오늘 사이 관측 간격', reference, [day(4), day(null), day(4, 'missed')], 'watch'],
    ['과거 0회 기준에서 반복 감소 추론 방지', Array.from({length: 10}, () => day(0)), [day(0), day(0, 'missed')], 'watch']
  ];
  const context = {window: {}};
  vm.runInNewContext(fs.readFileSync(path.join(__dirname, 'engine.js'), 'utf8'), context);
  for (const [name, h, r, wanted] of tests) {
    const result = assess(h, r);
    assert.equal(result.state, wanted, name);
    assert.equal(JSON.stringify(context.window.CityCareAI.assess(h, r)), JSON.stringify(result), name + ' 브라우저 결과');
    if (wanted === 'paused') assert.equal(result.current, null, name);
  }
  return tests.map(([name]) => name);
}

function fixedRule(rows, cutoff) {
  const [yesterday, today] = rows;
  return today.checkin === 'missed' && [yesterday, today].every(d =>
    d.consent !== false && !d.away && Number.isInteger(d.activity) && d.activity <= cutoff);
}

function summarize(episodes, choose) {
  let tp = 0, fp = 0, fn = 0, tn = 0;
  for (const e of episodes) {
    const chosen = choose(e);
    if (e.need) {
      if (chosen) tp++; else fn++;
    } else {
      if (chosen) fp++; else tn++;
    }
  }
  const rate = (a, b) => b ? Number((a / b).toFixed(4)) : null;
  return {episodes: episodes.length, tp, fp, fn, tn, flagged: tp + fp,
    recall: rate(tp, tp + fn), precision: rate(tp, tp + fp), falsePositiveRate: rate(fp, fp + tn)};
}

const checks = regressionChecks();
const episodes = profiles.flatMap(profile => Array.from({length: householdsPerGroup}, () => pairedEpisodes(profile)).flat());
const personal = e => assess(e.reference, e.rows).state === 'callback';
const fixed = cutoff => e => fixedRule(e.rows, cutoff);
const compare = items => ({personalized: summarize(items, personal), fixed8: summarize(items, fixed(8))});
const report = {
  seed, householdsPerGroup, historyDays: 21, possibleActivitySlots: 48,
  label: '합성 모형에서 안부 연락이 필요한 것으로 설정한 가구-시나리오',
  unit: '동일한 가상 가구의 두 상황을 각각 한 건으로 계산',
  overall: compare(episodes),
  byGroup: profiles.map(profile => ({group: profile.id, label: profile.label,
    ...compare(episodes.filter(e => e.profile === profile.id))})),
  fixedThresholdSensitivity: [6, 8, 10, 12, 16].map(cutoff => ({cutoff, ...summarize(episodes, fixed(cutoff))})),
  regression: {count: checks.length, cases: checks}
};
const serialized = JSON.stringify(report, null, 2) + '\n';
const target = path.join(__dirname, 'evaluation.json');
if (process.argv.includes('--check')) {
  assert.equal(fs.readFileSync(target, 'utf8'), serialized, '기록된 결과와 재계산 값이 일치해야 합니다.');
} else {
  fs.writeFileSync(target, serialized, 'utf8');
}
console.log(JSON.stringify({regression: checks.length, overall: report.overall, byGroup: report.byGroup}, null, 2));
