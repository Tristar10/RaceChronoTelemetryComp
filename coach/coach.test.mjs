// node --test coach/
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import './coach.js';

const dir = new URL('../untitled folder/', import.meta.url);
const read = f => fs.readFileSync(new URL(f, dir), 'utf8');
const load = (...files) => files.flatMap(f => Coach.parseCsv(read(f), f).runs);
const march = () => load('haizhou_l1.csv', 'haizhou_l2.csv', 'haizhou_l3.csv', 'haizhou_l4.csv');

test('lap time comes from the timed rows, not the lead-in', () => {
  assert.deepEqual(march().map(r => +r.time.toFixed(3)), [43.905, 43.727, 44.128, 42.613]);
});

test('runs group by course, not by file', () => {
  const g = Coach.groupCourses([...march(), ...load('hermann.csv', 'trevor.csv')]);
  assert.deepEqual(g.map(x => x.length), [4, 2]);
});

test('GPS holes are found and never rated or used as a best', () => {
  const runs = march(), hole = runs[1];
  assert.equal(hole.gaps.length, 1);
  assert.equal(runs.filter(r => r.gaps.length).length, 1);
  const a = Coach.analyze(runs, hole.id);
  assert.ok(a.sections.some(s => s.me === null));
  for (const s of Coach.analyze(runs, runs[3].id).sections) if (s.n >= 7) assert.notEqual(s.bestRun, hole.id);
});

test('section times add up to the run time, and the ideal is never slower than the fastest run', () => {
  const runs = march();
  for (const r of runs.filter(r => !r.gaps.length)) {
    const a = Coach.analyze(runs, r.id);
    assert.ok(Math.abs(a.sections.reduce((t, s) => t + s.me.time, 0) - r.time) < 1e-6);
    assert.ok(a.ideal <= a.fastest.time + 1e-9);
  }
});

test('a first run gets a plan but no score', () => {
  const [r] = march(), a = Coach.analyze([r], r.id);
  assert.equal(a.score, null);
  assert.ok(a.plan.length > 0);
  assert.ok(Coach.advice(a.plan[0], a).title);
});

test('every plan item turns into words with no missing numbers', () => {
  const sets = [march(), load('session_20260328_091447_charlotte_solo_nats_lap1_v3.csv', 'session_20260328_094553_charlotte_solo_nats_lap2_v3.csv', 'session_20260328_101619_charlotte_solo_nats_lap3_v3.csv')];
  for (const runs of sets) for (const r of runs) {
    const a = Coach.analyze(runs, r.id);
    for (const p of a.plan) { const w = Coach.advice(p, a); assert.doesNotMatch(Object.values(w).join(' '), /NaN|undefined|null|Infinity/); }
  }
});

test('1 Hz phone GPS is refused', () => {
  const runs = load('0412Jiawei.csv', 'david0412.csv');
  assert.equal(Coach.analyze(runs, runs[0].id), null);
});

test('packing a run keeps it', () => {
  const [r] = march(), back = Coach.unpack(JSON.parse(JSON.stringify(Coach.pack(r))));
  for (const k of ['lat', 'v', 'ax']) for (let i = 0; i < r.ch[k].length; i += 50) assert.ok(Math.abs(r.ch[k][i] - back.ch[k][i]) < 1e-3);
  assert.ok(JSON.stringify(Coach.pack(r)).length < 40000);
});

test('CAN columns are recognised, shifted onto GPS time, and dead ones dropped', () => {
  const lines = read('haizhou_l4.csv').split(/\r?\n/), h = lines.findIndex(l => l.startsWith('timestamp,'));
  const v = lines.slice(h + 3).map(l => +l.split(',').at(-1) || 0), lead = 12;   // rows, about a quarter second
  const out = lines.map((l, i) => {
    if (i < h || !l) return l;
    if (i === h) return l + ',speed,accelerator_pos,brake_pressure,steering_angle,gear_oil_pressure';
    if (i === h + 1) return l + ',km/h,%,kPa,deg,kPa';
    if (i === h + 2) return l + ',200: can,200: can,200: can,200: can,200: can';
    const k = i - h - 3, now = v[Math.min(v.length - 1, k + lead)];
    return `${l},${now * 3.6},${now * 4},${1000 - now * 20},${Math.sin(k / 50) * 90},0`;
  });
  const { runs: [r], used } = Coach.parseCsv(out.join('\n'));
  assert.ok(used.thr && used.brk && used.steer);
  assert.ok(r.canLag > 0.1 && r.canLag < 0.5, String(r.canLag));
  assert.ok(!r.ch.oil);
  assert.ok(Coach.analyze([r], r.id).sections[1].me.steer > 0);
});
