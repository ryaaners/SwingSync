import test from 'node:test';
import assert from 'node:assert/strict';
import { createPlaybackClock, createPlaybackTimeline, isCurrentPlaybackSource, navigateFrame } from './playbackTimeline.ts';
import { applyResearchPreview, confirmResearchReview, fromAnalysis, markFrame, receiveAnalysis } from './manualEvents.ts';

test('VFR cursor holds the frame throughout its actual presentation interval', () => {
  const timeline = createPlaybackTimeline([0, 0.04, 0.3, 0.31, 1.1], 5);
  assert.ok(timeline);
  for (const [seconds, frame] of [[0, 0], [0.039999, 0], [0.04, 1], [0.29, 1], [0.3, 2], [0.309999, 2], [0.31, 3], [1.09999, 3], [1.1, 4]]) {
    assert.equal(timeline.frameAt(seconds), frame, `${seconds} seconds`);
  }
});
test('endpoint clamps are explicit; invalid browser clocks cannot select a frame', () => {
  const timeline = createPlaybackTimeline([0, 0.7, 2], 3);
  assert.equal(timeline.frameAt(-100), 0);
  assert.equal(timeline.frameAt(300), 2);
  for (const clock of [NaN, Infinity, -Infinity, null, undefined, '0.7']) assert.equal(timeline.frameAt(clock), null);
  assert.equal(createPlaybackTimeline([0], 1).frameAt(20), 0);
});
test('only complete, strictly increasing relative PTS can be admitted', () => {
  for (const timestamps of [[], [5, 5.04], [0, 0], [0, -0.1], [0, 0.2, 0.1], [0, NaN], [0, Infinity], [0, '0.1'], [0, null], null, {}]) {
    assert.equal(createPlaybackTimeline(timestamps, Array.isArray(timestamps) ? timestamps.length : 2), null);
  }
  for (const count of [0, -1, 1.5, NaN, Infinity, 3]) assert.equal(createPlaybackTimeline([0, 0.1], count), null);
});
test('relative clock retains a nonzero native origin without interpreting it as browser time', () => {
  const native = [5, 5.04, 5.3];
  const timeline = createPlaybackTimeline(native.map(value => value - native[0]), 3);
  assert.equal(timeline.frameAt(0.25), 1);
  assert.equal(createPlaybackTimeline(native, 3), null);
});
test('admission owns its immutable timestamp copy', () => {
  const supplied = [0, 0.25, 1];
  const timeline = createPlaybackTimeline(supplied, 3);
  supplied[1] = 0.75;
  assert.equal(timeline.frameAt(0.5), 1);
});
test('old recording and old element callbacks are rejected, including same-ID reopening', () => {
  const oldVideo = {}, newVideo = {};
  assert.equal(isCurrentPlaybackSource('one', 'one', newVideo, newVideo), true);
  assert.equal(isCurrentPlaybackSource('one', 'two', oldVideo, oldVideo), false);
  assert.equal(isCurrentPlaybackSource('one', 'one', oldVideo, newVideo), false);
  assert.equal(isCurrentPlaybackSource('one', null, oldVideo, oldVideo), false);
  assert.equal(isCurrentPlaybackSource('one', 'one', null, null), false);
});
test('manual pin survives delayed video feedback; re-enabling follow selects the latest valid cursor', () => {
  let state = { frame: 0, following: true };
  state = navigateFrame(state, { type: 'playback', frame: 4 });
  assert.deepEqual(state, { frame: 4, following: true });
  state = navigateFrame(state, { type: 'manual', frame: 2 });
  const pinned = state;
  state = navigateFrame(state, { type: 'playback', frame: 5 });
  assert.equal(state, pinned);
  state = navigateFrame(state, { type: 'follow', frame: 6 });
  assert.deepEqual(state, { frame: 6, following: true });
  assert.equal(navigateFrame(state, { type: 'playback', frame: null }), state);
  assert.equal(navigateFrame(state, { type: 'manual', frame: NaN }), state);
  assert.deepEqual(navigateFrame(pinned, { type: 'follow', frame: null }), { frame: 2, following: true });
});
test('playback navigation and polling leave dirty research annotations and confirmation intact', () => {
  const analysis = { id: 'one', status: 'completed', annotation_revision: 2, events: [] };
  const original = markFrame(fromAnalysis(analysis), 'Top', 3);
  const preview = { document_json: '{}', expected_sha256: 'a'.repeat(64), events: ['Address', 'Toe-up', 'Mid-backswing', 'Top', 'Mid-downswing', 'Impact', 'Mid-follow-through', 'Finish'].map((name, frame_index) => ({ name, frame_index })), strict_order: true, duplicate_peak_count: 0, warning: 'Unvalidated.' };
  const draft = confirmResearchReview(applyResearchPreview(original, original, preview, 10), true);
  const before = JSON.stringify(draft);
  let cursor = { frame: 0, following: true };
  for (const action of [{ type: 'playback', frame: 8 }, { type: 'manual', frame: 4 }, { type: 'playback', frame: 9 }, { type: 'follow', frame: 6 }]) cursor = navigateFrame(cursor, action);
  assert.equal(receiveAnalysis(draft, { ...analysis }), draft);
  assert.equal(JSON.stringify(draft), before);
  assert.equal(draft.research.confirmed, true);
  assert.equal(cursor.frame, 6);
});

const clockEvidence = (origin = 5, relative = [0, 0.04, 0.3, 0.48, 0.94], duration = 0.98) => ({
  frame_count: relative.length, timestamps_seconds: relative,
  source_timestamps_seconds: relative.map(time => origin + time), source_start_seconds: origin, duration_seconds: duration,
});
test('clock admission distinguishes native and normalized browser endpoints without changing source PTS', () => {
  const evidence = clockEvidence();
  // Use exact subtraction, as inspection does; the original native values remain unchanged.
  evidence.timestamps_seconds = evidence.source_timestamps_seconds.map(time => time - evidence.source_start_seconds);
  const before = JSON.stringify(evidence);
  const clock = createPlaybackClock(evidence);
  assert.ok(clock);
  assert.equal(clock.offsetFor(5.94, 5), 5);
  assert.equal(clock.offsetFor(5.98, 5.48), 5);
  assert.equal(clock.offsetFor(0.94, 0), 0);
  assert.equal(clock.offsetFor(0.98, 0.48), 0);
  assert.equal(clock.offsetFor(0.98, 5), null, 'transient metadata cannot contain native clock');
  assert.equal(clock.offsetFor(5.98, 0.48), null, 'cursor must be in admitted clock extent');
  assert.equal(JSON.stringify(evidence), before);
});
test('zero origins are deduplicated and overlapping candidate clocks remain ambiguous', () => {
  const zero = createPlaybackClock(clockEvidence(0));
  assert.equal(zero.offsetFor(0.98, 0.48), 0);
  const overlapping = clockEvidence(0.01, [0, 0.25, 0.5], 0.75);
  overlapping.timestamps_seconds = overlapping.source_timestamps_seconds.map(time => time - overlapping.source_start_seconds);
  assert.equal(createPlaybackClock(overlapping).offsetFor(0.6, 0.3), null);
});
test('missing, inconsistent or malformed inspected clock evidence is unavailable', () => {
  const good = clockEvidence(0);
  for (const evidence of [undefined, {}, { ...good, source_start_seconds: undefined }, { ...good, source_start_seconds: NaN },
    { ...good, source_start_seconds: Infinity }, { ...good, source_start_seconds: 1 },
    { ...good, source_timestamps_seconds: [0, 0.04] }, { ...good, source_timestamps_seconds: [0, 0.04, 0.3, 0.4, 0.94] },
    { ...good, source_timestamps_seconds: [0, 0.04, 0.3, 0.48, Infinity] },
    { ...good, duration_seconds: undefined }, { ...good, duration_seconds: NaN }, { ...good, duration_seconds: Infinity },
    { ...good, duration_seconds: 0 }, { ...good, duration_seconds: 0.5 }]) assert.equal(createPlaybackClock(evidence), null);
});
test('unsupported browser durations and clocks fail closed; no frame-rate tolerance', () => {
  const evidence = clockEvidence();
  evidence.timestamps_seconds = evidence.source_timestamps_seconds.map(time => time - evidence.source_start_seconds);
  const clock = createPlaybackClock(evidence);
  for (const duration of [NaN, Infinity, -Infinity, undefined, null, 0, -1, 0.8, 1.1, 5.8, 6.1]) assert.equal(clock.offsetFor(duration, 5.48), null);
  for (const time of [NaN, Infinity, -Infinity, undefined, null, 4.99, 6]) assert.equal(clock.offsetFor(5.98, time), null);
  assert.equal(clock.offsetFor(5.94 - Number.EPSILON * 4, 5.48), 5, 'one binary ULP at native boundary');
  assert.equal(clock.offsetFor(5.94 - 1e-10, 5.48), null, 'no guessed time tolerance');
});
test('negative native origins work only with a unique supported endpoint and finite sums', () => {
  const evidence = clockEvidence(-5, [0, 0.25, 0.94], 0.98);
  evidence.timestamps_seconds = evidence.source_timestamps_seconds.map(time => time - evidence.source_start_seconds);
  assert.equal(createPlaybackClock(evidence).offsetFor(0.98, 0.25), 0);
  const overflow = clockEvidence(Number.MAX_VALUE, [0, 1e292], Number.MAX_VALUE);
  assert.equal(createPlaybackClock(overflow), null);
});

test('native-origin cursor and inverse manual seek preserve a concrete VFR frame interval', () => {
  const native = [5, 5.04, 5.15, 5.22, 5.36, 5.48, 5.63, 5.8, 5.94];
  const relative = native.map(time => time - native[0]);
  const clock = createPlaybackClock({ frame_count: 9, timestamps_seconds: relative, source_timestamps_seconds: native, source_start_seconds: 5, duration_seconds: 0.98 });
  const timeline = createPlaybackTimeline(relative, 9);
  const offset = clock.offsetFor(5.94, 5.48);
  assert.equal(offset, 5);
  assert.equal(timeline.frameAt(5.48 - offset), 5);
  assert.equal(timeline.frameAt(5.62 - offset), 5);
  assert.equal(timeline.frameAt(5.63 - offset), 6);
  assert.equal(offset + relative[5], 5.48);
  assert.equal(timeline.frameAt(0.5 - clock.offsetFor(0.98, 0.5)), 5);
});
