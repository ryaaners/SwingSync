/** Optional isolated browser exercise; synthetic software behavior only. */
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { readFile, writeFile } from 'node:fs/promises';
import { resolve, join } from 'node:path';
import { parseArgs } from 'node:util';
import { createHash } from 'node:crypto';

const { values } = parseArgs({ options: { module: { type: 'string' }, channel: { type: 'string', default: 'msedge' }, input: { type: 'string' }, output: { type: 'string' } } });
assert(values.module && values.input && values.output, 'Supply module, input and fresh output paths.');
assert.equal(Number(process.versions.node.split('.')[0]), 24, 'Use Node24 for reproducible optional QA.');
const require = createRequire(import.meta.url);
const modulePath = resolve(values.module);
assert.equal(require(join(modulePath, 'package.json')).version, '1.62.1');
const { chromium } = require(modulePath);
const info = JSON.parse(await readFile(values.input, 'utf8'));
const origin = new URL(info.base_url);
assert.equal(origin.protocol, 'http:'); assert.equal(origin.hostname, '127.0.0.1');
const output = resolve(values.output);
let browser, qaPage;
const proof = { state: 'running', node: process.version, playwright: '1.62.1', channel: values.channel, canvas_samples: [], model_inference: false, advice: [] };
async function stop() { if (browser) { const owned = browser; browser = undefined; await owned.close(); } }
process.once('SIGTERM', () => { void stop().finally(() => process.exit(143)); });
process.once('SIGINT', () => { void stop().finally(() => process.exit(130)); });
try {
  browser = await chromium.launch({ channel: values.channel, headless: true, timeout: 20000 });
  proof.browser_version = browser.version();
  const context = await browser.newContext({ viewport: { width: 1440, height: 1100 }, acceptDownloads: true, serviceWorkers: 'block' });
  await context.route('**/*', route => new URL(route.request().url()).origin === origin.origin ? route.continue() : route.abort());
  const page = await context.newPage(); qaPage=page; page.setDefaultTimeout(12000);
  const errors = []; page.on('pageerror', e => errors.push(e.message));
  await page.goto(info.base_url, { waitUntil: 'networkidle' });
  await page.getByRole('button', { name: /SYNTHETIC playback QA.mp4/ }).click();
  const player = page.locator('video[aria-label="Uploaded swing recording"]');
  await page.waitForFunction(() => { const v = document.querySelector('video'); return v && v.readyState >= 2 && v.videoWidth > 0; });
  const frameNumber = page.getByRole('spinbutton', { name: 'Frame number' });
  const follow = page.getByRole('checkbox', { name: /Follow video/ });
  const canonicalReady = async index => {
    await page.waitForFunction(({ id, index }) => { const i = document.querySelector('.canonical-frame img'); return i && i.complete && i.naturalWidth > 0 && new URL(i.src).pathname === `/api/analyses/${id}/frames/${index}`; }, { id: info.first.id, index });
  };
  const times = info.first.video.timestamps_seconds;
  proof.native_first_seconds = info.first.video.source_start_seconds;
  proof.browser_initial = await player.evaluate(v => ({ currentTime: v.currentTime, duration: v.duration, frameCallback: 'requestVideoFrameCallback' in v }));
  for (const index of [0, 3, 5, 8]) {
    const relative = times[index] + (index < 8 ? (times[index+1]-times[index])/2 : .001);
    // This original fixture retains its independently decoded native origin in Edge.
    const target = info.first.video.source_start_seconds + relative;
    await player.evaluate(async (v, target) => { v.pause(); if (Math.abs(v.currentTime-target) < .000001) return; await new Promise((resolve, reject) => { const timer=setTimeout(()=>reject(new Error('seek timeout')),5000); v.addEventListener('seeked',()=>{clearTimeout(timer);resolve();},{once:true}); v.currentTime=target; }); }, target);
    await page.waitForFunction(index => Number(document.querySelector('.frame-navigation input[type="number"]')?.value) === index+1, index);
    await canonicalReady(index);
    const rgb = await player.evaluate((v) => { const c=document.createElement('canvas');c.width=v.videoWidth;c.height=v.videoHeight;const x=c.getContext('2d');x.drawImage(v,0,0);return [...x.getImageData(25,160,1,1).data].slice(0,3); });
    proof.canvas_samples.push({ expected_frame: index, requested_relative_seconds: relative, requested_browser_seconds: target, browser_time: await player.evaluate(v=>v.currentTime), rgb });
  }
  const marksBefore = await page.locator('.event-markers').innerText();
  await player.evaluate(async (v,start) => { v.currentTime=start; v.playbackRate=.5; await v.play(); },info.first.video.source_start_seconds);
  await page.waitForFunction(() => Number(document.querySelector('.frame-navigation input[type="number"]')?.value) > 1);
  assert(await page.getByRole('button', { name: /^Mark / }).isDisabled(), 'Cannot mark moving playback.');
  await page.getByRole('button', { name: 'Next →' }).click();
  assert(await player.evaluate(v=>v.paused)); assert(!(await follow.isChecked()));
  const pinned = await frameNumber.inputValue();
  await player.evaluate(v=>{v.currentTime=0;}); await page.waitForTimeout(400);
  assert.equal(await frameNumber.inputValue(), pinned, 'Video seek must not replace a manual pin.');
  assert.equal(await page.locator('.event-markers').innerText(), marksBefore, 'Playback must not create/edit marks.');
  await follow.check();
  await page.waitForFunction(()=>document.querySelector('.frame-navigation input[type="number"]')?.value==='1');
  await frameNumber.fill('6'); await frameNumber.dispatchEvent('change'); await canonicalReady(5);
  await page.getByRole('combobox', { name: 'Event', exact: true }).selectOption('Top');
  await page.getByRole('button', { name: 'Mark Top', exact: true }).click();
  await page.getByRole('button', { name: 'Save marked events', exact: true }).click();
  await page.getByText('Saved revision 2.', { exact: false }).waitFor();
  await page.locator('.event-markers button').filter({ hasText: /^Top/ }).first().click();
  assert.equal(await frameNumber.inputValue(), '6'); assert(!(await follow.isChecked()));
  await page.waitForFunction(expected=>Math.abs(document.querySelector('video').currentTime-expected)<1e-6,info.first.video.source_timestamps_seconds[5]);
  const markerRGB=await player.evaluate(v=>{const c=document.createElement('canvas');c.width=v.videoWidth;c.height=v.videoHeight;const x=c.getContext('2d');x.drawImage(v,0,0);return [...x.getImageData(25,160,1,1).data].slice(0,3);});
  proof.canvas_samples.push({expected_frame:5,action:'saved-event-marker',requested_relative_seconds:times[5],requested_browser_seconds:info.first.video.source_timestamps_seconds[5],browser_time:await player.evaluate(v=>v.currentTime),rgb:markerRGB});
  await frameNumber.fill('3'); await frameNumber.dispatchEvent('change'); await canonicalReady(2);
  await page.getByRole('combobox', { name: 'Event', exact: true }).selectOption('Toe-up');
  await page.getByRole('button', { name: 'Mark Toe-up', exact: true }).click();
  const unsaved = await page.locator('.event-markers').innerText();
  await page.waitForTimeout(2100);
  assert.equal(await page.locator('.event-markers').innerText(), unsaved, 'Polling must preserve unsaved marks.');
  await player.evaluate(v=>{window.__qaOldVideo=v;});
  await page.getByRole('button', { name: /SYNTHETIC switch QA.mp4/ }).click();
  await page.waitForFunction(id=>new URL(document.querySelector('video').src).pathname===`/api/analyses/${id}/video`,info.second.id);
  await page.evaluate(()=>{window.__qaOldVideo.dispatchEvent(new Event('timeupdate',{bubbles:true}));window.__qaOldVideo.dispatchEvent(new Event('seeked',{bubbles:true}));});
  assert.equal(await frameNumber.inputValue(), '1'); assert(await follow.isChecked());
  assert((await page.locator('.event-markers').innerText()).includes('Not marked'));
  page.once('dialog', d=>d.accept()); await page.getByRole('button',{name:'Delete recording',exact:true}).click();
  await page.getByRole('heading',{name:'Every swing tells a story.'}).waitFor();
  await page.getByRole('button', { name: /SYNTHETIC playback QA.mp4/ }).click();
  const downloadPromise = new Promise((resolve, reject) => {
    const timer=setTimeout(()=>reject(new Error('No browser report download event')),15000);
    const done=d=>{clearTimeout(timer);resolve(d);};page.once('download',done);context.on('page',p=>p.once('download',done));
  });
  await page.getByRole('link',{name:/Open local report/}).click();
  const download = await downloadPromise;
  assert.equal(await download.failure(), null); await download.saveAs(join(output,'downloaded-report.html'));
  const downloaded=await readFile(join(output,'downloaded-report.html'));
  const response=await context.request.get(`${info.base_url}/api/analyses/${info.first.id}/report`);
  assert(response.ok()); assert.deepEqual(downloaded,await response.body());
  assert.equal(errors.length,0,errors.join('\n'));
  await page.screenshot({path:join(output,'manual-review.png'),fullPage:true});
  Object.assign(proof,{state:'completed',play_pause_seek_followed:true,manual_controls_paused_and_pinned:true,playback_preserved_marks:true,polling_preserved_dirty_draft:true,recording_switch_refused_stale_events:true,second_recording_deleted:true,download_completed:true,download_filename:download.suggestedFilename(),download_sha256:createHash('sha256').update(downloaded).digest('hex'),browser_errors:errors,scope:'Only this visibly synthetic nonzero/VFR H264 fixture and this browser; approximate preview, exact canonical annotations.'});
} catch(error) { proof.state='failed';proof.error=String(error.stack||error); if(qaPage){try{proof.failure_dom=await qaPage.evaluate(()=>({clock:document.querySelector('video')?.currentTime,duration:document.querySelector('video')?.duration,frame:document.querySelector('.frame-navigation input')?.value,image:document.querySelector('.canonical-frame img')?.getAttribute('src')}));await qaPage.screenshot({path:join(output,'failure.png'),fullPage:true});}catch{}}throw error; }
finally { await writeFile(join(output,'browser-result.json'),JSON.stringify(proof,null,2)+'\n');await stop(); }
