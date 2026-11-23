# Manual review playback

“Follow video (approximate)” moves the decoded-frame panel as the video plays or is scrubbed. The review cursor uses the recording's actual ordered timestamps. Choosing a frame with Previous/Next, the slider, frame number or an event marker pauses playback and pins that exact decoded frame. Check “Follow video” to resume following. Following never creates or edits an annotation.

Marking stays disabled while video is playing/seeking, while the chosen canonical image is unavailable, or during a revision conflict. A browser format error still leaves canonical manual review available. Saved revisions, unsaved marks and research confirmation keep their existing behavior.

The decoded image is the annotation evidence. Browser playback can differ in clock, orientation and rendering. This feature is a review aid; it does not make automatic swing events, pose, outcomes or coaching available.

## Timing and resource contract

Frame lookup uses intervals `[relativePTS[i], relativePTS[i+1])`, with explicit endpoint clamps. There is no FPS reconstruction or nearest-frame rule. The timestamp vector is validated/copied once; lookup uses binary search. Ordinary cursor updates are coalesced to four per second, with at most one automatic canonical-image request outstanding. Final pause/seek updates catch up when that image completes.

The browser can retain native timestamps or expose a zero-based timeline. The UI considers only those two origin candidates and accepts a unique candidate whose observed browser duration fits the actual final timestamp/final-frame duration bounds and contains the live cursor. Native/relative arrays and origin must agree. Four binary floating-point ULP steps accommodate arithmetic roundoff, not event-error tolerance. Missing, incompatible or ambiguous clocks disable preview following/seeking; paused manual frame inspection remains available. Metadata/duration changes reevaluate the mapping. Matching endpoints does not prove frame-exact correspondence for arbitrary files.

Browser events/timers are scoped to both recording ID and the current video element, so callbacks from a detached recording cannot update its replacement. Manual navigation alone seeks; following does not feed seeks back into playback.

## Optional local browser check

The app's normal setup and dependency locks are unchanged. Optional QA needs Node24, an explicitly supplied **Playwright1.62.1** package and an installed supported browser. It creates a temporary isolated browser profile and a fresh private local server/storage; it never uses your signed-in profile or installs a browser. The coordinator used the existing Codex-bundled package and installed Edge158.0.4370.33. For a separate local tool install, an exact-version example is:

```sh
npm install --prefix .tools/browser-runtime --no-save playwright@1.62.1
cd frontend && npm ci && npm test && npm run build
cd ..
uv run python scripts/demo_browser.py \
  --output artifacts/browser-qa/new-run \
  --playwright-module .tools/browser-runtime/node_modules/playwright \
  --channel msedge
```

Use an existing installed browser channel (`msedge`, `chrome`, or an already installed Playwright `chromium`). Missing tools produce an explicit failure; no download or substitution is attempted by the runner. Output directories must be fresh. Chromium codec availability can differ; the check must actually pass rather than assume H264 support.

The runner generates visibly marked original synthetic H264/VFR media with nine native timestamps from5.000 to5.940seconds. It checks playback and seeks, manual pause/pin, draft preservation across polling, stale recording events, manual correction and deletion. Canvas samples identify displayed synthetic frames against independently decoded source RGB, with a preset five-channel-value bound and unique frame identity. It captures a real browser download event, waits for completion, compares the saved HTML to the HTTP report byte for byte, and compares all three embedded PNGs to their source frames exactly. One local backend process and the isolated browser are closed after success or failure. Raw media/screenshots/storage/downloads stay ignored under the output directory.

Execution020 preserves its failed first attempt: assuming browser seconds were already relative did not work for the nonzero fixture. A plain-video probe showed Edge retaining the five-second origin. The reviewed origin handling fixed that software issue. This is one synthetic fixture and one browser; audio, rotation, other containers/browsers, original-source clocks, uploaded-golf reliability and coaching remain unvalidated. No model inference, golf labels or user testing occurs here. Published evidence and independent review distinguish these checks from ML results.

## Documentation checked before implementation

- [React media event handlers](https://react.dev/reference/react-dom/components/common).
- [MDN media currentTime](https://developer.mozilla.org/en-US/docs/Web/API/HTMLMediaElement/currentTime) and [timeupdate](https://developer.mozilla.org/en-US/docs/Web/API/HTMLMediaElement/timeupdate_event): browser times use the media timeline; update cadence is variable.
- [Playwright installed browser channels](https://playwright.dev/docs/browsers) and [download completion/save](https://playwright.dev/docs/downloads).
