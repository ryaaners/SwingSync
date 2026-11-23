# Independent review — execution020

Accepted: no unresolved material finding in the final reviewed frontend and browser QA implementation. One confirmed P2 clock-origin finding and one defensive error-path correction were resolved before acceptance. No Git operations, implementation edits, data/model inference, training or gate promotion performed by reviewer.

## Scope and context

Read AGENTS.md, autonomy/roles/reviewer.md, CURRENT_STATUS.md and backlog.json. Reviewed frontend App.tsx, EventReview.tsx, playbackTimeline.ts and tests/package script; scripts/demo_browser.py, browser_playback.mjs and tests/test_browser_demo.py; existing owned-process cleanup in demo_local.py. Backend/API/research implementation remained outside scope. Coordinator reported no active expensive work and unchanged completed ledgers; reviewer process listing was sandbox denied. Reviewer owned only this report.

## Findings and resolution

**P2 — distinguish browser-clock origin before treating currentTime as relative PTS (RESOLVED).** Before the fix, App supplied raw media.currentTime to the zero-relative timeline and sent relative canonical timestamps directly back to currentTime. The coordinator plain-video probe recorded at /private/tmp/ss-browser-probe.log showed a browser retaining native start5: seek5.48 displays decoded index5, while seeks0..0.941 clamp5. The previous timeline therefore mapped5.48 to the last frame, and manual seek0.48 showed the first native frame. Reproduction: open the retained original nonzero-start H264/VFR fixture, seek to0.48 and5.48 in Edge158, compare the visible image to decoded index5. Original failed attempt artifacts/browser-020/qa-v1 remains failed and preserved.

Final createPlaybackClock validates complete relative/native PTS, native origin, duration and consistency. It admits only a unique candidate0 or native origin whose extent fits live browser duration and cursor. Missing, malformed, nonfinite, ambiguous and incompatible metadata return unavailable. Four binary ULPs are permitted only for endpoint arithmetic, never frame lookup or guessed frame-rate tolerance. App recomputes against live metadata on events and immediately before manual seek, subtracts admitted offset for following and adds it for seeking. Unavailable alignment disables following/preview seeking; canonical manual review remains usable. Tests cover normalized/native/zero/negative origins, overlap ambiguity, inconsistent/invalid evidence, transient cursor outside extent, boundary roundoff and concrete forward/inverse composition. Fresh native qa-v3 demonstrates the original nonzero-start case works in this browser; it does not prove general browser/native-clock equivalence.

**Defensive lifecycle correction — release busy marking guard after fatal media error (RESOLVED).** Previous onError only displayed text, potentially retaining a prior playing/seeking snapshot. App now immediately publishes on current-source error and treats playing/seeking as false when media.error exists. Independent isolated Edge lifecycle tests simulate fatal error after playing/seeking and confirm Mark becomes available after its canonical image is ready. This is simulated lifecycle evidence, not a real corrupt-video decode-failure result.

## Independent verification

- Baseline frontend9/9; final frontend23/23 pass. TypeScript typecheck passes. Worker/coordinator report final build passes; reviewer did not rebuild during native QA. Browser harness admission tests3/3 pass independently using existing .venv Python with no dependency or environment mutation.
- Independent linear at-or-before oracle matches199 generated strictly increasing VFR timelines times1000 clock positions (199000 lookups), including endpoint clamps. Binary mapping does not use FPS or nearest frame.
- Fresh isolated Edge158.0.4370.33/Playwright1.62.1 route-backed UI tests ran against final built dist using mocked API/media lifecycle and delayed tiny PNG responses, separately for browser offset0 and5. Both passed: automatic cursor waits for inflight image and catches latest, maximum one automatic PNG request, manual Next pauses/pins and seeks to offset plus canonical PTS, delayed seek feedback preserves pin, Mark disabled while playing/seeking, simulated fatal error releases canonical fallback, and detached old-video events leave the new recording unchanged. A third unsupported-clock run confirms following disabled, native seek skipped, and exact manual frame navigation/marking usable. Witnesses: /private/tmp/swingsync-review020-ui-offset0-result.json, /private/tmp/swingsync-review020-ui-offset5-result.json, /private/tmp/swingsync-review020-ui-unsupported-result.json; helpers /private/tmp/swingsync-review020-ui.mjs and /private/tmp/swingsync-review020-ui-unsupported.mjs. All owned browser processes closed. These are lifecycle software checks, not native-media validity evidence.
- Source review confirms playback navigation does not edit drafts, saved revisions or research confirmation; dirty drafts survive polling; manual selection disables follow; image callbacks compare actual node identity; automatic navigation waits for current image load/error; timers reject stale recording/element and clear on cleanup. Existing dirty research-draft tests remain passing. Native QA additionally exercises dirty marks through polling and recording changes.
- Optional QA wrappers use an explicitly supplied pinned Playwright module and installed browser, fresh output directories, loopback-only routing and isolated contexts. Unknown tool versions/existing outputs are rejected, source and built-file hashes are bound, Node/browser and owned server cleanup run in finally blocks, and original failed evidence is preserved. Node records canvas samples; Python compares each sample against all nine independently decoded source frames with predeclared maximum-channel error5 and expected-index identity. It also compares downloaded bytes against HTTP and all three embedded PNGs exact RGB. No unresolved harness finding.

## Native-browser evidence independently checked

Final artifacts/browser-020/qa-v3/run.json and browser-result.json are completed. Reviewer replay imported only PyAV/NumPy/stdlib, not project helpers, and independently verified:

- Fixture SHA830262196f4cdf5bab86928973f4fa76144d1346f629aefc6abdb4521cb8e2cb; all9 decoded native PTS match ledger.
- All5 saved canvas samples independently identify expected indices0/3/5/8/5 within predeclared error5, including actual saved Top marker browserTime5.48.
- Downloaded report SHAe2d73106d8015a3f6016653216d3a17da15472fe37477d07d8fbd5b8db29b107 matches run and browser records; all3 embedded PNGs equal full decoded source RGB at indices0/5/6 exactly.
- All current built files and all three QA source hashes match final run fingerprints. Built JS assets/index-DnN3kyr2.js SHA01c1048f9d1e1c08b882ca1a2560317f2db5c431b5d4a3b08200ed73e4710750.
- Ledger records stopped owned server; browser result has no page errors, completed browser download, manual pause/pin, stale-event refusal, dirty-draft polling preservation, revision2/history2 and deletion of the second upload. These behavioral assertions were inspected in the harness and completed evidence; reviewer replay directly verifies saved bytes/PTS/pixels/hashes, not a second independent HTTP session.

qa-v1 correctly remains failed: native-start5, initial currentTime0.98/duration0.98 and first mapping timeout, with no canvas sample or completed download. qa-v2 completed after the clock fix; qa-v3 adds direct native-time and visible-image verification for a saved event-marker seek and is the final publication witness.

## Acceptance limits

Accepted for this scoped manual playback integration and synthetic browser software demonstration. Endpoint admission is conservative engineering logic, not empirical arbitrary-container/audio/rotation correspondence. Canonical decoded images remain annotation evidence, UI explicitly says approximate following/seeking, and unsupported timing retains manual fallback. No event accuracy, empirical pose/advice reliability, human labels, original-source clock equivalence, general hardware minimum or product ML admission is established. Normal automatic events, pose, outcome and advice gates remain closed. Coordinator owns final full checks, status/backlog integration and all Git/remote verification.

## Final claim acceptance and review freeze

Final pre-Git claims reviewed in the nine files below: no additional material finding. The public browser-playback projection exactly matches final qa-v3 run/result identities, native PTS, canvas samples, download SHA and implementation hashes. The deterministic clean npm rebuild has exactly the same complete built-file hash mapping as the independently reviewed qa-v3 run. No browser rerun or expensive research work was performed for this claim review.

The status/backlog/docs correctly limit completion to007b software behavior:003g2/004e2 remain blocked,005/007 remain pending, ordinary events/pose/outcomes/advice remain unavailable, and the remaining-work table retains all four empirical/integration/release workstreams. Failedqa-v1 is preserved and distinguished from successfulqa-v3; mocked error checks are explicitly simulated. Broad audio/rotation/container/browser equivalence, human labels and golf accuracy are not claimed.

Independent mocked UI helpers/results are archived durably under ignored artifacts/browser-020/independent-review/, matching the temporary witnesses named above. Final coordinator full-check counts are656base/21optional skips, frontend23/typecheck/build and Ruff/JS syntax; reviewer directly ran the scoped independent checks already listed. All Git operations and subsequent remote/CI checkpoint verification remain coordinator responsibility.

Reviewed claim snapshot SHA256:

```text

260cfba799fae6b270c5b079226f071f5ac9d7ecb42c84af370a818f45907f0d  autonomy/reports/browser-playback-020.json

d2c0d6599df7040c4757b2a2b1f63dd08328f4732011a2f56b24c0c212778ed2  autonomy/reports/validation-020.md

8b76d365736a990bcbaf6acc828c4d5bc411f0435f1239d60c3280f183112f0f  autonomy/CURRENT_STATUS.md

3203afd89bfea5354481ef2ab757686a2830a7f223eed9a01533f1fc98cc293f  autonomy/backlog.json

0687c0ae8feb4f1cab7714c1fb3c1171f5ae5ed9b6051ad82d49c94f02eae18e  docs/browser-playback.md

7683888a8ee676a7e5054be76f637fbb8c4f8a3a9468a08b1f2f39766195881a  README.md

87851eb52305f3115dcae1f369321e858be275cc58e1b305e2f1131764c895a8  docs/remaining-work.md

94b972e9ffdd2e883dd0fe9a30d6877b116bc14d0f79006589c37b21e6451c59  docs/architecture.md

7a6061a38806760c9a613c6ef76caf74972070ca62d1a3fd5b61661976b3c0af  docs/experiments.md

```
