# Architecture

React/TypeScript client -> same-origin `/api` (Vite development proxy) -> FastAPI -> SQLite and local video files. One lifespan-owned worker processes persisted queued jobs. Interrupted processing is marked interrupted at startup, never automatically repeated. Start exactly one Uvicorn worker. No remote inference, accounts, queues or external service.

This increment inspects video, preserves presentation timestamps, and provides playback/history/deletion/HTML report. `completed` means inspection finished, not trained swing analysis. Automatic event models, pose measurements and coaching are unavailable; manual event review is now provided below. No fabricated results are emitted.

## Shared API

GET/POST `/api/analyses`; multipart `file`, `camera_view` (face-on/down-the-line), `handedness` (right/left), `club`, `mirrored`. GET `/api/analyses/{id}`, `/video`, `/report`; DELETE `/api/analyses/{id}`. GET `/api/health`.

Records contain id, status, progress, error, metadata, video, explicit model availability, manual events/recording-time measurements when marked, and empty coaching observations. Source PTS and playback-relative times must remain distinct. Browser video codec support is independent from decoder support; rejected playback must have a useful message.

## Planned research boundaries

Audited GolfDB loader -> frozen shared MobileNetV2 features -> independent frame head and bidirectional LSTM head -> standard PCE evaluation. Optional ordered decoding reported separately. Pose feature extractor and templates must suppress unreliable results. Tabular outcome research stays separate until paired feature equivalence and golfer-held-out performance pass.

## Local trust boundary

Bind to loopback only. This local single-user application has no authentication and must not be exposed to a network. Upload limits and decode limits bound resource use; use no shell-based video commands. Local files persist until deleted through history; no automatic upload elsewhere. Do not run multiple backend instances against one storage directory. More robust worker isolation/timeouts are required before broader use.

## Offline research preparation (increment 002)

MAT loader -> immutable annotations + exact bytes fingerprint -> deterministic source-grouped inner partitions preserving each official outer fold. Read-only evaluation helpers implement the upstream full-clip protocol, including chronological target-slot behavior on anomaly677. Timeline inspection decodes exact contiguous frames without FPS guessing, records real PTS and provenance, and never calls re-encoded clip time original-source time. This module is not wired to user-facing model inference. Padding is excluded in evaluation; model/augmentation/feature-cache contracts remain future work.

## Model smoke infrastructure (003a)

Optional ML dependencies support FrozenMobileNetV2 -> provenance-checked full-clip feature cache -> independent frame or packed BiLSTM head. Weighted CE uses valid-prefix masks; no padding loss or backward-context leakage. CPU checkpoints restore model/Adam/RNG/provenance with weights_only loading and atomic no-overwrite publication. A durable smoke-run record precedes work and a training-root lock prevents duplicates; failed/unfinished state is not automatically called complete. The user-facing backend remains disconnected from these smoke artifacts until full training/evaluation and inference gates pass.

## Dataset preparation and full-head driver (003b)

A resumable feature job validates an immutable full media inventory and selected source partitions, atomically publishes each cache+ledger progress, and explicitly distinguishes partial/interrupted/failed/completed. Registered training admission requires complete matching caches; the CPU driver shuffles whole clips deterministically, uses all training labels for weights, and selects only on complete inner-validation epochs. Data cursor/order, RNG, optimizer and selection survive checkpoint resume. One repository lock serializes cache, smoke and head CLIs. No feature-preparation state or synthetic validation score enables user inference.

## Movement contract and calculations (004a)

An independent NumPy module accepts explicitly supplied MediaPipe-anatomical landmarks and event timestamps, produces six descriptive values with evidence or unavailable reasons, and always suppresses advice. It does not load a pose model or connect unvalidated calculations to the user app. Geometry is aspect-correct, view-scoped, normalized to an address torso reference, and does not use monocular z. See movement-measurements.md for exact formulas, quality policies and empirical-validation gates. It is isolated from the frozen event-training source and dependency lock.

## Fixed held-out evaluation and latency (006)

A prospective hash-bound contract admits completed selected heads from the original immutable training catalog. An independent test-only feature job preserves the same pipeline. Evaluation checks exact source-disjoint coverage and fresh decoded PTS, persists both heads/contexts per clip, and publishes overall/per-event results only after complete coverage. Explicit resume validates prior input/result hashes and arithmetic without repeating durable clip inference. A separate train-only CPU timing tool measures actual streaming extraction and selected heads, with initialization/warmup separated from measured stages. Neither tool changes the application's unavailable-model state. See heldout-evaluation.md for the fixed protocol.

## Manual annotations and canonical evidence (007)

User-selected decoded frame indices map to inspected relative/native PTS and produce only three descriptive tempo quantities. Each explicit save transactionally checks a revision and stores the full manual event snapshot, preventing stale overwrite/deletion resurrection. React retains dirty drafts across polling, explicitly reloads conflicts and prevents old responses undoing newer saves. Canonical frame PNGs and report images verify original upload SHA256 and full decoded PTS through a bounded subprocess, use coded orientation and two shared decoder slots, and never come from an unverified browser canvas. Reports retain current/superseded revisions, images and recording identity. No derived images persist server-side. See manual-event-review.md for API, storage, timestamp and reliability contracts.

At execution007, pose runtime selection was separately audited in pose-runtime-audit.md without installation or model acquisition. The later isolated adapter is described below; root uv.lock and historical feature/training implementation fingerprints remain unchanged.

## Completed research evaluation and offline report packaging (008)

The fixed selected heads have completed one official held-out fold with independent all-clip replay. This creates research evidence, not automatic app availability. An stdlib-only report packager consumes an expected-SHA completed run and bound contract/manifest, checks every saved row/metric/coverage/aggregate and exclusively emits a small provenance report. It does not load checkpoints, caches, video or Torch. Post-hoc ordering diagnostics only describe saved peaks and never change decoding/selection. The raw operational run and replay remain ignored. See experiments.md and model-card.md for actual metrics and integration limits.

## Isolated offline pose observations (009)

An independent non-workspace `pose_runtime/` lock installs MediaPipe and native dependencies outside the event environment. The macOS launcher invokes that explicit interpreter under an OS deny-all-network profile because the wheel declares utilization telemetry. The child checks denied IPv4/IPv6 socket access before importing MediaPipe. Linux native imports are a separate CI check; Linux extraction awaits verified isolation. No product endpoint invokes this CLI.

The offline extractor holds the shared expensive-work lock, saves an exclusive job identity before work, verifies independently pinned model/member hashes and license policy, preflights every rational native PTS and derives a separate collision-checked integer-ms API clock. It then decodes again for synchronous CPU VIDEO inference. Full raw presence/visibility and per-frame statuses remain distinct from filtered measurement points. Missing/malformed observations stay missing; multiple detections prevent whole-sequence spatial conversion. Source, code, lock, runtime and asset identities are checked before completion. Atomic result publication is bound by a completed ledger; a final-ledger failure removes the result. No automatic resume, inferred identity reliability or advice is provided. See pose-extraction.md for limits and recovery, pose-assets.md for separate licensing/privacy evidence.

## Offline pose review and reference collection (010)

A separate completed-artifact loader admits an independently known ledger SHA, its bound result and exact media bytes. It checks registered pose/model/config/source/lock identities, raw-to-filtered semantics and all native PTS/raster metadata in a bounded decode. This authenticates historical observations and fresh frame correspondence; it does not claim fresh reproduction of the historical native runtime.

A second bounded renderer emits exact-raster clean/overlay PNG evidence, a diagnostic HTML report, and an independent clean-only reference page. The clean page contains no model coordinates and starts with null/unreviewed anatomical slots and unchecked reviewer declarations. Pointer positions map back to original image-edge pixels. A strict manual-reference contract and separate CLI report conditional agreement, coverage and abstentions; empty drafts produce no score. All product/coaching/outcome gates remain false. Renderer, measurement modules, protocol, root lock and generated files are fingerprinted with pre-publication drift checks. No pose inference or benchmark evaluation is repeated. See pose-review.md, pose-validation.md and remaining-work.md.

## Separate tabular outcome research (011)

A strict CaddieSet loader exposes only69 registered swing inputs, club metadata and separate target/group/view arrays. An independent locked tabular runtime runs separate-view golfer-held-out evaluation, grouped inner tuning and train-only preprocessing. A shared nonblocking expensive-work lock, pre-fit identity, inflight fold state and atomic fold-ledger publication support explicit resume. Complete aggregate publication requires all16 folds and verifies saved arithmetic/partitions; completed resume performs no new fitting. No fitted estimator or video-outcome endpoint enters the app. The fixed first comparison completed with no pooled-MAE gain over baseline and mixed secondary changes; serving and feature-equivalence gates remain closed.

## Research video-input parity — execution012

The opt-in local research runner and authenticated [proposal report](event-proposal-review.md) now work with the fixed selected heads and unchanged reference64-reset pipeline. After prospective registration b112612, two TRAIN clips completed:462frames from **one source/golfer**. Generic features, native timestamps and both heads' probabilities match the old frozen-cache path bitwise (maximum absolute difference0). This verifies same-pixel software consistency, not accuracy or crop/domain equivalence on ordinary uploads. No training or outer evaluation was repeated.

Both eight-card reports passed browser canonical-image loading/navigation checks. Clip1 is slow motion with nonchronological temporal peaks; these remain unrepaired and visible. The browser cannot play the supplied reference codec and shows an explicit canonical-image fallback; playback synchronization remains unverified. No tempo, pose, outcome or advice is inferred from proposals. The normal app's automatic model remains unavailable. Aggregate hashes, scope and limitations are in [event-input-parity-012.json](../autonomy/reports/event-input-parity-012.json). Broader permitted media/independent labels and prospective empirical admission remain necessary. Next independent software work is an authenticated opt-in draft handoff requiring explicit manual review and correction.

## Explicit research-draft handoff — execution013

The [optional handoff](research-draft-handoff.md) exports an authenticated completed research artifact to a checksum-bound local draft. The app validates the same recording bytes, full native timestamp sequence, metadata and proposal fields, previews without saving, and requires explicit replacement and reviewed/corrected manual confirmation. It revalidates on save and preserves original proposals and final frames across revision history, later edits/clears and reports. The expected hash must come independently from the trusted exporter; it is not a signature or evidence of accuracy. Reversed/duplicate phases are retained and prevent saving until manually corrected.

Existing TRAIN0/1 artifacts passed actual export/API checks with no new inference or training. Browser software QA verified preview, replacement, confirmation, reset after an edit and saved revision2; no independent human event labels were created. Tests:533base/631ML passed (13/1explicit optional skips),45new backend cases and9frontend state tests, lint and build. See [scoped evidence](../autonomy/reports/research-handoff-013.json). Manual recording-time arithmetic remains unvalidated and slow-motion dependent; automatic model, pose, outcome and advice admission remain closed. This completes the handoff software, not empirical uploaded-video reliability or the final coaching demo.

## Native local reproduction — execution014

The built frontend and existing API now run under one loopback worker using `scripts/serve_local.py`; missing builds and unsafe public/private path overlap fail explicitly. `scripts/demo_local.py` uses original labeled synthetic H264/VFR media and an owned inherited loopback listener to check manual upload-to-report behavior, restart and deletion. It authenticates source/build/output bytes and stops its own children. It performs no ML inference, fitting or accuracy evaluation.

A source archive of4ff32c7 reproduced592base tests,9frontend tests/build and the synthetic HTTP flow in a fresh base environment using cached packages, without ML dependencies or supplied datasets/models. A separate existing real draft+paired-video replay verified handoff only. Browser interface/H264/canonical display passed; reportHTTP200 was observed but completed browser download was not captured. Docker remains unavailable/unverified. All empirical event/pose/coaching/outcome gates remain unchanged. See [setup and scope](local-demo.md) and [measured evidence](../autonomy/reports/local-reproduction-014.json).

## Fixed additional-fold registration and cache audit — execution015

The [fixed folds2–4 protocol](additional-folds-protocol.md) preserves original configs, fresh heads and source-grouped inner selection, disclosing the already observed fold1 and prohibiting outer-driven retuning. A new [read-only cache audit](fold-cache-audit.md) authenticated all1400existing frozen sequences/394177frames, source-byte/annotation/label/timestamp/pipeline identity and new partitions. Train/inner/test clip counts are836/214/350,839/211/350 and853/197/350; class counts derive only from each train partition. Registration was pushed before the scan.

This proves compatibility of immutable cached data under the declared source-grouped views, not a new model result or training-loader admission. No fit, forward, trained-head load, fresh video decode or PCE occurred. Float64 PTS remain authenticated reencoded-cache provenance, not original-source clock evidence. Exact historical runtime requirements remain; synthetic tests use their own declared current-runtime fixtures. All training/evaluation/serving/advice gates stay false until their separate requirements pass. See [measured evidence](../autonomy/reports/additional-folds-audit-015.json). Next is the reviewed launcher and training-only smoke; new full runs have not started.


## Additional-fold smoke boundary (016)

`fold_admission.py` authenticates the independently known completed015audit ledger/report, unchanged registration/runtime and regenerated source groups before exposing exactly one fold's train/inner cache paths. `fold_training.py` and `train_additional_fold.py` use the shared expensive-work lock and persist process/config/seed/input/source/runtime identity before constructing a fresh head. The fixed fold2 smoke checkpoints every update, supports explicit continuation to five total updates and authenticates a completed no-op without head construction. No inner/outer example is forwarded in smoke; full mode refuses. This is separate research software and changes no application model/advice availability. Full20epoch admission and fixed outer evaluation remain003h3. See [operational guide](additional-fold-training.md).


## Full additional-fold training boundary (017)

`full_fold_admission.py` extends the known015audit gate with BOTH independently known completed016smoke ledgers and all ten checkpoint byte hashes. Those witnesses authenticate runtime/source/configuration and the seeded INITIAL head tensors; their trained smoke weights never initialize full jobs. Requested folds2–4 retain their own source-grouped train/inner membership and train-only class weights.

`full_fold_training.py` and the standalone `train_full_fold.py` persist process/config/seed/runtime/input/source identity before head construction, require positive fresh-initialization equality and use the unchanged20epoch HeadExperiment. Epoch-boundary checkpoints retain continuation and selected best_model states; only inner full-clip PCE with earliest ties selects weights. Exact pending advances permit bounded orphan recovery. Predecessor/output ledger and checkpoint/source checks preserve outside edits and refuse invalid numeric state. Completed resume authenticates bytes/progress without another model construction or update. No outer evaluator or application availability is enabled here. See [execution guide](full-fold-training.md).


## Manual playback boundary (020)

Frontend playback snapshots are scoped to recording ID and video-element identity. A pure validated timestamp vector supplies interval lookup; unique zero/native origin candidates must fit inspected/native PTS, live browser duration and cursor. Otherwise approximate preview following/seeking is unavailable. Manual navigation pauses and pins canonical evidence; only explicit marks alter drafts. Automatic navigation is coalesced4Hz and waits for the outstanding canonical image. Media errors release the playing/seeking marking guard, preserving canonical fallback. This state is independent of saved annotation revisions, research confirmation and all model availability gates.

The optional scripts/demo_browser.py and browser_playback.mjs reuse the existing owned loopback server with fresh private storage and a pinned external Playwright tool/installed isolated browser. Original synthetic media, downloaded report equality and pixel evidence are software checks. No new API/backend/research dependency or model is introduced. See browser-playback.md and browser-playback-020.json for supported scope and failed-attempt provenance.

## Clean source review collection — execution 021

Two standalone research utilities acquire and prepare a permitted reference batch without loading models. `scripts/acquire_review_media.py` retrieves fixed MultiSenseGolf front RGB members and camera timestamp sidecars from public archives using bounded HTTP ranges, verifies ZIP metadata/CRC/member SHA256, and records partial-download checksum limits. `scripts/build_media_review.py` authenticates originals and the prospective protocol, isolates inspection/rendering, and checks the complete second native PTS/raster inventory. Its offline folder contains unchanged originals, source-frame JPEG navigation and two initially empty manual event sessions. Optional browser playback derivatives do not determine event frame selection. No server, inference runtime, dataset outcome labels or product-availability change is involved.

The reference export is a separate collection format. A finalized human entry is not automatically expert ground truth or admitted by the old frozen pose pilot. Unknown view/mirror/club conventions remain unknown. Subsequent intake must authenticate source/protocol/inventory identity, truthfully assess reviewer exposure and repeat disagreement, freeze scoring before predictions, and pass the existing empirical gates. See [review instructions](media-review.md).
