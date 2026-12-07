# Permitted media source audit — execution 021

Audit date: 2026-12-07. Read-only source research for the authorized request to obtain golf videos for subsequent human review. This report makes no model prediction, human-label, reliability, or coaching claim. No model was loaded, trained, or run by this audit. Source media stays outside Git.

## Preferred alternate source: MultiSenseGolf

Primary sources:

- [Harvard Dataverse dataset](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/LCCLLW), DOI `10.7910/DVN/LCCLLW`.
- [Public metadata API](https://dataverse.harvard.edu/api/datasets/:persistentId/?persistentId=doi:10.7910/DVN/LCCLLW). Actual API response inspected; browser HTML alone encounters a JavaScript bot check.
- [Official source repository](https://github.com/Oh-Minwoo/MultiSenseGolf) and [software license](https://github.com/Oh-Minwoo/MultiSenseGolf/blob/main/LICENSE).
- [Data descriptor](https://www.nature.com/articles/s41597-026-08648-4), published 2026-11-14.

Actual metadata response: dataset ID `13434610`, released version `4.0`, dataset-version ID `746798`, released `2026-10-05T12:13:47Z`. The `license` object explicitly declares `CC0 1.0`, SPDX `CC0-1.0`, URI `http://creativecommons.org/publicdomain/zero/1.0`. All 34 listed files have `restricted: false`. No additional terms/restrictions field was present in the inspected latest-version response. This directly verifies the dataset release grant rather than relying on an index or paper license. CC0 permits copying and modification, including local review and annotation; preserve source/citation provenance and avoid implying endorsement. [CC0 deed](https://creativecommons.org/publicdomain/zero/1.0/).

Separate scopes: repository software is MIT, copyright 2026 MW-OH-828; retain its notice if copying software. The paper is separately CC BY-NC-ND 4.0. Neither the software license nor paper license substitutes for the dataset grant. No project weights were acquired or needed. No weight license was audited or inferred.

The release describes 1,557 swing records from 24 participants, including front-view RGB-D video. Actual downloaded `Documentation.zip` contains `Annotation Data.csv`, `Participant Metadata.csv`, and `Survey Data.csv`. Participant metadata explicitly records Swing Handedness `Right` and data-disclosure `Agree` for all 24 participants. Hand dominance is a different column and sometimes `Left`. Exact camera calibration, face-on alignment, image mirroring, joint-coordinate equivalence, identity continuity, and full-body visibility of individual videos remain unverified. Do not convert the dataset's generic front-view description into a calibrated camera declaration. The annotation table contains outcomes and impact annotations: keep these out of clean human-reference review inputs and all forbidden predictor paths. Its start/end and impact clocks are dataset annotations, not substitutes for actual MP4 decoder PTS.

## Practical first review batch

Proposed convenience pilot before inspecting any model output: acquire `Swing01/Front_View/RGB_Video.mp4` and its `Front_View_Timestamps.csv` from P01, P02, P07, P09, P10, and P17_1. Six participants is a manageable first human review batch, not a universal required count or a representative/generalization sample. Preserve participant grouping; all swings from a participant remain one identity group. The candidate rule uses rights, deterministic source identity, file accessibility, and subsequent visible full-body/full-swing checks only. If Swing01 is absent or unsuitable, record why and choose the first lexicographically available suitable full swing from the same participant; never select by model appearance or score. Final visibility/trimming admission must follow actual decoding and clean visual inspection.

| Participant archive | Public file ID | Archive bytes | Stable download endpoint |
| --- | ---: | ---: | --- |
| P01.zip | 14305279 | 1,138,786,080 | https://dataverse.harvard.edu/api/access/datafile/14305279 |
| P02.zip | 14305290 | 1,575,373,038 | https://dataverse.harvard.edu/api/access/datafile/14305290 |
| P07.zip | 14305276 | 695,157,830 | https://dataverse.harvard.edu/api/access/datafile/14305276 |
| P09.zip | 14305287 | 1,595,796,815 | https://dataverse.harvard.edu/api/access/datafile/14305287 |
| P10.zip | 14305294 | 904,226,336 | https://dataverse.harvard.edu/api/access/datafile/14305294 |
| P17_1.zip | 14305298 | 2,086,877,021 | https://dataverse.harvard.edu/api/access/datafile/14305298 |

The primary release exposes archives, not individual MP4 download IDs. Do not download entire participant archives for this pilot. Actual public HTTP GET byte ranges returned `206`: P07's 65,536-byte tail and then its 1,386,874-byte central-directory-plus-EOCD range were acquired. P07 central directory contains 10,895 entries. Its exact inspected candidates:

| Member | ZIP local-header offset | Compressed bytes | Original bytes | CRC32 unsigned |
| --- | ---: | ---: | ---: | ---: |
| Swing01/Front_View/RGB_Video.mp4 | 18,890,727 | 5,031,160 | 5,030,025 | 4267132524 |
| Swing01/Front_View/Front_View_Timestamps.csv | 18,889,512 | 1,141 | 9,129 | 1835264384 |
| Swing02/Front_View/RGB_Video.mp4 | 33,987,280 | 5,782,727 | 5,781,401 | 841168253 |
| Swing02/Front_View/Front_View_Timestamps.csv | 33,985,894 | 1,312 | 10,565 | 946343474 |

For P07, central directory begins at byte `693770956`, size `1386852`; archive EOCD is the final 22 bytes. Compression method is raw DEFLATE (8) for these members. A bounded member extraction should fetch the local header, verify its exact filename/method/flags, calculate the data offset using header filename and extra lengths, fetch only the declared compressed range, inflate with raw DEFLATE, and verify exact original length and CRC32 before SHA256 registration. Check HTTP206/Content-Range and cap responses. Extract member bytes unchanged, never invent PTS or re-encode as an original. Repeat independently for other participant archive directories; their offsets have not been inspected in this audit. Full archive MD5 cannot be verified from a range extraction; record that limit truthfully and retain primary archive identity, member CRC, acquired ranges and local SHA256. Signed redirected S3 URLs expire; use stable API endpoints above rather than publishing transient signed URLs.

At the initial source-audit phase no video member had been acquired or visually inspected. The subsequent authorized acquisition is recorded below. The coordinator owns source-overlap screening against existing GolfDB source IDs/media, native decoding, visibility review, and human-facing delivery. Although this source is independently collected and dates later than GolfDB publication, no unseen-golfer or held-out status is claimed solely from its name or date.

## Small supporting acquisitions and exact evidence

Only public metadata, 85KB documentation, and approximately 1.45MB of P07 ZIP directory/tail data were acquired by this audit. No full media archive, video member, model, or checkpoint was downloaded.

- Metadata API response temporary file `/tmp/swingsync-021-msg-metadata.json`: 29,339 bytes; SHA256 `4178d23e8f0dbfd41dce6a578e6ea309898028e5c3dd476a23d4364d2a6e3d50`.
- [Documentation ZIP endpoint](https://dataverse.harvard.edu/api/access/datafile/14305379): 84,726 bytes; primary MD5 `74b642c86ee469fe3085a008dd0dbe75`; downloaded SHA256 `026fcf22978ff9c42e01a02d70778967fca47a40effa4fa4c1f1e18bfad92e7b`; temporary `/tmp/swingsync-021-msg-documentation.zip`.
- P07 central-directory-plus-EOCD bytes `693770956–695157829`: 1,386,874 bytes; SHA256 `d541e92ae8ba5d994d80c8db38333ae3c33b2b3d6be8acea438fdd0b6d65b76a`; temporary `/tmp/swingsync-021-p07-directory.bin`; parsed inventory `/tmp/swingsync-021-p07-directory.json`.

These temporary source artifacts should be copied into the coordinator's ignored acquisition evidence directory if needed for durable provenance, never committed as dataset files.

## Commons fallback already handed to coordinator

[Nesnad's own-work Kanagawa slow-motion golf practice, 2023-06-13](https://commons.wikimedia.org/wiki/File:Golf_swing_practice_-_Kanagawa_-_slow_motion_-_2023_June_13.webm): explicit choice of CC BY 4.0 or GFDL; select CC BY 4.0 with credit, license link, source page, and change statement. Page lists 13.813 seconds, 1920×1080, 6,022,699 bytes, upstream SHA1 `306ea6558e4851b58c7957addb3281bb135bd512`. This is a rights/access candidate, not a verified camera/hand/mirror/full-swing sample in this audit. Root is independently acquiring Commons sources, so this report does not duplicate that work. Stacy Prammanasudh Commons footage surfaced in a secondary index but its primary file page was inaccessible in this tool; no permission, new-source, or suitability conclusion was admitted from that index.


## Authorized actual acquisition completed

The coordinator subsequently assigned `scripts/acquire_review_media.py` and `tests/test_acquire_review_media.py` and authorized actual acquisition of the six fixed pilot members. All six videos and all six `Front_View_Timestamps.csv` sidecars were successfully acquired unchanged under ignored `data/review-021/multisensegolf/`. No model, event-label CSV, outcome CSV, or complete participant archive was saved. The documentation ZIP was fetched into memory to verify the previously reviewed SHA256 and save only `Participant Metadata.csv` as source-declaration evidence. The original initial-audit documentation ZIP remains temporary under `/tmp` as described above; it was not copied into the review package.

Acquisition provenance is `data/review-021/multisensegolf/manifest.json`, SHA256 `da7d2c493c9322f7e53c557bf35cace1ddebf31ca1e4ebb255b324c8581ad135`. It records original archive metadata, exact member paths/header offsets/compressed and original sizes, CRC32, acquired-member SHA256, and native PyAV observations. Total acquired retained members: **12 files, 31,648,775 bytes, six videos, 630 decoded native frames**. The separate clean review handoff `data/review-021/review-input.json` initially had SHA256 `ca5c7d2c0308e8e5b3f1142d9225efbcdc0aea69b220145b2d55db17e936d443`; the coordinator may bind the prospective review protocol and extend that handoff afterward. Use the acquisition manifest for the fixed six-video provenance identity.

| Participant / shot | Video bytes | Native frames | First-to-last PTS seconds | Video SHA256 |
| --- | ---: | ---: | ---: | --- |
| P01 / Swing01 | 4,850,879 | 88 | 2.9 | `24052070d4f7f8d36cf0bff568ff82996e015aa1e93654228acf23197e517ebb` |
| P02 / Swing01 | 6,245,311 | 112 | 3.7 | `fa628710cc2944f42b5107fa8ff08c117e636cbf0ab0dbc7aad5efb33fc7b8c6` |
| P07 / Swing01 | 5,030,025 | 95 | 3.1333333333333333 | `f76b18a046758149d56f8f84d71663ed3bcdfd7f5edadfb60132f3f51555091f` |
| P09 / Swing01 | 4,950,137 | 93 | 3.066666666666667 | `ed0c64a23e462e071ac5ea8f1a733817f46da966f5ce132b118563f5eccacc76` |
| P10 / Swing01 | 1,981,469 | 85 | 2.8 | `c67ac42d57e40b18244e8d3b3b2633bcbb021fa7fb2fa8d92cfce35543bceaf9` |
| P17 / Swing01 | 8,529,389 | 157 | 5.2 | `a3a2d47f1f3b8f5b400acd5da4a278590ac2e2cd13dce739a44b0a89d3a36d8b` |

All videos decoded with one video stream, fixed **640×480** raster, MPEG-4 codec, first PTS 0, time base `1/15360`, and strictly increasing actual frame PTS. The table's duration is the interval between first and last decoded PTS, not a fabricated capture-duration or last-frame-end claim. MP4 PTS and external source timestamps remain separate. Native MP4 bytes were not reencoded or trimmed. Browser codec support remains a separate review-interface concern.

The downloader caps each response at 32MiB and reads at most its declared bound plus one detection byte; HTTP206, exact Content-Range start/end/total, exact received count, ZIP central-directory count/bounds, safe unique paths, local/central path/flag/method/CRC/size equivalence, bounded raw-DEFLATE output, exact uncompressed size and CRC are required before publication. Existing different output bytes are refused. P01's legitimate UTF-8 plus DEFLATE-option flag `0x802` initially triggered an overstrict allowlist before any video download; the allowlist was corrected with a targeted regression, while encryption/data-descriptor flags remain refused.

The initial successful pass acquired P01/P02/P07/P09/P10 then refused P17's optional ZIP64 directory extension. P17 contains a 56-byte ZIP64 end record even though its counts/sizes fit classic fields. Checked support now verifies the locator, exact ZIP64 record layout, single-disk declarations, equality with classic fields, and directory bounds. The final pass verified and reused the first five receipts and all saved member bytes/SHA256/size/CRC without repeating their member downloads or decodes, then acquired and decoded P17. No candidate was excluded or replaced on model output or numeric performance.

Honest acquisition-evidence limit: per-request range witnesses were added after the first five clips had completed. Their original range-response SHA witnesses were not persisted and are explicitly listed in `resumed_receipts_without_original_range_witnesses`; do not present the final nine recorded ranges (10,885,374 network bytes, for P17) as the complete historical network-download accounting. All twelve saved member hashes/CRCs/sizes and original archive identities are present. No full participant archive MD5 was verified, and the manifest explicitly records `full_archive_checksum_verified: false`.

Native decoding is isolated in a model-free child process with a 45-second timeout and 30-second/3,600-frame limits. Targeted verification: **25 tests passed** and Ruff passed for the assigned script/tests using the existing `.venv`. Tests cover incorrect HTTP status/range/encoding/length, changed local paths/flags/method/size/CRC/payload, unsafe paths, malformed directory/count/end records, optional ZIP64 consistency, compression-option flags, separate decode timeout invocation, no-overwrite publication, and saved-byte receipt drift. `uv` was not on this agent's PATH; project-wide required checks and independent review remain coordinator-owned integration steps. No Git operation was performed by this agent.

The coordinator's separate clean visual triage of the first five reported a single visible body in a front-oblique view with address and follow-through, with shaft cropping/blur in some clips and possible truncation before a relaxed finish. That is a triage observation, not this acquisition worker's independent visual validation. The review workflow must allow missing/ambiguous events and visible/occluded/out-of-frame landmark states without guessing. Camera view and mirroring in the clean handoff remain `unknown`; right swing handedness is an explicit source declaration. Participant and shot identity remain distinct; no unseen-golfer generalization, event accuracy, pose accuracy, or advice reliability claim is made.


Independent integration review identified that future acquisitions must bind the registered review protocol directly and must publish the handoff before a completed-acquisition marker. The script now accepts `--protocol` (defaulting to repository `experiments/clean-review-v1.json`), reads and hashes that bounded JSON before network access, rechecks it before publication, and includes its exact SHA256 in future handoff and acquisition manifests. The handoff publishes first; a conflict leaves no completed marker, allowing verified-receipt resume. Added tests cover protocol-before-network ordering, SHA binding, publication order, conflict/no-marker behavior and retry. The six-video completed acquisition was not rerun or altered: its original manifest remains `da7d2c493c9322f7e53c557bf35cace1ddebf31ca1e4ebb255b324c8581ad135`. The coordinator separately bound the already acquired clean handoff to the prospective protocol. Final independent acceptance remains recorded by the coordinator/reviewer, not inferred here.


Future handoff source links now open the human Dataverse file landing page (`file.xhtml?fileId=...&version=4.0`) rather than the API download endpoint, preventing a provenance click from initiating a 1–2GB participant ZIP transfer. Handoffs also carry a source title and CC0 license link. Acquisition provenance retains the stable download endpoints for reproducible byte-range fetching. A regression checks the exact landing URL, absence of `/api/access/`, title and license link. No completed acquisition artifact was changed or rerun for this usability fix.
