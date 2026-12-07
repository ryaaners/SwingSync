# Offline source event review

Build a new, self-contained review folder from permitted originals. This tool performs no model inference, loads no previous labels or pose results, and produces no measurements or coaching. Human work remains uncollected until a reviewer actually completes a session. Synthetic fixtures demonstrate software behavior only.

For a fresh checkout, acquire the fixed six-participant CC0 pilot first:

```sh
uv run python scripts/acquire_review_media.py
```

This downloads selected members using byte ranges, not complete participant archives, and writes `data/review-021/review-input.json`. Completed acquisition is refused instead of repeated; partial acquisition reuses authenticated receipts. The successful workstation download used `SSL_CERT_FILE=/etc/ssl/cert.pem` with its managed Python for the system trust store. Use that environment variable on this Mac if its Python cannot locate the trusted CA bundle. License/version changes fail closed; see the [primary source audit](../autonomy/reports/media-source-audit-021.md).

Build the review folder:

```sh
uv run python scripts/build_media_review.py \
  --manifest data/review-021/review-input.json \
  --output artifacts/review-021/offline-v1 --playback-proxy
```

`--protocol` defaults to `experiments/clean-review-v1.json`. The manifest must bind its exact SHA256. The builder copies the protocol unchanged and binds its hash into the pack and every exported review. Output must be a new directory; existing files are never overwritten. Keep source media, previews and human review exports in ignored local storage.

The manifest has exactly these top-level fields:

```json
{
  "schema_version": 1,
  "protocol_sha256": "<64 lowercase hexadecimal characters>",
  "clips": [{
    "id": "clip-01",
    "video_path": "original.mp4",
    "sha256": "<64 lowercase hexadecimal characters>",
    "participant_id": "dataset-participant",
    "shot_id": "source-shot",
    "source_url": "https://example.org/original",
    "license": "CC0-1.0",
    "camera_view": "unknown",
    "handedness": "right",
    "mirrored": "unknown",
    "club": "unknown"
  }]
}
```

Video paths are absolute or relative to the manifest. Each clip may additionally contain bounded string fields `author`, `title`, `license_url`, `changes` and `timestamp_basis`; these appear in provenance and exports. Camera values are `unknown`, `face-on`, `down-the-line`, `other`; hand values are `unknown`, `left`, `right`; mirrored values are `unknown`, `yes`, `no`. Dataset declarations remain separate from initially unknown reviewer declarations. A front-view filename does not prove calibrated face-on alignment. IDs use 1–80 letters, digits, underscores or hyphens and must be unique.

Admission limits are 24 clips, 150 MiB per source, 1 GiB source bytes, 18,000 batch frames and 512 MiB batch JPEG bytes. The existing input inspector also requires a single square-pixel upright stream, fixed raster at most 3840×2160, at least two and at most 3,600 frames, strictly increasing native PTS and at most 30 seconds. Each inspector and second decode runs in its own child with a 45-second timeout. Failed builds remove only their newly created output directory.

Original files are copied without transcoding and retain file modification timestamps. Their SHA256 is checked before decoding and after both copy and preview generation. A second complete decode must match every frame's integer PTS, rational time base and raster. Inventory files use decimal strings for integer PTS and both time-base integers, including values beyond JavaScript's safe integer range. Native seconds and relative seconds are convenience displays; integer PTS and rational time base are authoritative.

The optional `--playback-proxy` flag creates a silent H264 MP4 playback copy for browsers that cannot decode the unchanged original. Every source frame is encoded at the same raster with its exact source PTS minus the first source PTS, using a constant native time base; odd dimensions or changing time bases refuse proxy construction. There is no frame sampling. A complete decode of the proxy must preserve frame count, raster and every exact relative presentation time. Its SHA256 and the full source-index/proxy-PTS mapping are stored in `pack.json`; exported reviews identify the proxy separately. Each proxy construction and validation shares a 45-second child timeout, and each proxy is capped at 150 MiB. Audio is excluded. The UI labels this reencoded copy and retains original source bytes. Proxy playback supports visual navigation only and does not validate physical timing or browser/native clock equivalence.

Open `index.html` directly in a browser. Everything needed for review is inside the folder. If the original codec cannot play, numbered JPEG frames remain usable. The full coded frame is resized with even-dimension rounding to a maximum 960-pixel long edge and compressed as JPEG. Those previews support event selection only; they cannot establish anatomical pixel coordinates, physical timing, camera calibration or reliable pose measurements. Video playback is optional and does not select or mark frames because browser and native clocks are not validated as equivalent.

Use the slider or previous/next buttons to select a canonical numbered frame; marking is enabled only after that image loads. Select the closest visible frame for each event, or leave it unmarked with a reason. The UI paraphrases the [GolfDB event conventions](https://arxiv.org/html/1903.06528#S3); Finish is immediately before the final pose relaxes. It is not the first frame holding the finishing pose.

Session A and Session B start independently with empty reviewer identity, no marks and unchecked attestations. A switch never copies marks. Session B is a same-person repeat and is not independent expert gold; preferably complete it later without consulting A. Set reviewer ID truthfully, document camera/hand/mirror/club uncertainty, and record notes. Optional browser recovery is opt-in, never loads automatically, and is keyed by exact pack and session. Recovery may be unavailable under local-file browser policy. Recovery deletion and draft clearing are separate explicit controls. No saved JSON import is implemented.

Download a complete batch DRAFT at any time. Draft export records missing declarations and omissions without inventing negative model exposure. Finalized export requires reviewer ID, truthful blinding and all-clips-review attestations, an explicit reason for every missing event, and strictly increasing marked event frame indices. Duplicate or backward selections refuse finalization. Unknown visual declarations are allowed and preserved. Finalization describes a completed human entry; it does not validate expert qualifications, independence, label accuracy, model performance or product admission. Preserve exported JSON separately for each session and record any exposure that prevents truthful blinding in notes.
