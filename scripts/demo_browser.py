"""Check manual playback and report download in an isolated local browser.

Optional QA tool: needs an explicitly supplied Playwright1.62.1 module and an
already installed browser. Only original synthetic media are used; never ML.
"""
import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def run_browser_demo(output, playwright_module, channel='msedge', frontend=None):
    import numpy as np
    from scripts import demo_local as demo

    module = Path(playwright_module).resolve()
    package = json.loads((module / 'package.json').read_text())
    if package.get('name') != 'playwright' or package.get('version') != '1.62.1':
        raise ValueError('Supply the exact optional Playwright1.62.1 module; no installation is attempted.')
    node = shutil.which('node')
    if node is None:
        raise ValueError('Node24 is required for optional browser QA.')
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    frontend = Path(frontend or ROOT/'frontend/dist').resolve()
    ledger = {'schema_version': 1, 'job_id': uuid.uuid4().hex, 'state': 'initializing',
              'created_at': datetime.now(timezone.utc).isoformat(), 'pid': os.getpid(),
              'scope': 'Visibly synthetic browser software QA; no golf accuracy, human labels or model inference.',
              'frontend_sha256': demo.frontend_fingerprints(frontend), 'server_attempts': [],
              'training_performed': False, 'inference_performed': False,
              'normal_model_available': False, 'advice': []}
    scripts = [Path(__file__), ROOT/'scripts/browser_playback.mjs', ROOT/'scripts/demo_local.py']
    ledger['source_sha256'] = {str(p): demo.sha(p) for p in scripts}
    demo._json(output/'run.json', ledger)
    started = time.monotonic()
    try:
        fixture = output/'synthetic-software-only.mp4'
        rows, images = demo.create_fixture(fixture)
        ledger.update(native_frames=rows, fixture_sha256=demo.sha(fixture))
        with demo.own_server(output, frontend, ledger, started+180) as http:
            first = demo.upload_and_wait(http, fixture, 'SYNTHETIC playback QA.mp4')
            second = demo.upload_and_wait(http, fixture, 'SYNTHETIC switch QA.mp4')
            saved = http.request('PUT', '/api/analyses/'+first['id']+'/events', json={
                'expected_revision': 0, 'events': [{'name': 'Address', 'frame_index': 0},
                {'name': 'Top', 'frame_index': 4}, {'name': 'Impact', 'frame_index': 6}]}).json()
            info = {'base_url': str(http.client.base_url).rstrip('/'), 'first': saved, 'second': second,
                    'fixture': str(fixture), 'expected_rgb': [im[160, 25].tolist() for im in images]}
            demo._json(output/'browser-input.json', info)
            command = [node, str(ROOT/'scripts/browser_playback.mjs'), '--module', str(module),
                       '--channel', channel, '--input', str(output/'browser-input.json'), '--output', str(output)]
            with (output/'browser.log').open('xb') as log:
                process = subprocess.Popen(command, cwd=ROOT, start_new_session=True,
                                           stdout=log, stderr=subprocess.STDOUT)
                try:
                    process.wait(timeout=max(1, started+175-time.monotonic()))
                finally:
                    demo.stop_owned(process)
            demo.require(process.returncode == 0, 'Browser QA failed; inspect browser.log.')
            proof = json.loads((output/'browser-result.json').read_text())
            demo.require(proof['state'] == 'completed', 'Browser result is incomplete.')
            report = http.request('GET', '/api/analyses/'+first['id']+'/report').content
            downloaded = (output/'downloaded-report.html').read_bytes()
            demo.require(downloaded == report, 'Downloaded report bytes differ from current authenticated HTTP report.')
            latest = http.request('GET', '/api/analyses/'+first['id']).json()
            demo.require([(e['name'], e['frame_index']) for e in latest['events']] ==
                         [('Address', 0), ('Top', 5), ('Impact', 6)], 'Browser marks/correction differ.')
            demo.require(latest['annotation_revision'] == 2 and len(latest['annotation_history']) == 2,
                         'Browser correction history differs.')
            encoded = re.findall(rb'src="data:image/png;base64,([^"]+)"', downloaded)
            demo.require(len(encoded) == 3, 'Report must retain exactly three canonical marked images.')
            for raw, index in zip(encoded, (0, 5, 6)):
                demo.require(np.array_equal(demo.png_rgb(base64.b64decode(raw, validate=True)), images[index]),
                             'Downloaded report image differs from source decode.')
            for sample in proof['canvas_samples']:
                observed = np.asarray(sample['rgb'], dtype=float)
                distances = [float(np.max(np.abs(observed-im[160, 25]))) for im in images]
                demo.require(int(np.argmin(distances)) == sample['expected_frame'] and min(distances) <= 5,
                             'Synthetic browser frame identification differs; do not claim clock correspondence.')
            demo.require(latest['model']['status'] == 'unavailable' and not latest['advice'] and not latest['observations'],
                         'Browser QA must not promote coaching/model gates.')
            http.request('GET', '/api/analyses/'+second['id'], 404)
            ledger.update(checks=proof, report_sha256=hashlib.sha256(report).hexdigest(),
                          canonical_report_images_exact_rgb=3, annotation_revision=2,
                          annotation_history_count=2, second_upload_deleted=True)
        demo.require(demo.frontend_fingerprints(frontend) == ledger['frontend_sha256'], 'Frontend changed during QA.')
        demo.require(all(demo.sha(p) == h for p, h in ledger['source_sha256'].items()), 'QA source changed during execution.')
        ledger.update(state='completed', completed_at=datetime.now(timezone.utc).isoformat(),
                      elapsed_seconds=time.monotonic()-started,
                      scope_limits=['One synthetic H264/VFR fixture and one browser; not arbitrary-container clock equivalence',
                                    'No audio/rotation/pose/model reliability, human labels or coaching validation'])
        demo._json(output/'run.json', ledger)
        return ledger
    except BaseException as exc:
        ledger.update(state='failed', error=f'{type(exc).__name__}: {exc}')
        demo._json(output/'run.json', ledger)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--playwright-module', type=Path, required=True)
    parser.add_argument('--channel', choices=['msedge', 'chrome', 'chromium'], default='msedge')
    parser.add_argument('--frontend-dir', type=Path, default=ROOT/'frontend/dist')
    args = parser.parse_args()
    try:
        result = run_browser_demo(args.output, args.playwright_module, args.channel, args.frontend_dir)
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        parser.exit(2, f'Local browser QA unavailable or failed: {exc}\n')
    print(json.dumps({'state': result['state'], 'job_id': result['job_id'], 'normal_model_available': False}))


if __name__ == '__main__':
    main()
