"""Optional browser QA admission checks; no browser, model or external tool runs."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.demo_browser import run_browser_demo

ROOT = Path(__file__).resolve().parents[1]


def test_help_is_standalone_without_optional_browser_runtime(tmp_path):
    result = subprocess.run([sys.executable, str(ROOT/'scripts/demo_browser.py'), '--help'],
                            cwd=tmp_path, capture_output=True, text=True, timeout=10)
    assert result.returncode == 0
    assert '--playwright-module' in result.stdout and '--output' in result.stdout


def test_unknown_tool_version_refused_before_creating_output(tmp_path):
    module = tmp_path/'module'
    module.mkdir()
    (module/'package.json').write_text(json.dumps({'name': 'playwright', 'version': '0.0.0'}))
    target = tmp_path/'qa'
    with pytest.raises(ValueError, match='exact optional Playwright'):
        run_browser_demo(target, module)
    assert not target.exists()


def test_existing_output_never_overwritten_or_browser_launched(tmp_path, monkeypatch):
    module = tmp_path/'module'
    module.mkdir()
    (module/'package.json').write_text(json.dumps({'name': 'playwright', 'version': '1.62.1'}))
    target = tmp_path/'qa'
    target.mkdir()
    witness = target/'prior-evidence.txt'
    witness.write_bytes(b'preserve existing QA evidence')
    monkeypatch.setattr('scripts.demo_browser.shutil.which', lambda _: '/synthetic-no-launch-node')
    monkeypatch.setattr('scripts.demo_browser.subprocess.Popen', lambda *a, **k: pytest.fail('Launched a browser'))
    with pytest.raises(FileExistsError):
        run_browser_demo(target, module)
    assert witness.read_bytes() == b'preserve existing QA evidence'
    assert sorted(p.name for p in target.iterdir()) == ['prior-evidence.txt']
