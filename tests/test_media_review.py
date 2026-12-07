"""Source-only software fixtures, never human reference or accuracy evidence."""
import ast
from fractions import Fraction
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

from scripts import build_media_review as review


@pytest.fixture
def video(tmp_path):
    import av
    import numpy as np
    path = tmp_path / 'synthetic.mp4'
    with av.open(str(path), 'w') as container:
        stream = container.add_stream('libx264', rate=30)
        stream.width, stream.height, stream.pix_fmt = 96, 64, 'yuv420p'
        stream.time_base = stream.codec_context.time_base = Fraction(1, 1000)
        stream.codec_context.sample_aspect_ratio = Fraction(1)
        for i, tick in enumerate((5000, 5034, 5110, 5160, 5210, 5320, 5410, 5500, 5600)):
            pixels = np.zeros((64, 96, 3), dtype=np.uint8)
            pixels[:, :, i % 3] = 100 + i * 12
            frame = av.VideoFrame.from_ndarray(pixels, format='rgb24')
            frame.pts, frame.time_base = tick, Fraction(1, 1000)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


@pytest.fixture
def source(tmp_path, video):
    protocol = tmp_path / 'protocol.json'
    protocol.write_text(json.dumps({'review': {'events': review.EVENTS}}))
    manifest = tmp_path / 'manifest.json'
    data = {'schema_version': 1, 'protocol_sha256': review.sha(protocol), 'clips': [{
        'id': 'synthetic', 'video_path': video.name, 'sha256': review.sha(video),
        'participant_id': 'software-fixture', 'shot_id': 'software-shot',
        'source_url': 'https://example.org/synthetic', 'license': 'Synthetic software fixture',
        'camera_view': 'unknown', 'handedness': 'right', 'mirrored': 'unknown', 'club': 'unknown',
        'author': 'Fixture author', 'title': 'Fixture title', 'license_url': 'https://example.org/license',
        'timestamp_basis': 'source', 'changes': 'No video modifications',
    }]}
    manifest.write_text(json.dumps(data))
    return manifest, protocol, data


def test_real_bounded_double_decode_self_contained_pack(source, tmp_path, video):
    import av
    manifest, protocol, data = source
    target = tmp_path / 'pack'
    result = review.build(manifest, target, protocol)
    assert result['frames'] == 9 and result['clips'] == 1
    pack = json.loads((target / 'pack.json').read_text())
    clip = pack['clips'][0]
    copied = target / clip['video']
    assert review.sha(copied) == data['clips'][0]['sha256']
    assert copied.stat().st_mtime_ns == video.stat().st_mtime_ns
    assert (target / 'protocol.json').read_bytes() == protocol.read_bytes()
    assert pack['protocol_sha256'] == review.sha(protocol)
    actual = review.frame_inventory(review.inspect(video))
    assert clip['frames'] == actual
    assert actual[0]['native_seconds'] == 5 and actual[0]['relative_seconds'] == 0
    assert actual[-1]['relative_seconds'] == pytest.approx(.6)
    assert len({round(actual[i+1]['relative_seconds']-actual[i]['relative_seconds'], 3) for i in range(8)}) > 1
    for i in range(9):
        with av.open(str(target / clip['preview_directory'] / f'{i:04d}.jpg')) as image:
            decoded = list(image.decode(video=0))
        assert len(decoded) == 1 and (decoded[0].width, decoded[0].height) == (96, 64)
    html = (target / 'index.html').read_text()
    assert 'No model predictions' in html and 'Browser playback clocks are not validated' in html
    assert 'just before the ending pose relaxes' in html
    assert 'https://arxiv.org/html/1903.06528#S3' in html
    assert 'video_path' not in pack['clips'][0]
    assert not pack['model_outputs_included'] and not pack['pose_outputs_included']


def test_unsafe_sha_refused_before_decoder_or_output(source, tmp_path, monkeypatch):
    manifest, protocol, data = source
    data['clips'][0]['sha256'] = '0' * 64
    manifest.write_text(json.dumps(data))
    monkeypatch.setattr(review, 'inspect', lambda _: pytest.fail('Decoded unsafe SHA'))
    target = tmp_path / 'pack'
    with pytest.raises(ValueError, match='SHA256 mismatch'):
        review.build(manifest, target, protocol)
    assert not target.exists()


def test_protocol_drift_and_existing_output_refused(source, tmp_path):
    manifest, protocol, _ = source
    protocol.write_text(protocol.read_text() + '\n')
    target = tmp_path / 'pack'
    with pytest.raises(ValueError, match='Protocol SHA256'):
        review.build(manifest, target, protocol)
    assert not target.exists()
    protocol.write_text(protocol.read_text().rstrip())
    target.mkdir()
    witness = target / 'keep.txt'
    witness.write_text('user data')
    with pytest.raises(FileExistsError):
        review.build(manifest, target, protocol)
    assert witness.read_text() == 'user data'


def test_second_decode_checks_all_pts_and_full_raster(video, tmp_path):
    rows = review.frame_inventory(review.inspect(video))
    rows[5]['pts'] = str(int(rows[5]['pts']) + 1)
    previews = tmp_path / 'previews'
    previews.mkdir()
    with pytest.raises(ValueError, match='PTS/raster inventory drift'):
        review.decode_previews(video, rows, previews)
    assert len(list(previews.iterdir())) == 5
    rows = review.frame_inventory(review.inspect(video))
    rows[0]['width'] += 1
    with pytest.raises(ValueError, match='PTS/raster inventory drift'):
        review.decode_previews(video, rows, previews)
    rows = review.frame_inventory(review.inspect(video))[:-1]
    with pytest.raises(ValueError, match='frame inventory drift'):
        review.decode_previews(video, rows, previews)
    rows = review.frame_inventory(review.inspect(video))
    rows.append(rows[-1])
    with pytest.raises(ValueError, match='incomplete frame inventory'):
        review.decode_previews(video, rows, previews)


def test_source_drift_after_decode_removes_only_owned_output(source, tmp_path, video, monkeypatch):
    manifest, protocol, _ = source
    real = review.run_child
    def child(code, *args):
        result = real(code, *args)
        if 'decode_previews' in code:
            video.write_bytes(video.read_bytes() + b'SOURCE DRIFT')
        return result
    monkeypatch.setattr(review, 'run_child', child)
    target = tmp_path / 'pack'
    with pytest.raises(ValueError, match='SHA256 mismatch after second decode'):
        review.build(manifest, target, protocol)
    assert not target.exists() and manifest.exists()


def test_integer_pts_over_javascript_safe_range_are_decimal_strings():
    pts = 2**53 + 1
    rows = [{'frame_index': i, 'pts': pts + i*100, 'time_base_numerator': 1,
             'time_base_denominator': 10**12, 'pts_seconds': float(Fraction(pts + i*100, 10**12))}
            for i in range(2)]
    result = review.frame_inventory({'frames': rows, 'width': 96, 'height': 64, 'frame_count': 2})
    roundtrip = json.loads(review.safe_json(result))
    assert roundtrip[0]['pts'] == str(2**53+1)
    assert roundtrip[1]['pts'] == str(2**53+101)
    assert roundtrip[0]['time_base_numerator'] == '1'
    assert roundtrip[0]['time_base_denominator'] == '1000000000000'


def test_native_children_have_hard_45_second_timeout(monkeypatch):
    def run(command, **kwargs):
        assert kwargs['timeout'] == 45 and kwargs['capture_output'] and kwargs['cwd'] == review.ROOT
        assert command[0] == sys.executable and command[1] == '-c'
        raise subprocess.TimeoutExpired(command, 45)
    monkeypatch.setattr(review.subprocess, 'run', run)
    with pytest.raises(subprocess.TimeoutExpired):
        review.inspect(Path('source.mp4'))


def test_json_embedding_escapes_html_and_js_separators():
    value = {'title': '</script><img src=x onerror=alert(1)>&\u2028\u2029'}
    escaped = review.safe_json(value)
    assert '<' not in escaped and '>' not in escaped and '&' not in escaped
    assert '\u2028' not in escaped and '\u2029' not in escaped
    assert json.loads(escaped) == value


def test_no_model_imports_and_help_needs_no_optional_runtime(tmp_path):
    source = Path(review.__file__).read_text()
    tree = ast.parse(source)
    imported = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.append(node.module or '')
    assert all(not any(x in name for x in ('torch', 'mediapipe', 'sklearn', 'event_model', 'pose_runtime')) for name in imported)
    assert 'event_input_contract' in source and 'model_outputs_consulted_claimed' not in source
    result = subprocess.run([sys.executable, review.__file__, '--help'], cwd=tmp_path,
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 0 and '--manifest' in result.stdout and '--protocol' in result.stdout


def test_javascript_blank_sessions_recovery_chronology_and_truthful_exports(tmp_path):
    node = shutil.which('node')
    if not node:
        pytest.skip('Optional Node runtime unavailable')
    names = ['blank', 'validSaved', 'issues', 'attribution', 'exportBatch']
    functions = '\n'.join(re.search(r'^function '+name+r'\(.*$', review.HTML, re.M).group() for name in names)
    pack = {'pack_id': 'fixture', 'protocol_sha256': 'p'*64, 'events': review.EVENTS,
            'clips': [{'id': 'fixture', 'frames': [{'frame_index': i, 'pts': str(2**53+i)} for i in range(12)]}]}
    harness = '''
const assert=require('node:assert/strict');
const sessions={A:blank(),B:blank()};let active='A',saved=null,notice='';
function state(){return sessions[active];}function message(s){notice=s;}
const document={createElement:()=>({click(){}})};
const URL={createObjectURL:()=> 'fixture',revokeObjectURL(){}};
const Blob=class {constructor(parts){saved=JSON.parse(parts[0]);}};
function setTimeout(f){f();}
assert.equal(state().reviewer_id,'');assert.equal(state().blinding_attested,false);
assert.equal(state().all_clips_reviewed,false);
assert(state().clips[0].marks.every(x=>x===null));assert.equal(state().clips[0].camera_view,'unknown');
assert.equal(state().clips[0].handedness,'unknown');assert.equal(state().clips[0].mirrored,'unknown');
assert(validSaved(state()));
sessions.A.clips[0].marks[0]=0;assert(sessions.B.clips[0].marks.every(x=>x===null));
exportBatch(false);assert.equal(saved.status,'DRAFT');assert.equal(saved.blinding_attested,false);
assert.equal(saved.model_blinding_attested,false);assert(!('model_outputs_consulted_claimed' in saved));
assert.equal(saved.clips[0].events[0].frame.pts,'9007199254740992');
assert.equal(saved.protocol_sha256,P.protocol_sha256);
saved=null;exportBatch(true);assert.equal(saved,null);assert(notice.includes('Finalization refused'));
state().reviewer_id='reviewer';state().blinding_attested=true;state().all_clips_reviewed=true;
state().clips[0].marks=[0,1,2,3,4,5,6,7];assert.deepEqual(issues(),[]);
exportBatch(true);assert.equal(saved.status,'FINALIZED');
state().clips[0].marks[4]=3;saved=null;exportBatch(true);assert.equal(saved,null);assert(notice.includes('duplicate/backward'));
state().clips[0].marks[4]=2;assert(issues().some(x=>x.includes('duplicate/backward')));
state().clips[0].marks[4]=null;assert(issues().some(x=>x.includes('omission reason')));
state().clips[0].omissions[4]='Not visible';assert.deepEqual(issues(),[]);exportBatch(true);
assert.equal(saved.clips[0].events[4].frame,null);assert.equal(saved.clips[0].events[4].omission_reason,'Not visible');
const bad=JSON.parse(JSON.stringify(state()));bad.clips[0].marks[0]=1000;assert(!validSaved(bad));
active='B';assert.equal(state().reviewer_id,'');assert(state().clips[0].marks.every(x=>x===null));
'''
    script = tmp_path / 'review-test.cjs'
    script.write_text('const P='+json.dumps(pack)+';\n'+functions+'\n'+harness)
    result = subprocess.run([node, str(script)], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr


def test_optional_proxy_preserves_all_nonzero_vfr_relative_pts_and_source_bytes(source, tmp_path, video):
    import av
    manifest, protocol, _ = source
    original = review.sha(video)
    target = tmp_path / 'proxy-pack'
    review.build(manifest, target, protocol, make_playback_proxy=True)
    pack = json.loads((target / 'pack.json').read_text())
    clip = pack['clips'][0]
    proxy = clip['playback_proxy']
    assert review.sha(video) == review.sha(target / clip['video']) == original
    assert proxy['sha256'] == review.sha(target / proxy['video'])
    assert proxy['reencoded'] and not proxy['authoritative_for_annotation'] and not proxy['audio_included']
    assert not proxy['physical_timing_validated']
    assert len(proxy['mapping']) == len(clip['frames']) == 9
    expected = []
    for row in clip['frames']:
        expected.append(int(row['pts']) * Fraction(int(row['time_base_numerator']), int(row['time_base_denominator'])))
    origin = expected[0]
    assert origin == 5
    with av.open(str(target / proxy['video'])) as container:
        assert len(container.streams.video) == 1 and len(container.streams.audio) == 0
        assert container.streams.video[0].codec_context.name == 'h264'
        frames = list(container.decode(video=0))
    assert len(frames) == 9
    for i, (frame, row) in enumerate(zip(frames, proxy['mapping'])):
        assert (frame.width, frame.height) == (96, 64)
        assert frame.pts * Fraction(frame.time_base) == expected[i] - origin
        assert int(row['pts']) * Fraction(int(row['time_base_numerator']), int(row['time_base_denominator'])) == expected[i] - origin
        assert row['source_frame_index'] == row['proxy_frame_index'] == i
    assert [row['relative_seconds'] for row in proxy['mapping']] == [row['relative_seconds'] for row in clip['frames']]
    html = (target / 'index.html').read_text()
    assert 'H264 playback copy: reencoded, no audio' in html
    assert 'Playback is not annotation or physical-timing evidence' in html


def test_proxy_refuses_odd_raster_or_mixed_time_bases_before_encoding(video, tmp_path):
    rows = review.frame_inventory(review.inspect(video))
    rows[0]['width'] = 95
    target = tmp_path / 'proxy.mp4'
    with pytest.raises(ValueError, match='even source raster'):
        review.playback_proxy(video, rows, target)
    assert not target.exists()
    rows = review.frame_inventory(review.inspect(video))
    rows[1]['time_base_denominator'] = '12345'
    with pytest.raises(ValueError, match='constant native time base'):
        review.playback_proxy(video, rows, target)
    assert not target.exists()
