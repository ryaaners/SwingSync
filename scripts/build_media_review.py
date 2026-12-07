"""Build a self-contained, source-only offline event review pack (no inference)."""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MAX_CLIPS = 24
MAX_TOTAL_BYTES = 1024 * 1024 * 1024
MAX_TOTAL_FRAMES = 18000
MAX_PREVIEW_BYTES = 512 * 1024 * 1024
EVENTS = ['Address', 'Toe-up', 'Mid-backswing', 'Top', 'Mid-downswing', 'Impact', 'Mid-follow-through', 'Finish']


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def safe_json(value):
    return canonical(value).replace('&', '\\u0026').replace('<', '\\u003c').replace('>', '\\u003e').replace('\u2028', '\\u2028').replace('\u2029', '\\u2029')


def read_json(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('Duplicate JSON key')
            result[key] = value
        return result
    def bad(_):
        raise ValueError('Nonfinite JSON value')
    return json.loads(Path(path).read_text(), object_pairs_hook=unique, parse_constant=bad)


def load_manifest(path):
    path = Path(path).resolve()
    if path.stat().st_size > 1024 * 1024:
        raise ValueError('Manifest exceeds 1MiB')
    data = read_json(path)
    if type(data) is not dict or set(data) != {'schema_version', 'clips', 'protocol_sha256'} or type(data['schema_version']) is not int or data['schema_version'] != 1:
        raise ValueError('Expected manifest schema_version 1, protocol_sha256 and clips')
    if type(data['protocol_sha256']) is not str or not re.fullmatch(r'[0-9a-f]{64}', data['protocol_sha256']):
        raise ValueError('Manifest protocol SHA256 required')
    clips = data['clips']
    if type(clips) is not list or not 1 <= len(clips) <= MAX_CLIPS:
        raise ValueError('Expected 1..24 clips')
    fields = {'id', 'video_path', 'sha256', 'participant_id', 'shot_id', 'source_url', 'license', 'camera_view', 'handedness', 'mirrored', 'club'}
    optional = {'author', 'title', 'license_url', 'changes', 'timestamp_basis'}
    seen, total = set(), 0
    for clip in clips:
        if type(clip) is not dict or not fields <= set(clip) or set(clip) - fields - optional:
            raise ValueError('Clip fields must match the documented manifest exactly')
        if any(type(v) is not str or not v.strip() or len(v) > 4000 for v in clip.values()):
            raise ValueError('Manifest clip values must be nonempty bounded strings')
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,80}', clip['id']) or clip['id'] in seen:
            raise ValueError('Unique safe clip id required')
        seen.add(clip['id'])
        if not re.fullmatch(r'[0-9a-f]{64}', clip['sha256']):
            raise ValueError('Lowercase SHA256 required')
        if clip['camera_view'] not in {'unknown', 'face-on', 'down-the-line', 'other'} or clip['handedness'] not in {'unknown', 'left', 'right'} or clip['mirrored'] not in {'unknown', 'yes', 'no'}:
            raise ValueError('Unsupported provenance declaration')
        video = (path.parent / clip['video_path']).resolve()
        if not video.is_file() or video.suffix.lower() not in {'.mp4', '.mov', '.webm', '.avi'}:
            raise ValueError('Supported local source file required')
        if not 0 < video.stat().st_size <= 150 * 1024 * 1024:
            raise ValueError('Source exceeds 150MiB or is empty')
        total += video.stat().st_size
        clip['video_path'] = str(video)
    if total > MAX_TOTAL_BYTES:
        raise ValueError('Batch exceeds 1GiB source budget')
    return data


def run_child(code, *arguments):
    result = subprocess.run([sys.executable, '-c', code, *map(str, arguments)], cwd=ROOT,
                            capture_output=True, text=True, timeout=45)
    if result.returncode:
        raise ValueError('Bounded native decode failed: ' + result.stderr[-2000:])
    return result.stdout


def inspect(video):
    return json.loads(run_child('from backend.swingsync.research.event_input_contract import inspect_input; import json,sys; print(json.dumps(inspect_input(sys.argv[1]),allow_nan=False))', video))


def frame_inventory(inspection):
    frames = inspection['frames']
    if not 2 <= len(frames) <= 3600 or inspection['frame_count'] != len(frames):
        raise ValueError('Invalid complete frame inventory')
    result, previous, first = [], None, None
    for i, frame in enumerate(frames):
        keys = ('pts', 'time_base_numerator', 'time_base_denominator')
        if frame['frame_index'] != i or any(type(frame[k]) is not int for k in keys):
            raise ValueError('Integer PTS and complete frame indices required')
        pts, num, den = (frame[k] for k in keys)
        if not -(2**63) <= pts < 2**63 or not 0 < num < 2**63 or not 0 < den < 2**63:
            raise ValueError('PTS/timebase outside int64 range')
        exact = pts * Fraction(num, den)
        if previous is not None and exact <= previous:
            raise ValueError('PTS must strictly increase')
        if first is None:
            first = exact
        if not math.isfinite(frame['pts_seconds']) or frame['pts_seconds'] != float(exact):
            raise ValueError('Native seconds disagree with exact PTS')
        result.append({'frame_index': i, **{k: str(frame[k]) for k in keys},
                       'native_seconds': float(exact), 'relative_seconds': float(exact - first),
                       'width': inspection['width'], 'height': inspection['height']})
        previous = exact
    return result


def decode_previews(video, expected, directory):
    """Second full decode independently matches every native PTS and raster row."""
    import av
    from backend.swingsync.research.event_input_contract import FORMATS, _check_geometry
    count, total = 0, 0
    with av.open(str(video), format=FORMATS[Path(video).suffix.lower()], options={'protocol_whitelist': 'file'}) as container:
        if len(container.streams.video) != 1:
            raise ValueError('Second decode stream count changed')
        stream = container.streams.video[0]
        _check_geometry(stream)
        for i, frame in enumerate(container.decode(video=0)):
            if i >= len(expected):
                raise ValueError('Second decode frame inventory drift')
            row = expected[i]
            _check_geometry(stream, frame)
            if (frame.pts is None or frame.time_base is None or
                (str(frame.pts), str(frame.time_base.numerator), str(frame.time_base.denominator), frame.width, frame.height) !=
                (row['pts'], row['time_base_numerator'], row['time_base_denominator'], row['width'], row['height'])):
                raise ValueError('Second decode PTS/raster inventory drift')
            scale = min(1, 960 / max(frame.width, frame.height))
            width, height = max(2, int(frame.width * scale) // 2 * 2), max(2, int(frame.height * scale) // 2 * 2)
            preview = frame.reformat(width=width, height=height, format='yuvj420p')
            preview.pts, preview.time_base = 0, Fraction(1, 1)
            codec = av.CodecContext.create('mjpeg', 'w')
            codec.width, codec.height, codec.pix_fmt, codec.time_base = width, height, 'yuvj420p', Fraction(1, 1)
            raw = b''.join(bytes(p) for p in [*codec.encode(preview), *codec.encode(None)])
            total += len(raw)
            if total > MAX_PREVIEW_BYTES:
                raise ValueError('Preview byte budget exceeded')
            (Path(directory) / f'{i:04d}.jpg').write_bytes(raw)
            count += 1
    if count != len(expected):
        raise ValueError('Second decode incomplete frame inventory')
    return total


def playback_proxy(video, expected, target):
    """Encode every source frame for optional playback, then verify all proxy PTS.

    The unchanged source and its inventory remain authoritative for annotation.
    This deliberately carries no audio and admits only an exact common time base.
    """
    import av
    from backend.swingsync.research.event_input_contract import FORMATS, _check_geometry
    first = expected[0]
    width, height = first['width'], first['height']
    if width % 2 or height % 2:
        raise ValueError('Playback proxy requires even source raster dimensions')
    num, den = first['time_base_numerator'], first['time_base_denominator']
    if any((r['time_base_numerator'], r['time_base_denominator']) != (num, den) for r in expected):
        raise ValueError('Playback proxy requires a constant native time base')
    time_base, origin = Fraction(int(num), int(den)), int(first['pts'])
    count, encoded_bytes = 0, 0
    with av.open(str(video), format=FORMATS[Path(video).suffix.lower()], options={'protocol_whitelist': 'file'}) as source:
        if len(source.streams.video) != 1:
            raise ValueError('Proxy source stream count drift')
        source_stream = source.streams.video[0]
        _check_geometry(source_stream)
        with av.open(str(target), 'w', format='mp4') as destination:
            stream = destination.add_stream('libx264', options={'preset': 'ultrafast', 'crf': '20'})
            stream.width, stream.height, stream.pix_fmt = width, height, 'yuv420p'
            stream.time_base = stream.codec_context.time_base = time_base
            stream.codec_context.sample_aspect_ratio = Fraction(1)
            stream.codec_context.max_b_frames = 0
            def mux(packets):
                nonlocal encoded_bytes
                for packet in packets:
                    encoded_bytes += packet.size
                    if encoded_bytes > 150 * 1024 * 1024:
                        raise ValueError('Playback proxy exceeds 150MiB')
                    destination.mux(packet)
            for i, frame in enumerate(source.decode(video=0)):
                if i >= len(expected):
                    raise ValueError('Proxy source frame count drift')
                _check_geometry(source_stream, frame)
                row = expected[i]
                if frame.pts is None or frame.time_base is None or (
                    str(frame.pts), str(frame.time_base.numerator), str(frame.time_base.denominator), frame.width, frame.height
                ) != (row['pts'], num, den, width, height):
                    raise ValueError('Proxy source PTS/raster drift')
                converted = frame.reformat(width=width, height=height, format='yuv420p')
                converted.pts, converted.time_base = int(row['pts']) - origin, time_base
                mux(stream.encode(converted))
                count += 1
            mux(stream.encode(None))
    if count != len(expected) or Path(target).stat().st_size > 150 * 1024 * 1024:
        raise ValueError('Playback proxy incomplete or exceeds 150MiB')
    mapping = []
    with av.open(str(target), format='mov', options={'protocol_whitelist': 'file'}) as encoded:
        if len(encoded.streams.video) != 1 or len(encoded.streams.audio) != 0:
            raise ValueError('Proxy must contain one video stream and no audio')
        stream = encoded.streams.video[0]
        _check_geometry(stream)
        for i, frame in enumerate(encoded.decode(video=0)):
            _check_geometry(stream, frame)
            if i >= len(expected) or frame.pts is None or frame.time_base is None or (frame.width, frame.height) != (width, height):
                raise ValueError('Decoded proxy count/raster drift')
            wanted = (int(expected[i]['pts']) - origin) * time_base
            if frame.pts * Fraction(frame.time_base) != wanted:
                raise ValueError('Decoded proxy PTS drift')
            mapping.append({'source_frame_index': i, 'proxy_frame_index': i, 'pts': str(frame.pts),
                            'time_base_numerator': str(frame.time_base.numerator),
                            'time_base_denominator': str(frame.time_base.denominator),
                            'relative_seconds': float(wanted)})
    if len(mapping) != len(expected):
        raise ValueError('Decoded proxy incomplete frame inventory')
    return {'sha256': sha(target), 'mapping': mapping, 'codec': 'H264', 'audio_included': False,
            'timestamp_axis': 'source-native-PTS-minus-first-source-PTS', 'reencoded': True,
            'authoritative_for_annotation': False, 'physical_timing_validated': False}


def build(manifest, output, protocol=ROOT / 'experiments/clean-review-v1.json', *, make_playback_proxy=False):
    data = load_manifest(manifest)
    protocol = Path(protocol).resolve()
    if protocol.stat().st_size > 1024 * 1024 or sha(protocol) != data['protocol_sha256']:
        raise ValueError('Protocol SHA256 mismatch or excessive size')
    registered = read_json(protocol)
    if registered.get('review', {}).get('events') != EVENTS:
        raise ValueError('Protocol event definitions differ')
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Output must be a new directory')
    for clip in data['clips']:
        if sha(clip['video_path']) != clip['sha256']:
            raise ValueError('Source SHA256 mismatch before decoding')
    output.mkdir(parents=True, exist_ok=False)
    try:
        shutil.copy2(protocol, output / 'protocol.json')
        if sha(output / 'protocol.json') != data['protocol_sha256']:
            raise ValueError('Protocol SHA256 mismatch after copy')
        clips, total_frames, preview_bytes = [], 0, 0
        for source in data['clips']:
            video = Path(source['video_path'])
            if sha(video) != source['sha256']:
                raise ValueError('Source SHA256 mismatch before copy')
            directory = output / source['id']
            directory.mkdir()
            copied = directory / ('source' + video.suffix.lower())
            shutil.copy2(video, copied)
            if sha(copied) != source['sha256'] or sha(video) != source['sha256']:
                raise ValueError('Source SHA256 mismatch after copy')
            inspected = inspect(copied)
            inventory = frame_inventory(inspected)
            total_frames += len(inventory)
            if total_frames > MAX_TOTAL_FRAMES:
                raise ValueError('Batch exceeds 18000 frame budget')
            inventory_file = directory / 'inventory.json'
            inventory_file.write_text(canonical(inventory))
            previews = directory / 'frames'
            previews.mkdir()
            native = 'import sys; from pathlib import Path; sys.path.insert(0,sys.argv[1]); from scripts.build_media_review import decode_previews,read_json; print(decode_previews(sys.argv[2],read_json(sys.argv[3]),sys.argv[4]))'
            preview_bytes += int(run_child(native, ROOT, copied, inventory_file, previews).strip())
            if preview_bytes > MAX_PREVIEW_BYTES:
                raise ValueError('Batch preview byte budget exceeded')
            proxy = None
            if make_playback_proxy:
                proxy_path = directory / 'playback.mp4'
                code = 'import sys,json; sys.path.insert(0,sys.argv[1]); from scripts.build_media_review import playback_proxy,read_json; print(json.dumps(playback_proxy(sys.argv[2],read_json(sys.argv[3]),sys.argv[4]),allow_nan=False))'
                proxy = json.loads(run_child(code, ROOT, copied, inventory_file, proxy_path))
                proxy['video'] = f'{source["id"]}/playback.mp4'
                if sha(proxy_path) != proxy['sha256']:
                    raise ValueError('Playback proxy SHA256 drift')
            if sha(video) != source['sha256'] or sha(copied) != source['sha256']:
                raise ValueError('Source SHA256 mismatch after second decode/proxy')
            clip = {k: v for k, v in source.items() if k != 'video_path'}
            clip.update(video=f'{source["id"]}/{copied.name}', preview_directory=f'{source["id"]}/frames',
                        inventory_sha256=sha(inventory_file), frames=inventory,
                        duration_seconds=inspected['duration_seconds'], duration_method=inspected['duration_method'],
                        coded_width=inspected['width'], coded_height=inspected['height'], playback_proxy=proxy)
            clips.append(clip)
        pack = {'schema_version': 1, 'purpose': 'source-only-manual-event-review', 'events': EVENTS, 'clips': clips,
                'software_only': True, 'model_outputs_included': False, 'pose_outputs_included': False,
                'independent_expert_gold': False, 'preview_max_long_edge': 960,
                'builder_sha256': sha(__file__), 'protocol_sha256': data['protocol_sha256']}
        pack['pack_id'] = hashlib.sha256(canonical(pack).encode()).hexdigest()
        (output / 'pack.json').write_text(canonical(pack))
        if sha(protocol) != data['protocol_sha256']:
            raise ValueError('Protocol changed during build')
        (output / 'index.html').write_text(HTML.replace('__PACK_JSON__', safe_json(pack)))
        return {'pack_id': pack['pack_id'], 'clips': len(clips), 'frames': total_frames, 'preview_bytes': preview_bytes, 'output': str(output)}
    except BaseException:
        # This directory was created exclusively by this invocation. Never touch an existing output.
        shutil.rmtree(output)
        raise


HTML = r'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SwingSync source event review</title><style>
body{font:16px system-ui;max-width:1200px;margin:auto;padding:20px;background:#f5f6f8;color:#18212c}button,input,select,textarea{font:inherit;padding:6px;margin:3px}button{cursor:pointer}fieldset{margin:14px 0;border:1px solid #9da9b5}label{display:inline-block;margin:4px}video{max-width:100%;max-height:280px;background:#111}#frame{max-width:100%;max-height:600px;background:#111}#slider{width:80%}.warn{background:#fff0bf;padding:12px}#status{white-space:pre-wrap}table{border-collapse:collapse;width:100%}td,th{padding:5px;text-align:left;border-bottom:1px solid #cad0d5}pre{white-space:pre-wrap;overflow-wrap:anywhere}textarea{width:90%}input[type=checkbox]{width:20px;height:20px}button:disabled{cursor:default;opacity:.5}
</style><h1>Source-only event review</h1>
<p class="warn">Empty manual event drafts. No model predictions, old labels, pose outputs, measurements or coaching are included. JPEG previews show the entire coded raster, scaled to at most 960 pixels (rounding to even dimensions); lossy previews are for visual event review only, never pose coordinates. Original source video bytes and native presentation timestamps are preserved. Browser playback clocks are not validated against native frames: marking uses only the numbered JPEG frame, never video currentTime.</p>
<p>Session B is a blank same-person repeat, not independent expert gold. Do not consult Session A marks while repeating. Both drafts remain separate; switching never copies marks.</p>
<fieldset><legend>Session and reviewer declarations</legend><label>Session <select id="session"><option>A</option><option>B</option></select></label><label>Reviewer ID <input id="reviewer" maxlength="120" autocomplete="off"></label><br>
<label><input type="checkbox" id="blind">I truthfully confirm this session was completed without consulting model outputs, prior labels, or another session's marks.</label><br>
<label><input type="checkbox" id="reviewed">I reviewed every clip and explicitly recorded each missing event's reason.</label><br>
<label><input type="checkbox" id="saveLocal">Enable optional recovery on this browser/device</label><button id="recover">Recover saved session</button><button id="clearLocal">Delete saved recovery</button><button id="reset">Clear this session draft</button>
<p>Recovery is optional, may be unavailable for local files, and is never loaded automatically. Export JSON to retain your work.</p></fieldset>
<p>Event convention: <a href="https://arxiv.org/html/1903.06528#S3" target="_blank" rel="noopener noreferrer">GolfDB paper, section 3</a>. Address: final still frame before takeaway. Toe-up: backswing shaft level. Mid-backswing: lead arm level. Top: club reverses direction. Mid-downswing: lead arm level. Impact: closest visible club–ball contact frame. Mid-follow-through: shaft level after contact. Finish: just before the ending pose relaxes. Choose the closest visible frame; leave uncertain or absent events empty and explain.</p>
<label>Clip <select id="clip"></select></label><div id="credits"></div><details><summary>Source and recording details</summary><pre id="provenance"></pre></details>
<fieldset><legend>Your visual declarations for this clip (unknown initially; provenance above is unverified)</legend>
<label>Camera <select id="camera"><option>unknown</option><option>face-on</option><option>down-the-line</option><option>other</option></select></label>
<label>Hand <select id="hand"><option>unknown</option><option>right</option><option>left</option></select></label>
<label>Mirrored <select id="mirror"><option>unknown</option><option>yes</option><option>no</option></select></label>
<label>Club <input id="club" value="unknown" maxlength="80"></label><br><label>Clip notes <textarea id="notes" maxlength="4000"></textarea></label></fieldset>
<video id="video" controls preload="metadata"></video><p id="videoNote">Optional original playback. If the browser cannot decode it, use the canonical full-frame previews below.</p>
<p><button id="prev">Previous frame</button><input id="slider" type="range" min="0" value="0"><button id="next">Next frame</button></p><p id="clock"></p><img id="frame" alt="Full coded source frame preview"><p id="imageStatus" role="status"></p>
<table><thead><tr><th>Event</th><th>Mark</th><th>Omission reason (required if unmarked)</th><th>Actions</th></tr></thead><tbody id="events"></tbody></table>
<p><label>Session notes <textarea id="sessionNotes" maxlength="4000"></textarea></label></p>
<button id="draft">Download complete batch DRAFT JSON</button><button id="finalize">Download finalized batch JSON</button><p id="status" role="status"></p>
<script id="pack" type="application/json">__PACK_JSON__</script><script>
'use strict';
const P=JSON.parse(document.getElementById('pack').textContent), $=id=>document.getElementById(id);
function blank(){return {reviewer_id:'',blinding_attested:false,all_clips_reviewed:false,notes:'',clips:P.clips.map(c=>({id:c.id,camera_view:'unknown',handedness:'unknown',mirrored:'unknown',club:'unknown',notes:'',marks:P.events.map(()=>null),omissions:P.events.map(()=>'')}))};}
const sessions={A:blank(),B:blank()};let active='A',ci=0,fi=0,ready=false,token=0;
function state(){return sessions[active];}function draft(){return state().clips[ci];}
function message(s){$('status').textContent=s;}
function persist(){if(!$('saveLocal').checked)return;try{localStorage.setItem('swingsync-review:'+P.pack_id+':'+active,JSON.stringify(state()));}catch(e){message('Recovery storage unavailable. Download JSON to retain this draft.');}}
function validSaved(s){return s&&typeof s.reviewer_id==='string'&&s.reviewer_id.length<=120&&typeof s.blinding_attested==='boolean'&&typeof s.all_clips_reviewed==='boolean'&&typeof s.notes==='string'&&s.notes.length<=4000&&Array.isArray(s.clips)&&s.clips.length===P.clips.length&&s.clips.every((c,i)=>c.id===P.clips[i].id&&['unknown','face-on','down-the-line','other'].includes(c.camera_view)&&['unknown','left','right'].includes(c.handedness)&&['unknown','yes','no'].includes(c.mirrored)&&typeof c.club==='string'&&c.club.length<=80&&typeof c.notes==='string'&&c.notes.length<=4000&&Array.isArray(c.marks)&&c.marks.length===8&&c.marks.every(v=>v===null||(Number.isInteger(v)&&v>=0&&v<P.clips[i].frames.length))&&Array.isArray(c.omissions)&&c.omissions.length===8&&c.omissions.every(v=>typeof v==='string'&&v.length<=1000));}
P.clips.forEach((c,i)=>{const o=document.createElement('option');o.value=i;o.textContent=c.id;$('clip').append(o);});
function drawEvents(){const body=$('events');body.replaceChildren();P.events.forEach((name,i)=>{const tr=document.createElement('tr'),nameCell=document.createElement('td'),mark=document.createElement('td'),reasonCell=document.createElement('td'),actions=document.createElement('td');nameCell.textContent=name;mark.textContent=draft().marks[i]===null?'Unmarked':'Frame '+draft().marks[i];const reason=document.createElement('input');reason.maxLength=1000;reason.value=draft().omissions[i];reason.setAttribute('aria-label',name+' omission reason');reason.oninput=()=>{draft().omissions[i]=reason.value;persist();};reasonCell.append(reason);const b=document.createElement('button');b.textContent='Mark current frame';b.disabled=!ready;b.onclick=()=>{if(!ready)return;draft().marks[i]=fi;draft().omissions[i]='';drawEvents();persist();};const clear=document.createElement('button');clear.textContent='Clear';clear.onclick=()=>{draft().marks[i]=null;drawEvents();persist();};const go=document.createElement('button');go.textContent='Show';go.disabled=draft().marks[i]===null;go.onclick=()=>showFrame(draft().marks[i]);actions.append(b,clear,go);tr.append(nameCell,mark,reasonCell,actions);body.append(tr);});}
function showFrame(index){$('slider').max=P.clips[ci].frames.length-1;fi=Math.max(0,Math.min(P.clips[ci].frames.length-1,index));$('slider').value=fi;ready=false;const mine=++token,c=P.clips[ci],f=c.frames[fi];$('clock').textContent=`Frame ${fi} / ${c.frames.length-1}; native PTS ${f.pts} × ${f.time_base_numerator}/${f.time_base_denominator} = ${f.native_seconds}s; relative ${f.relative_seconds}s; coded ${f.width}×${f.height}`;$('imageStatus').textContent='Loading canonical frame…';const img=document.createElement('img');img.id='frame';img.alt='Full coded source frame preview';$('frame').replaceWith(img);img.onload=()=>{if(mine!==token)return;ready=true;$('imageStatus').textContent='Canonical JPEG frame loaded. Marking enabled.';drawEvents();};img.onerror=()=>{if(mine!==token)return;ready=false;$('imageStatus').textContent='Preview unavailable. Marking disabled.';drawEvents();};img.src=c.preview_directory+'/'+String(fi).padStart(4,'0')+'.jpg';$('prev').disabled=fi===0;$('next').disabled=fi===c.frames.length-1;drawEvents();}
function attribution(c){return Object.fromEntries(['author','title','license_url','changes','timestamp_basis'].filter(k=>k in c).map(k=>[k,c[k]]));}
function credits(c){$('credits').replaceChildren();for(const [label,url] of [['Original source',c.source_url],['License',c.license_url]]){if(typeof url!=='string'||!/^https?:\/\//i.test(url))continue;const a=document.createElement('a');a.textContent=label;a.href=url;a.target='_blank';a.rel='noopener noreferrer';$('credits').append(a,document.createTextNode(' '));}}
function render(){const c=P.clips[ci],d=draft(),s=state();$('reviewer').value=s.reviewer_id;$('blind').checked=s.blinding_attested;$('reviewed').checked=s.all_clips_reviewed;$('sessionNotes').value=s.notes;$('camera').value=d.camera_view;$('hand').value=d.handedness;$('mirror').value=d.mirrored;$('club').value=d.club;$('notes').value=d.notes;$('provenance').textContent=JSON.stringify({source_id:c.id,attribution:attribution(c),participant_id:c.participant_id,shot_id:c.shot_id,source_url:c.source_url,license:c.license,sha256:c.sha256,inventory_sha256:c.inventory_sha256,playback_proxy:c.playback_proxy?{video:c.playback_proxy.video,sha256:c.playback_proxy.sha256,reencoded:true,authoritative_for_annotation:false}:null,provenance_declarations:{camera_view:c.camera_view,handedness:c.handedness,mirrored:c.mirrored,club:c.club},declarations_empirically_validated:false},null,2);credits(c);$('video').pause();$('video').src=c.playback_proxy?c.playback_proxy.video:c.video;$('videoNote').textContent=c.playback_proxy?'H264 playback copy: reencoded, no audio, all source frames preserved; timestamps start at zero and are mapped in pack.json. Original source retained. Playback is not annotation or physical-timing evidence.':'Optional unchanged original playback. If the browser cannot decode it, use canonical full-frame previews below.';showFrame(0);}
$('session').onchange=()=>{active=$('session').value;message('Separate session '+active+' opened. No marks copied.');render();};$('clip').onchange=()=>{ci=Number($('clip').value);render();};$('slider').oninput=()=>showFrame(Number($('slider').value));$('prev').onclick=()=>showFrame(fi-1);$('next').onclick=()=>showFrame(fi+1);
for(const [id,key] of [['reviewer','reviewer_id'],['sessionNotes','notes']])$(id).oninput=()=>{state()[key]=$(id).value;persist();};for(const [id,key] of [['blind','blinding_attested'],['reviewed','all_clips_reviewed']])$(id).onchange=()=>{state()[key]=$(id).checked;persist();};for(const [id,key] of [['camera','camera_view'],['hand','handedness'],['mirror','mirrored'],['club','club'],['notes','notes']])$(id).oninput=()=>{draft()[key]=$(id).value;persist();};
$('saveLocal').onchange=persist;$('recover').onclick=()=>{try{const raw=localStorage.getItem('swingsync-review:'+P.pack_id+':'+active);if(!raw){message('No saved recovery for this pack and session.');return;}const s=JSON.parse(raw);if(!validSaved(s))throw Error('Invalid recovery');if(!confirm('Replace only this session with its saved recovery?'))return;sessions[active]=s;render();message('Recovered this session only. Verify declarations before export.');}catch(e){message('Recovery unavailable or invalid. Current draft preserved.');}};
$('clearLocal').onclick=()=>{try{localStorage.removeItem('swingsync-review:'+P.pack_id+':'+active);message('Deleted saved recovery for this session. In-memory draft preserved.');}catch(e){message('Storage unavailable.');}};$('reset').onclick=()=>{if(!confirm('Clear all marks and declarations in this session?'))return;sessions[active]=blank();persist();render();message('This session draft cleared.');};
function issues(){const s=state(),out=[];if(!s.reviewer_id.trim())out.push('Reviewer ID missing');if(!s.blinding_attested)out.push('Truthful blinding attestation missing');if(!s.all_clips_reviewed)out.push('All-clips review attestation missing');s.clips.forEach(c=>{let previous=-1;c.marks.forEach((v,i)=>{if(v===null){if(!c.omissions[i].trim())out.push(c.id+': omission reason missing for '+P.events[i]);}else{if(v<=previous)out.push(c.id+': duplicate/backward event order at '+P.events[i]);previous=v;}});});return out;}
function exportBatch(finalize){const problems=issues();if(finalize&&problems.length){message('Finalization refused; download a DRAFT or resolve:\n'+problems.join('\n'));return;}const s=state(),result={schema_version:1,kind:'swingsync-source-event-review',status:finalize?'FINALIZED':'DRAFT',pack_id:P.pack_id,protocol_sha256:P.protocol_sha256,session_id:active,repeat_design:'same-person-repeat-not-independent-expert-gold',reviewer_id:s.reviewer_id,blinding_attested:s.blinding_attested,all_clips_reviewed:s.all_clips_reviewed,session_notes:s.notes,exported_at:new Date().toISOString(),validation_issues:problems,independent_expert_gold:false,model_blinding_attested:s.blinding_attested,clips:P.clips.map((c,i)=>{const d=s.clips[i];return {source:{id:c.id,attribution:attribution(c),participant_id:c.participant_id,shot_id:c.shot_id,source_url:c.source_url,license:c.license,sha256:c.sha256,inventory_sha256:c.inventory_sha256,playback_proxy:c.playback_proxy?{video:c.playback_proxy.video,sha256:c.playback_proxy.sha256,reencoded:true,authoritative_for_annotation:false}:null,video:c.video,coded_width:c.coded_width,coded_height:c.coded_height,frame_count:c.frames.length,provenance_declarations:{camera_view:c.camera_view,handedness:c.handedness,mirrored:c.mirrored,club:c.club}},review_declarations:{camera_view:d.camera_view,handedness:d.handedness,mirrored:d.mirrored,club:d.club,empirically_validated:false},notes:d.notes,events:P.events.map((name,e)=>({name,frame:d.marks[e]===null?null:c.frames[d.marks[e]],omission_reason:d.marks[e]===null?d.omissions[e]:null}))};})};const blob=new Blob([JSON.stringify(result,null,2)],{type:'application/json'}),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='swingsync-review-'+P.pack_id.slice(0,12)+'-session-'+active+'-'+result.status.toLowerCase()+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);message(result.status+' batch exported. '+problems.length+' outstanding validation issues.');}
$('draft').onclick=()=>exportBatch(false);$('finalize').onclick=()=>exportBatch(true);render();
</script></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, default=ROOT / 'experiments/clean-review-v1.json')
    parser.add_argument('--playback-proxy', action='store_true', help='Also create and verify a reencoded silent H264 playback copy; source frames remain authoritative')
    args = parser.parse_args()
    try:
        result = build(args.manifest, args.output, args.protocol, make_playback_proxy=args.playback_proxy)
    except (OSError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired) as exc:
        parser.exit(2, f'Media review pack unavailable: {exc}\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
