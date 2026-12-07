#!/usr/bin/env python3
"""Acquire the fixed CC0 MultiSenseGolf review pilot without whole ZIP downloads."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import struct
import subprocess
import sys
import urllib.request
import zipfile
import zlib


API = 'https://dataverse.harvard.edu/api/'
METADATA = API + 'datasets/:persistentId/?persistentId=doi:10.7910/DVN/LCCLLW'
PILOT = ('P01.zip', 'P02.zip', 'P07.zip', 'P09.zip', 'P10.zip', 'P17_1.zip')
TARGETS = ('Swing01/Front_View/RGB_Video.mp4', 'Swing01/Front_View/Front_View_Timestamps.csv')
MAX_RANGE = 32 * 1024 * 1024
DEFAULT_PROTOCOL = Path(__file__).resolve().parents[1] / 'experiments' / 'clean-review-v1.json'


def sha(data):
    return hashlib.sha256(data).hexdigest()


class Downloader:
    def __init__(self, opener=urllib.request.urlopen):
        self.opener = opener
        self.ranges = []

    def fetch(self, url, limit, byte_range=None, total=None):
        if not 0 < limit <= MAX_RANGE:
            raise ValueError('Invalid bounded response limit')
        headers = {'User-Agent': 'SwingSync-local-review/1.0', 'Accept-Encoding': 'identity'}
        if byte_range is not None:
            start, end = byte_range
            if not 0 <= start <= end or end - start + 1 != limit:
                raise ValueError('Invalid range')
            headers['Range'] = f'bytes={start}-{end}'
        request = urllib.request.Request(url, headers=headers)
        with self.opener(request, timeout=45) as response:
            if response.headers.get('Content-Encoding', 'identity') != 'identity':
                raise ValueError('Encoded HTTP body refused')
            if byte_range is not None:
                expected = f'bytes {start}-{end}/{total}'
                if response.status != 206 or response.headers.get('Content-Range') != expected:
                    raise ValueError('HTTP range status/offset/count/total mismatch')
            elif response.status != 200:
                raise ValueError('HTTP metadata status mismatch')
            data = response.read(limit + 1)
            if len(data) > limit or (byte_range is not None and len(data) != limit):
                raise ValueError('HTTP body size mismatch')
        if byte_range is not None:
            self.ranges.append({'url': url, 'start': start, 'end': end, 'total': total,
                                'bytes': len(data), 'sha256': sha(data)})
        return data


def parse_directory(data, expected_count):
    entries = {}
    offset = 0
    while offset < len(data):
        if data[offset:offset + 4] != b'PK\x01\x02' or offset + 46 > len(data):
            raise ValueError('Malformed central directory')
        v = struct.unpack_from('<4s6H3I5H2I', data, offset)
        flags, method, crc, compressed, size = v[3], v[4], v[7], v[8], v[9]
        nl, el, cl, disk, local_offset = v[10], v[11], v[12], v[13], v[16]
        end = offset + 46 + nl + el + cl
        if end > len(data) or disk or max(compressed, size, local_offset) == 0xffffffff:
            raise ValueError('Truncated, split or ZIP64 member refused')
        raw_name = data[offset + 46:offset + 46 + nl]
        name = raw_name.decode('utf-8' if flags & 0x800 else 'cp437')
        path = PurePosixPath(name)
        if (not name or path.is_absolute() or '..' in path.parts or '\\' in name
                or '\x00' in name or name in entries):
            raise ValueError('Unsafe or duplicate ZIP path')
        entries[name] = {'name': name, 'flags': flags, 'method': method, 'crc32': crc,
                         'compressed_bytes': compressed, 'size_bytes': size,
                         'local_offset': local_offset, 'raw_name': raw_name}
        offset = end
    if len(entries) != expected_count:
        raise ValueError('ZIP directory count mismatch')
    return entries


def inventory(client, url, total):
    tail_start = max(0, total - 65557)
    tail = client.fetch(url, total - tail_start, (tail_start, total - 1), total)
    pos = tail.rfind(b'PK\x05\x06')
    if pos < 0 or pos + 22 > len(tail):
        raise ValueError('Missing ZIP end record')
    _, disk, cd_disk, count_disk, count, size, offset, comment = struct.unpack_from('<4s4H2IH', tail, pos)
    directory_end = tail_start + pos
    if pos >= 20 and tail[pos - 20:pos - 16] == b'PK\x06\x07':
        _, locator_disk, record_offset, disks = struct.unpack_from('<4sIQI', tail, pos - 20)
        if locator_disk or disks != 1 or record_offset + 56 != directory_end - 20:
            raise ValueError('Unsupported ZIP64 locator')
        record = client.fetch(url, 56, (record_offset, record_offset + 55), total)
        z = struct.unpack('<4sQ2H2I4Q', record)
        if (z[:2] != (b'PK\x06\x06', 44) or z[4] or z[5] or z[6] != z[7]
                or any(old != new and old != sentinel for old, new, sentinel in
                       ((count_disk, z[6], 65535), (count, z[7], 65535),
                        (size, z[8], 0xffffffff), (offset, z[9], 0xffffffff)))):
            raise ValueError('ZIP64/classic directory mismatch')
        count_disk, count, size, offset = z[6:]
        directory_end = record_offset
    if (disk or cd_disk or count_disk != count or count == 65535
            or pos + 22 + comment != len(tail) or offset + size != directory_end
            or size <= 0 or size > MAX_RANGE):
        raise ValueError('Invalid, split or ZIP64 directory refused')
    directory = client.fetch(url, size, (offset, offset + size - 1), total)
    return parse_directory(directory, count), offset


def extract(client, url, total, entry, directory_offset):
    start = entry['local_offset']
    if start < 0 or start + 30 > directory_offset:
        raise ValueError('Local header outside archive data')
    header = client.fetch(url, 30, (start, start + 29), total)
    v = struct.unpack('<4s5H3I2H', header)
    signature, _, flags, method, _, _, crc, compressed, size, nl, el = v
    allowed_flags = 0x806 if method == 8 else 0x800
    if (signature != b'PK\x03\x04' or flags != entry['flags'] or flags & ~allowed_flags
            or method != entry['method'] or method not in (0, 8)
            or (crc, compressed, size) != (entry['crc32'], entry['compressed_bytes'], entry['size_bytes'])
            or nl != len(entry['raw_name']) or size > MAX_RANGE or compressed > MAX_RANGE):
        raise ValueError('Local/central header mismatch or unsupported ZIP flags/method/size')
    data_start = start + 30 + nl + el
    data_end = data_start + compressed
    if data_end > directory_offset or not compressed or not size:
        raise ValueError('Member extends outside archive data')
    extra = client.fetch(url, nl + el, (start + 30, data_start - 1), total)
    if extra[:nl] != entry['raw_name']:
        raise ValueError('Local/central member path mismatch')
    encoded = client.fetch(url, compressed, (data_start, data_end - 1), total)
    if method == 8:
        inflater = zlib.decompressobj(-15)
        data = inflater.decompress(encoded, size + 1)
        if not inflater.eof or inflater.unused_data or inflater.unconsumed_tail:
            raise ValueError('Truncated, extra or oversized DEFLATE data')
    else:
        data = encoded
    if len(data) != size or zlib.crc32(data) != crc:
        raise ValueError('Member size/CRC mismatch')
    return data


def publish(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f'Refusing changed existing artifact: {path}')
    else:
        with path.open('xb') as output:
            output.write(data)


def verify_receipt(clip, archive_record, directory, participant):
    if (clip['participant'] != participant or clip['shot'] != 'Swing01'
            or clip['source_recording'] != f'{participant}/Swing01'
            or clip['archive'] != archive_record or clip['full_archive_checksum_verified'] is not False
            or [m['name'] for m in clip['members']] != list(TARGETS)):
        raise ValueError('Existing receipt identity mismatch')
    for member in clip['members']:
        path = directory / participant / PurePosixPath(member['name']).name
        if Path(member['path']).resolve() != path.resolve():
            raise ValueError('Existing receipt path mismatch')
        data = path.read_bytes()
        if (len(data) != member['size_bytes'] or sha(data) != member['sha256']
                or zlib.crc32(data) != member['crc32']):
            raise ValueError('Existing acquired member changed')
    return clip


def _inspect_video(path):
    import av

    frames = []
    rasters = set()
    with av.open(str(path)) as container:
        if len(container.streams.video) != 1:
            raise ValueError('Review clip must have exactly one video stream')
        stream = container.streams.video[0]
        codec = stream.codec_context.name
        for frame in container.decode(stream):
            if frame.pts is None or frame.time_base is None:
                raise ValueError('Missing native PTS/time base')
            time = frame.pts * frame.time_base
            if len(frames) >= 3600 or (frames and time - frames[0][2] > 30):
                raise ValueError('Review video exceeds 3600 frames/30 seconds')
            if frames and time <= frames[-1][2]:
                raise ValueError('Non-increasing native PTS')
            frames.append((frame.pts, str(frame.time_base), time))
            rasters.add((frame.width, frame.height))
    if not frames or len(rasters) != 1:
        raise ValueError('Empty/changing-raster video')
    return {'frames': len(frames), 'raster': list(next(iter(rasters))), 'codec': codec,
            'first_pts': frames[0][0], 'last_pts': frames[-1][0], 'time_base': frames[0][1],
            'first_seconds': float(frames[0][2]), 'last_seconds': float(frames[-1][2]),
            'first_to_last_seconds': float(frames[-1][2] - frames[0][2]),
            'pts_sha256': sha(json.dumps([(p, t) for p, t, _ in frames]).encode()),
            'timestamp_basis': 'original released MP4 decoder PTS; source capture equivalence unverified'}


def inspect_video(path):
    result = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--inspect-video', str(path)],
                            check=True, capture_output=True, text=True, timeout=45)
    return json.loads(result.stdout)


def read_protocol(path):
    with path.open('rb') as source:
        data = source.read(1024 * 1024 + 1)
    if len(data) > 1024 * 1024 or json.loads(data).get('schema_version') != 1:
        raise ValueError('Invalid/oversized review protocol')
    return sha(data)


def publish_completed(directory, manifest, protocol_sha256):
    handoff = {'schema_version': 1, 'protocol_sha256': protocol_sha256, 'clips': []}
    for clip in manifest['clips']:
        video = clip['members'][0]
        handoff['clips'].append({'id': f"msg-{clip['participant']}-Swing01",
                                'video_path': str(Path(video['path']).resolve()), 'sha256': video['sha256'],
                                'participant_id': clip['participant'], 'shot_id': 'Swing01',
                                'source_url': 'https://dataverse.harvard.edu/file.xhtml?'
                                              f"fileId={clip['archive']['id']}&version=4.0",
                                'license_url': 'https://creativecommons.org/publicdomain/zero/1.0/',
                                'title': f"MultiSenseGolf {clip['participant']} Swing01 front RGB",
                                'license': 'CC0-1.0', 'camera_view': 'unknown', 'handedness': 'right',
                                'mirrored': 'unknown', 'club': 'unknown'})
    publish(directory.parent / 'review-input.json', json.dumps(handoff, indent=2).encode() + b'\n')
    publish(directory / 'manifest.json', json.dumps(manifest, indent=2).encode() + b'\n')


def acquire(directory, client=None, protocol=DEFAULT_PROTOCOL):
    client = client or Downloader()
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / 'manifest.json').exists():
        raise ValueError('Completed acquisition already exists; inspect it instead of repeating downloads')
    protocol_sha256 = read_protocol(protocol)
    metadata = client.fetch(METADATA, 2 * 1024 * 1024)
    parsed = json.loads(metadata)['data']
    version = parsed['latestVersion']
    if (parsed['id'] != 13434610 or version['id'] != 746798 or version['versionNumber'] != 4
            or version['versionMinorNumber'] != 0 or version['versionState'] != 'RELEASED'
            or version['license']['rightsIdentifier'] != 'CC0-1.0'):
        raise ValueError('Reviewed dataset version/license changed')
    publish(directory / 'evidence' / 'dataverse-metadata.json', metadata)
    files = {f['dataFile']['filename']: f for f in version['files']}
    docs_record = files['Documentation.zip']['dataFile']
    docs = client.fetch(API + f"access/datafile/{docs_record['id']}", 84726)
    if (len(docs) != 84726 or sha(docs) !=
            '026fcf22978ff9c42e01a02d70778967fca47a40effa4fa4c1f1e18bfad92e7b'):
        raise ValueError('Reviewed documentation archive changed')
    with zipfile.ZipFile(io.BytesIO(docs)) as archive:
        info = archive.getinfo('Participant Metadata.csv')
        if info.file_size > 10000:
            raise ValueError('Oversized participant metadata')
        participants = archive.read(info)
    declarations = {row['Participant Number']: row for row in
                    csv.DictReader(io.StringIO(participants.decode('utf-8-sig')))}
    publish(directory / 'evidence' / 'Participant Metadata.csv', participants)
    manifest = {'schema_version': 1, 'created_utc': datetime.now(timezone.utc).isoformat(),
                'dataset_doi': '10.7910/DVN/LCCLLW', 'dataset_version': '4.0',
                'protocol_sha256': protocol_sha256,
                'license': version['license'], 'metadata_sha256': sha(metadata),
                'documentation_archive_sha256': sha(docs),
                'participant_metadata_sha256': sha(participants),
                'documentation_policy': 'Only participant metadata saved; no annotation/outcome CSV saved',
                'selection': 'Fixed P01/P02/P07/P09/P10/P17 Swing01 front RGB convenience pilot; no model outputs',
                'independent_human_labels': False, 'model_inference': False,
                'full_archive_checksum_verified': False, 'clips': [], 'ranges': client.ranges,
                'camera': 'source front-view description; exact alignment and mirror unknown',
                'handedness': 'source Participant Metadata reports Right; image mirror unverified',
                'grouping': 'participant across all shots; source participant archive plus Swing01 shot ID',
                'visibility_admission': 'pending clean visual review; no pose/reliability claim'}
    manifest['resumed_receipts_without_original_range_witnesses'] = []
    for archive in PILOT:
        item = files[archive]
        if item['restricted']:
            raise ValueError('Restricted archive refused')
        record = item['dataFile']
        url = API + f"access/datafile/{record['id']}"
        total = record['filesize']
        participant = archive.split('_')[0].removesuffix('.zip')
        declaration = declarations[participant]
        if (declaration['Swing Handedness'] != 'Right'
                or declaration['Whether to Consent to Data Disclosure?'] != 'Agree'):
            raise ValueError('Reviewed handedness/disclosure declaration changed')
        receipt_path = directory / 'evidence' / f'{participant}-receipt.json'
        if receipt_path.exists():
            clip = verify_receipt(json.loads(receipt_path.read_text()), record, directory, participant)
            manifest['clips'].append(clip)
            if 'range_witnesses' not in clip:
                manifest['resumed_receipts_without_original_range_witnesses'].append(participant)
            print(f'Reused verified {participant} receipt: no member download/decode repeated', flush=True)
            continue
        range_start = len(client.ranges)
        entries, cd_offset = inventory(client, url, total)
        clip = {'participant': participant, 'shot': 'Swing01', 'source_recording': f'{participant}/Swing01',
                'archive': record, 'full_archive_checksum_verified': False, 'members': []}
        for target in TARGETS:
            entry = entries[target]
            data = extract(client, url, total, entry, cd_offset)
            path = directory / participant / PurePosixPath(target).name
            publish(path, data)
            member = {k: v for k, v in entry.items() if k != 'raw_name'}
            member.update({'path': str(path), 'sha256': sha(data)})
            if target.endswith('.mp4'):
                member['decode'] = inspect_video(path)
            clip['members'].append(member)
        manifest['clips'].append(clip)
        clip['range_witnesses'] = client.ranges[range_start:]
        publish(receipt_path,
                json.dumps(clip, indent=2).encode() + b'\n')
        print(f"Acquired {participant} Swing01: {clip['members'][0]['decode']['frames']} native frames", flush=True)
    if read_protocol(protocol) != protocol_sha256:
        raise ValueError('Review protocol changed during acquisition')
    publish_completed(directory, manifest, protocol_sha256)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('data/review-021/multisensegolf'))
    parser.add_argument('--inspect-video', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--protocol', type=Path, default=DEFAULT_PROTOCOL)
    args = parser.parse_args()
    if args.inspect_video:
        print(json.dumps(_inspect_video(args.inspect_video)))
    else:
        acquire(args.output, protocol=args.protocol)
