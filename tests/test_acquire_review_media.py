"""Synthetic ZIP/HTTP adversarial checks; no human/model accuracy evidence."""
import io
import json
import struct
import zipfile

import pytest

from scripts.acquire_review_media import Downloader, extract, inventory, parse_directory, publish


class Response(io.BytesIO):
    def __init__(self, body, status, headers):
        super().__init__(body)
        self.status = status
        self.headers = headers


def fixture_zip():
    target = io.BytesIO()
    with zipfile.ZipFile(target, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('Swing01/Front_View/RGB_Video.mp4', b'clean synthetic member' * 100)
    return target.getvalue()


def client_for(body, mutate=None):
    def open_response(request, timeout):
        assert timeout == 45
        start, end = map(int, request.headers['Range'].removeprefix('bytes=').split('-'))
        headers = {'Content-Range': f'bytes {start}-{end}/{len(body)}'}
        response = Response(body[start:end + 1], 206, headers)
        if mutate:
            mutate(response)
        return response
    return Downloader(open_response)


def test_partial_zip_extract_preserves_exact_bytes_and_records_ranges():
    body = fixture_zip()
    client = client_for(body)
    entries, offset = inventory(client, 'https://example.org/archive', len(body))
    entry = entries['Swing01/Front_View/RGB_Video.mp4']
    data = extract(client, 'https://example.org/archive', len(body), entry, offset)
    assert data == b'clean synthetic member' * 100
    assert len(client.ranges) == 5
    assert all(r['total'] == len(body) for r in client.ranges)


@pytest.mark.parametrize('field,value', [('status', 200), ('status', 416),
                                        ('Content-Range', 'bytes 1-3/4'),
                                        ('Content-Encoding', 'gzip')])
def test_range_admission_rejects_wrong_status_offsets_total_encoding(field, value):
    def mutate(response):
        if field == 'status':
            response.status = value
        else:
            response.headers[field] = value
    with pytest.raises(ValueError):
        client_for(b'abcd', mutate).fetch('https://example.org', 4, (0, 3), 4)


def test_range_rejects_short_body_and_oversized_body():
    for body in (b'abc', b'abcde'):
        def opener(request, timeout):
            return Response(body, 206, {'Content-Range': 'bytes 0-3/4'})
        with pytest.raises(ValueError, match='body size'):
            Downloader(opener).fetch('https://example.org', 4, (0, 3), 4)


@pytest.mark.parametrize('tamper', ['path', 'crc', 'flags', 'method', 'size', 'payload'])
def test_local_directory_consistency_and_crc_fail_closed(tamper):
    original = fixture_zip()
    entries, offset = inventory(client_for(original), 'https://example.org', len(original))
    entry = next(iter(entries.values()))
    body = bytearray(original)
    if tamper == 'path':
        body[30] ^= 1
    elif tamper == 'payload':
        nl, el = struct.unpack_from('<HH', body, 26)
        body[30 + nl + el] ^= 0xff
    else:
        byte_offset = {'crc': 14, 'flags': 6, 'method': 8, 'size': 22}[tamper]
        body[byte_offset] ^= 1
    with pytest.raises((ValueError, __import__('zlib').error)):
        extract(client_for(bytes(body)), 'https://example.org', len(body), entry, offset)


def test_deflate_compression_option_bits_are_accepted_when_headers_agree():
    body = bytearray(fixture_zip())
    cd = body.find(b'PK\x01\x02')
    struct.pack_into('<H', body, 6, 0x802)
    struct.pack_into('<H', body, cd + 8, 0x802)
    entries, offset = inventory(client_for(bytes(body)), 'https://example.org', len(body))
    assert extract(client_for(bytes(body)), 'https://example.org', len(body),
                   next(iter(entries.values())), offset) == b'clean synthetic member' * 100


def test_decode_is_separate_child_with_45_second_deadline(monkeypatch, tmp_path):
    from scripts import acquire_review_media as module

    def run(argv, **kwargs):
        assert argv[-2:] == ['--inspect-video', str(tmp_path / 'input.mp4')]
        assert kwargs == {'check': True, 'capture_output': True, 'text': True, 'timeout': 45}
        return type('Result', (), {'stdout': '{"frames": 2}'})()
    monkeypatch.setattr(module.subprocess, 'run', run)
    assert module.inspect_video(tmp_path / 'input.mp4') == {'frames': 2}


@pytest.mark.parametrize('name', ['../escape', '/absolute', 'bad\\path'])
def test_unsafe_directory_paths_rejected(name):
    target = io.BytesIO()
    with zipfile.ZipFile(target, 'w') as archive:
        archive.writestr(name, b'x')
    body = target.getvalue()
    with pytest.raises(ValueError, match='Unsafe'):
        inventory(client_for(body), 'https://example.org', len(body))


def test_directory_rejects_truncation_wrong_count_and_eocd_drift():
    body = fixture_zip()
    with pytest.raises(ValueError):
        parse_directory(b'PK\x01\x02', 1)
    start = body.find(b'PK\x01\x02')
    with pytest.raises(ValueError, match='count'):
        parse_directory(body[start:-22], 2)
    with pytest.raises(ValueError, match='directory'):
        inventory(client_for(body + b'extra'), 'https://example.org', len(body) + 5)


def test_optional_zip64_directory_records_checked_before_member_extraction():
    base = fixture_zip()
    _, _, _, _, count, size, offset, _ = struct.unpack('<4s4H2IH', base[-22:])
    end = len(base) - 22
    z64 = struct.pack('<4sQ2H2I4Q', b'PK\x06\x06', 44, 45, 45, 0, 0, count, count, size, offset)
    locator = struct.pack('<4sIQI', b'PK\x06\x07', 0, end, 1)
    body = base[:-22] + z64 + locator + base[-22:]
    entries, cd = inventory(client_for(body), 'https://example.org', len(body))
    assert extract(client_for(body), 'https://example.org', len(body),
                   next(iter(entries.values())), cd) == b'clean synthetic member' * 100
    bad = bytearray(body)
    bad[end + 24] ^= 1
    with pytest.raises(ValueError, match='ZIP64/classic'):
        inventory(client_for(bytes(bad)), 'https://example.org', len(bad))


def test_resume_receipt_authenticates_saved_member_bytes_without_network(tmp_path):
    from scripts.acquire_review_media import TARGETS, sha, verify_receipt
    import zlib

    members = []
    for name in TARGETS:
        path = tmp_path / 'P01' / name.split('/')[-1]
        publish(path, b'saved bytes')
        members.append({'name': name, 'path': str(path), 'size_bytes': 11,
                        'sha256': sha(b'saved bytes'), 'crc32': zlib.crc32(b'saved bytes')})
    receipt = {'participant': 'P01', 'shot': 'Swing01', 'source_recording': 'P01/Swing01',
               'archive': {'id': 123}, 'full_archive_checksum_verified': False, 'members': members}
    assert verify_receipt(receipt, {'id': 123}, tmp_path, 'P01') == receipt
    (tmp_path / 'P01' / 'RGB_Video.mp4').write_bytes(b'changed')
    with pytest.raises(ValueError, match='member changed'):
        verify_receipt(receipt, {'id': 123}, tmp_path, 'P01')


def test_publication_never_overwrites_different_existing_artifact(tmp_path):
    path = tmp_path / 'video.mp4'
    publish(path, b'original')
    publish(path, b'original')
    with pytest.raises(ValueError, match='Refusing changed'):
        publish(path, b'drift')
    assert path.read_bytes() == b'original'


def test_handoff_binds_protocol_and_precedes_completed_manifest(tmp_path, monkeypatch):
    from scripts import acquire_review_media as module

    directory = tmp_path / 'source'
    manifest = {'clips': [{'participant': 'P01', 'archive': {'id': 123},
                           'members': [{'path': str(tmp_path / 'video.mp4'), 'sha256': 'b' * 64}]}]}
    publications = []
    original = module.publish

    def publish_in_order(path, data):
        publications.append(path.name)
        original(path, data)
    monkeypatch.setattr(module, 'publish', publish_in_order)
    module.publish_completed(directory, manifest, 'a' * 64)
    assert publications == ['review-input.json', 'manifest.json']
    assert json.loads((tmp_path / 'review-input.json').read_text())['protocol_sha256'] == 'a' * 64


def test_handoff_failure_leaves_no_completed_marker_and_can_retry(tmp_path):
    from scripts import acquire_review_media as module

    directory = tmp_path / 'source'
    path = tmp_path / 'review-input.json'
    path.write_bytes(b'existing different handoff')
    with pytest.raises(ValueError, match='Refusing changed'):
        module.publish_completed(directory, {'clips': []}, 'a' * 64)
    assert not (directory / 'manifest.json').exists()
    assert path.read_bytes() == b'existing different handoff'
    path.unlink()
    module.publish_completed(directory, {'clips': []}, 'a' * 64)
    assert (directory / 'manifest.json').exists()


def test_protocol_is_read_before_any_download(tmp_path):
    from scripts import acquire_review_media as module

    class NoNetwork:
        def fetch(self, *args):
            raise AssertionError('Must validate protocol first')
    with pytest.raises(FileNotFoundError):
        module.acquire(tmp_path / 'new', NoNetwork(), tmp_path / 'missing-protocol.json')


def test_review_source_link_opens_landing_page_instead_of_large_archive(tmp_path):
    from scripts import acquire_review_media as module

    manifest = {'clips': [{'participant': 'P01', 'archive': {'id': 14305279},
                           'members': [{'path': str(tmp_path / 'video.mp4'), 'sha256': 'b' * 64}]}]}
    module.publish_completed(tmp_path / 'source', manifest, 'a' * 64)
    clip = json.loads((tmp_path / 'review-input.json').read_text())['clips'][0]
    assert clip['source_url'] == 'https://dataverse.harvard.edu/file.xhtml?fileId=14305279&version=4.0'
    assert '/api/access/' not in clip['source_url']
    assert clip['license_url'] == 'https://creativecommons.org/publicdomain/zero/1.0/'
    assert clip['title'] == 'MultiSenseGolf P01 Swing01 front RGB'
