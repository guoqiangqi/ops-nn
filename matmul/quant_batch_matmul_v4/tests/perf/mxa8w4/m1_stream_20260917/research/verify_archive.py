"""Verify archived bytes and target-operator Task counts without source files or NPU."""
from pathlib import Path
import csv, gzip, hashlib, io, json, statistics

root = Path(__file__).resolve().parent
manifest = json.loads((root/'manifest.json').read_text())
for entry in manifest['entries']:
    data = (root/entry['archive_path']).read_bytes()
    assert len(data) == entry['archive_bytes']
    assert hashlib.sha256(data).hexdigest() == entry['archive_sha256'], entry['archive_path']
    source = gzip.decompress(data) if entry['encoding']=='gzip' else data
    assert len(source) == entry['source_bytes']
    assert hashlib.sha256(source).hexdigest() == entry['source_sha256'], entry['source_path']
validation = json.loads((root/'task_count_validation.json').read_text())
raw_total = measured_total = 0
for audit in validation['reports_detail']:
    report = json.loads((root/audit['report']).read_text())
    rows = list(csv.DictReader(io.StringIO(gzip.decompress((root/audit['task_csv']).read_bytes()).decode())))
    measured = [row for row in rows if row['warmup'].lower()=='false']
    assert report['completed'] and report['all_pass']
    assert len(rows)==report['raw_tasks']==audit['raw_tasks']
    assert len(measured)==audit['measured_tasks']
    if 'blocks' in report:
        cursor = 0
        for block in report['blocks']:
            group = rows[cursor:cursor+block['count']]; cursor += block['count']
            assert all(row['variant']==block['variant'] and int(row['side'])==block['side'] and row['kind']==block['kind'] for row in group)
            samples = [row for row in group if row['warmup'].lower()=='false']
            if block['kind']=='timing':
                assert len(samples)==block['summary']['samples']
                assert abs(statistics.mean(float(row['duration_us']) for row in samples)-block['summary']['mean_us']) < 1e-8
            else: assert not samples
        assert cursor==len(rows)
    else:
        assert len(measured)==report['measured_tasks']
        for case in report['cases']:
            group = [row for row in rows if row['tag']==case['tag']]
            samples = [row for row in group if row['warmup'].lower()=='false']
            assert len(samples)==case['timing']['sample_tasks']
            assert len(group)-len(samples)==case['timing']['warmup_tasks']
            assert abs(statistics.mean(float(row['duration_us']) for row in samples)-case['timing']['summary']['mean_us']) < 1e-8
    raw_total += len(rows); measured_total += len(measured)
assert raw_total==validation['raw_tasks'] and measured_total==validation['measured_tasks']
integrity = root/'archive_integrity.json'
if integrity.exists():
    for entry in json.loads(integrity.read_text())['files']:
        data = (root/entry['path']).read_bytes()
        assert len(data)==entry['bytes'] and hashlib.sha256(data).hexdigest()==entry['sha256'],entry['path']
print(json.dumps(dict(status='passed',source_files_verified=len(manifest['entries']),
    reports=len(validation['reports_detail']),raw_tasks=raw_total,measured_tasks=measured_total)))
