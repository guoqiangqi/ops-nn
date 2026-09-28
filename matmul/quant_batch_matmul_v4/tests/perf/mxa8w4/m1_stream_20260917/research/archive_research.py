"""Explicit research-evidence allowlist. CPU/file operations only; no experiment runs."""
from pathlib import Path
import csv, gzip, hashlib, io, json, statistics

DEST = Path(__file__).resolve().parent
ROOT = Path('/home/s00940320/mxa8w4_m1_opt_20260917')
GEMV = Path('/home/s00940320/mxa8w4_gemv_20260917')
L0C = Path('/home/s00940320/mxa8w4_m1_l0c_20260917')
entries, audits, stale_references = {}, [], []
def sha(b): return hashlib.sha256(b).hexdigest()
def save(source, relative, compressed=False):
    source = Path(source)
    data = source.read_bytes()
    out = gzip.compress(data, compresslevel=9, mtime=0) if compressed else data
    relative = str(relative)
    target = DEST / relative
    assert target.is_relative_to(DEST)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        assert target.read_bytes() == out, f'Refusing to overwrite changed artifact: {target}'
    else:
        target.write_bytes(out)
    entries[relative] = dict(source_path=str(source), source_sha256=sha(data),
        source_bytes=len(data), archive_path=relative, archive_sha256=sha(out),
        archive_bytes=len(out), encoding='gzip' if compressed else 'identity')
    return relative

def report(path, family, rel):
    j = json.loads(path.read_text())
    assert j.get('completed') is True and j.get('all_pass') is True, path
    archive = save(path, Path(family)/rel)
    task_path = Path(j['task_csv'])
    raw = task_path.read_bytes()
    rows = list(csv.DictReader(io.StringIO(raw.decode())))
    assert len(rows) == j['raw_tasks'], path
    task_archive = save(task_path, Path(family)/Path(rel).with_suffix('')/'all_tasks.csv.gz', True)
    measured = [x for x in rows if x['warmup'].lower() == 'false']
    blocks = []
    if 'blocks' in j:
        cursor = 0
        for b in j['blocks']:
            subset = rows[cursor:cursor+b['count']]; cursor += b['count']
            assert len(subset) == b['count']
            assert all(x['variant']==b['variant'] and int(x['side'])==b['side'] and x['kind']==b['kind'] for x in subset)
            actual = [x for x in subset if x['warmup'].lower() == 'false']
            if b['kind'] == 'timing':
                assert len(actual)==b['summary']['samples']
                mean=statistics.mean(float(x['duration_us']) for x in actual)
                assert abs(mean-b['summary']['mean_us']) < 1e-8
            else:
                assert not actual
            blocks.append(dict(variant=b['variant'],side=b['side'],kind=b['kind'],raw_tasks=len(subset),measured_tasks=len(actual)))
        assert cursor==len(rows)
    else:
        assert len(measured)==j['measured_tasks']
        for case in j['cases']:
            subset=[x for x in rows if x['tag']==case['tag']]
            actual=[x for x in subset if x['warmup'].lower()=='false']
            assert len(actual)==case['timing']['sample_tasks']
            assert len(subset)-len(actual)==case['timing']['warmup_tasks']
            assert abs(statistics.mean(float(x['duration_us']) for x in actual)-case['timing']['summary']['mean_us'])<1e-8
            blocks.append(dict(tag=case['tag'],raw_tasks=len(subset),measured_tasks=len(actual)))
        assert sum(x['raw_tasks'] for x in blocks)==len(rows)
    audits.append(dict(report=archive,task_csv=task_archive,completed=True,all_pass=True,
        raw_tasks=len(rows),measured_tasks=len(measured),other_tasks=len(rows)-len(measured),
        verified='CSV row count, ordered blocks or per-tag groups, warmup/sample count, sample mean',groups=blocks))
    for key in ['runner','manifest']:
        ref=j.get(key)
        if not isinstance(ref,dict) or not ref.get('path'): continue
        p=Path(ref['path'])
        if not p.is_file() or sha(p.read_bytes()) != ref['sha256']:
            stale_references.append(dict(report=archive,kind=key,reference=ref));continue
        if p.suffix not in ['.py','.json']: raise AssertionError(p)
        save(p,Path('referenced_inputs')/(ref['sha256'][:12]+'_'+p.name+('.gz' if p.suffix=='.json' else '')),p.suffix=='.json')

for name in ['api_bridge_same_input','api_bridge_resident','cache_sweep','evicted_sweep',
             'evicted_all_candidates','memory_profile','l0c_MAIN01','priority_sweep']:
    report(ROOT/(name+'.json'),'experiments',Path(name+'.json'))
for folder in ['normal_sweep','normal_cache_sweep','n64_confirmation']:
    for p in sorted((ROOT/folder).glob('*.json')):
        j=json.loads(p.read_text())
        if isinstance(j,dict) and j.get('completed') is True:
            report(p,'experiments',Path(folder)/p.name)
save(ROOT/'n64_confirmation/summary.json','experiments/n64_confirmation/summary.json')
save(ROOT/'n64_confirmation/jobs.json','experiments/n64_confirmation/jobs.json')
for i in range(3): report(GEMV/f'm1_retest_{i}.json','gemv_retest',Path(f'm1_retest_{i}.json'))
# PMU/l2 counters are collected only for the completed memory-profile experiment.
for name in ['kernel_details.csv','l2_cache.csv','soc_pmu.csv']:
    matches=list((ROOT/'memory_profile_profiles').glob('*/ASCEND_PROFILER_OUTPUT/'+name))
    assert len(matches)==1
    save(matches[0],Path('experiments/memory_profile/counters')/(name+'.gz'),True)
for name in ['m1_l0c_ping_pong.patch','REVIEW.md','manifest.json','source_evidence.json',
             'check_address_guard.py','address_guard_validation.json']:
    save(L0C/name,Path('l0c_prototype')/name)
# Full prototype headers are text, not compiled artifacts; retain source binding.
for folder in ['baseline','candidate']:
    rel=Path(folder)/'ops-tensor/include/blaze/gemm/block/block_mmad_weight_prologue_mx.h'
    save(L0C/rel,Path('l0c_prototype')/rel)
# Additional model-review evidence is supplied as a checked explicit file list.
extra=DEST/'extra_sources.json'
if extra.exists():
    for x in json.loads(extra.read_text()): save(x['source'],x['destination'],x.get('gzip',False))
validation=dict(status='passed',reports=len(audits),raw_tasks=sum(x['raw_tasks'] for x in audits),
    measured_tasks=sum(x['measured_tasks'] for x in audits),reports_detail=audits,
    exclusions='Profiler warmups and correctness tasks are counted in raw_tasks, not measured_tasks.')
(DEST/'task_count_validation.json').write_text(json.dumps(validation,indent=2)+'\n')
with (DEST/'task_counts.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=['report','raw_tasks','measured_tasks','other_tasks','task_csv']);w.writeheader()
    for x in audits: w.writerow({k:x[k] for k in w.fieldnames})
manifest=dict(scope='Completed exploratory evidence; not selected-package validation',
    file_count=len(entries),archive_bytes=sum(x['archive_bytes'] for x in entries.values()),
    entries=sorted(entries.values(),key=lambda x:x['archive_path']),stale_references_not_copied=stale_references)
(DEST/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps({k:v for k,v in validation.items() if k!='reports_detail'},indent=2))
print('archive_bytes',manifest['archive_bytes'],'files',len(entries),'stale references',len(stale_references))
