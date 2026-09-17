"""Serial forward-only NPU run; explicit candidate, input and output provenance."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
from importlib import import_module
from backend_contract import FORWARD_BACKENDS, validate_backend, load_environment_profile, validate_environment
from backend_contract import validate_aclnn_options, verify_aclnn_identity

CSV_SHA = '3ba61269643e095a99a6a7e8dfb7a601d365d59ad0a7d3413da1e0f905aaa572'
BUILDER_SHA = 'd47d7b147bc7ece1150886df591cd7f3c83ba9cfbd1b542956276e4cb5625d3c'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def dump_new(path, data):
    with path.open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')


def main():
    p = argparse.ArgumentParser()
    here = Path(__file__).resolve().parent
    p.add_argument('--csv', type=Path, default=here / 'forward.csv')
    p.add_argument('--builder', type=Path, default=here / 'legs_common.py')
    p.add_argument('--backend', choices=FORWARD_BACKENDS, required=True)
    p.add_argument('--aclnn-library-sha256')
    p.add_argument('--opp-manifest', type=Path)
    p.add_argument('--opp-manifest-sha256')
    p.add_argument('--capture-vendor-access', action='store_true',
                   help='ACLNN-only Linux inotify/maps observation around the actual forward call')
    p.add_argument('--environment-profile', type=Path, required=True)
    p.add_argument('--environment-profile-sha256', required=True)
    p.add_argument('--testkit', type=Path, required=True)
    p.add_argument('--library-sha256', required=True)
    p.add_argument('--source-commit', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--end', type=int, default=500)
    a = p.parse_args()
    if a.capture_vendor_access and a.backend != 'aclnn':
        raise RuntimeError('--capture-vendor-access requires --backend aclnn')
    validate_aclnn_options(a.backend, a.aclnn_library_sha256, a.opp_manifest, a.opp_manifest_sha256)
    identity = (verify_aclnn_identity(a.aclnn_library_sha256, a.opp_manifest, a.opp_manifest_sha256,
                                       os.environ, sha) if a.backend == 'aclnn' else {})
    profile = load_environment_profile(a.environment_profile, a.environment_profile_sha256, sha)
    if os.environ.get('ASCEND_RT_VISIBLE_DEVICES') != profile['visible_devices']:
        raise RuntimeError('Visible NPU devices differ from the explicit environment profile')
    if sha(a.csv) != CSV_SHA or sha(a.builder) != BUILDER_SHA:
        raise RuntimeError('CSV or exact historical builder changed')
    if not (0 <= a.start < a.end <= 500):
        raise ValueError('Invalid explicit forward scope')
    a.out.mkdir(parents=True, exist_ok=True)
    for idx in range(a.start, a.end):
        for suffix in ('json', 'npz'):
            if (a.out / f'idx{idx:04d}-npu.{suffix}').exists():
                raise FileExistsError(f'Refusing to overwrite row {idx}')
    import fcntl
    lock = (a.out / 'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    import numpy as np
    import torch
    import torch_npu
    validate_environment(profile, str(torch.__version__), str(torch_npu.__version__),
                         os.environ.get('ASCEND_RT_VISIBLE_DEVICES'))
    if not torch.is_grad_enabled() or torch.is_inference_mode_enabled():
        raise RuntimeError('Keep the original default GradMode and inference-mode context')
    sys.path.insert(0, str(a.testkit.resolve()))
    import npu_vf_testkits as kit
    if Path(kit.__file__).resolve().parent.parent != a.testkit.resolve():
        raise RuntimeError('Imported the wrong testkit')
    library = a.testkit / 'npu_vf_testkits/_C.abi3.so'
    if sha(library) != a.library_sha256:
        raise RuntimeError('Wrong candidate library')
    kit._ensure_registered()
    extension = import_module('npu_vf_testkits._C')
    if Path(extension.__file__).resolve() != library.resolve():
        raise RuntimeError('Loaded extension file does not match the pinned candidate')
    observed_backend = validate_backend(a.backend, getattr(extension, 'forward_backend', None))
    from reference_forward500 import load_builder, load_rows, record_inputs, expected_shapes, estimate_memory, host_available
    Case = load_builder(a.builder, torch)
    rows = load_rows(a.csv)
    if len(rows) != 500 or len({r['testcase_name'] for r in rows}) != 500:
        raise RuntimeError('Expected the exact 500 distinct forward rows')
    base = dict(backend='npu', forward_backend=observed_backend, requested_forward_backend=a.backend,
                environment_profile=profile, environment_profile_sha256=a.environment_profile_sha256,
                input_family='name-seeded-forward500',
                runner_sha256=sha(Path(__file__)), builder_sha256=BUILDER_SHA,
                csv_sha256=CSV_SHA, library_sha256=a.library_sha256,
                library=str(library), source_commit=a.source_commit,
                torch=torch.__version__, torch_npu=torch_npu.__version__,
                python=sys.version, numpy=np.__version__, device='npu:0',
                visible_devices=os.environ['ASCEND_RT_VISIBLE_DEVICES'], backward=False,
                inference_mode=False, torch_num_threads=torch.get_num_threads(),
                capture_vendor_access_requested=a.capture_vendor_access)
    base.update(identity)
    print(json.dumps(dict(event='start', start=a.start, end=a.end, **base)), flush=True)
    for idx in range(a.start, a.end):
        row = rows[idx]
        import ast
        dtype = ast.literal_eval(row['tensor_dtypes'])[0]
        rec = dict(base, idx=idx, name=row['testcase_name'], dtype=dtype,
                   case_dtype=dtype, attributes=ast.literal_eval(row['attributes']),
                   status='error', started_unix=time.time())
        case = tensors = xn = hx = params = got = arrays = None
        print(json.dumps(dict(event='case_start', idx=idx)), flush=True)
        try:
            available = host_available()
            # Shared host: conservative generation + resident inputs. No hidden
            # increase to the historical one-third memory admission fraction.
            required = estimate_memory(row)['bytes']
            rec['memory_admission'] = dict(required=required, available=available, fraction=0.33)
            if required > available * 0.33:
                raise RuntimeError('MEMORY_ADMISSION_REFUSED; not a numerical PASS')
            case = Case(idx, row)
            if not case.refs_affordable:
                raise RuntimeError('GOLDEN_BUDGET_REFUSED; no alternate input generation')
            rec['inputs'] = record_inputs(case, torch)
            rec['input_hashes'] = [dict(name=p['name'], shape=p['shape'], dtype=p['dtype'], sha256=p['raw_sha256'])
                                   for p in rec['inputs']]
            xn = case.x.to(case.dts[0]).npu()
            hx = [t.to(dt).npu() for t, dt in zip(case.hx, case.dts[1])]
            params = [t.to(dt).npu() for t, dt in zip(case.params, case.dts[2])]
            # Same tested API and grad/inference context as the historical forward
            # harness. The train attribute is passed through; never backward().
            if a.capture_vendor_access:
                from vendor_access import VendorAccessTrace
                torch.npu.synchronize()  # Finish input transfers before opening the observation window.
                observer = VendorAccessTrace(identity['opp_vendor_resolved'], identity['aclnn_library_resolved'])
                observer.start()
                try:
                    got = kit.lstm(xn, hx, params, *case.args_tail)
                    torch.npu.synchronize()
                finally:
                    try:
                        rec['vendor_access_trace'] = observer.finish()
                    except Exception as trace_error:
                        rec['vendor_access_trace'] = dict(status='error', error=str(trace_error))
                        raise
            else:
                got = kit.lstm(xn, hx, params, *case.args_tail)
                torch.npu.synchronize()
            if len(got) != 3 or any(t.dtype != case.dts[0] for t in got):
                raise RuntimeError('Output arity/dtype mismatch')
            if [tuple(t.shape) for t in got] != expected_shapes(row)[0]:
                raise RuntimeError('Output shape mismatch')
            arrays = {name: t.detach().cpu().to(torch.float64).numpy()
                      for name, t in zip(('y', 'h_n', 'c_n'), got)}
            rec['output_shapes'] = {k: list(v.shape) for k, v in arrays.items()}
            rec['output_dtypes'] = [str(t.dtype).removeprefix('torch.') for t in got]
            # Synchronize/empty-cache errors must invalidate the row too.
            xn = hx = params = got = case = None
            gc.collect()
            torch.npu.empty_cache()
            dest = a.out / f'idx{idx:04d}-npu.npz'
            with dest.open('xb') as stream:
                np.savez(stream, **arrays)
            rec.update(status='ok', output_file=dest.name, output_sha256=sha(dest))
        except Exception as exc:
            rec.update(status='error', error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
        finally:
            rec['finished_unix'] = time.time()
            dump_new(a.out / f'idx{idx:04d}-npu.json', rec)
        print(json.dumps(dict(event='case_done', idx=idx, status=rec['status'], error=rec.get('error'))), flush=True)
        if rec['status'] != 'ok':
            raise RuntimeError('Stopped at first error; preserve receipt and explicitly reconcile before resume')
        arrays = None
        gc.collect()
    print(json.dumps(dict(event='complete', cases=a.end-a.start)), flush=True)


if __name__ == '__main__':
    main()
