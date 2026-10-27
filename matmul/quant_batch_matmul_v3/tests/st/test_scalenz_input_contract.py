"""NPU system test: real format cast and public eager/GE/ACLGraph/ACLNN paths.

Run one path per process, e.g. python test_scalenz_input_contract.py --mode ge.
QBMM_CUSTOM_OPAPI selects the built custom ACLNN library for --mode direct.
"""
import argparse
import ctypes as ct
import itertools
import json
import math
import os
from pathlib import Path

import torch
import torch_npu


def fp4_pack(values):
    # E2M1 encodings for the exact test values {-2, -1, 0, 1, 2}.
    table = torch.tensor([12, 10, 0, 2, 4], dtype=torch.uint8)
    bits = table[(values + 2).long()]
    return (bits[..., 0::2] | (bits[..., 1::2] << 4)).contiguous()


def make_case(fp4, ta, tb, weight_nz, batch='none', equal_axes=False, bad_scale=False, scale_nz=True,
              byte_scale=False):
    m, k, n = (6, 194, 4) if equal_axes else (6, 130, 46)
    kg = (k + 63) // 64
    ba = (2,) if batch in ('a', 'ab') else ()
    bb = (2,) if batch in ('b', 'ab') else ()
    def values(shape, step):
        index = torch.arange(math.prod(shape)).reshape(shape)
        batch_phase = index // math.prod(shape[-2:])
        return ((index * step + batch_phase) % 5 - 2).float()
    def scales(shape, row_weight, column_weight, lane_weight):
        row = torch.arange(shape[-3]).view(-1, 1, 1)
        column = torch.arange(shape[-2]).view(1, -1, 1)
        lane = torch.arange(2).view(1, 1, 2)
        exponent = row * row_weight + column * column_weight + lane * lane_weight
        if len(shape) > 3:
            exponent = exponent + torch.arange(math.prod(shape[:-3])).reshape(shape[:-3] + (1, 1, 1))
        return (126 + exponent % 3).to(torch.uint8)
    a, b = values(ba + (m, k), 3), values(bb + (k, n), 7)
    sa = scales(ba + (m, kg, 2), 1, 2, 1)
    # Distinct axis coefficients also detect an accidental K/N swap when Kg == N.
    sb = scales(bb + (kg, n, 2), 2, 1, 2)
    sa_f = torch.pow(2., sa.float() - 127).flatten(-2).repeat_interleave(32, -1)[..., :k]
    sb_f = torch.pow(2., sb.float() - 127).transpose(-1, -2).flatten(-3, -2).repeat_interleave(32, -2)[..., :k, :]
    expected = (a * sa_f) @ (b * sb_f)
    a_base = a.transpose(-1, -2).contiguous() if ta else a.contiguous()
    b_base = b.transpose(-1, -2).contiguous() if tb else b.contiguous()
    if fp4:
        x, w = fp4_pack(a_base).npu(), fp4_pack(b_base).npu()
    else:
        x, w = a_base.to(torch.float8_e4m3fn).npu(), b_base.to(torch.float8_e4m3fn).npu()
    if weight_nz:
        # Packed FP4 uses the existing uint8 producer; the matmul call declares
        # the real FP4 dtype. No explicit FP4 format-cast extension is required.
        w = torch_npu.npu_format_cast(w, 29)
    if ta:
        x = x.transpose(-1, -2)
    if tb:
        w = w.transpose(-1, -2)
    if ta:
        sa = sa.transpose(-3, -2).contiguous()
    sa = (sa if byte_scale else sa.view(torch.float8_e8m0fnu)).npu()
    if ta:
        sa = sa.transpose(-3, -2)
    if bad_scale:
        sb = sb.transpose(-3, -2).contiguous()
    if not scale_nz and tb:
        sb = sb.transpose(-3, -2).contiguous()
    sb = (sb if byte_scale else sb.view(torch.float8_e8m0fnu)).npu()
    if scale_nz:
        cast = {'customize_dtype': torch_npu.float8_e8m0fnu,
                'input_dtype': torch_npu.float8_e8m0fnu} if byte_scale else {}
        sb = torch_npu.npu_format_cast(sb, 29, **cast)
    elif tb:
        sb = sb.transpose(-3, -2)
    return (x, w, sb, sa), expected


def public_call(fp4):
    def call(x, w, sb, sa):
        kwargs = {'x1_dtype': torch_npu.float4_e2m1fn_x2,
                  'x2_dtype': torch_npu.float4_e2m1fn_x2} if fp4 else {}
        return torch_npu.npu_quant_matmul(
            x, w, sb, pertoken_scale=sa, output_dtype=torch.float32,
            scale_dtype=torch_npu.float8_e8m0fnu,
            pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
            group_sizes=[1, 1, 32], **kwargs)
    return call


class DirectAclnn:
    def __init__(self):
        self.base = ct.CDLL('libopapi.so')
        self.api = ct.CDLL(os.environ['QBMM_CUSTOM_OPAPI'])
        self.base.aclCreateTensor.restype = ct.c_void_p
        self.base.aclCreateTensor.argtypes = [ct.POINTER(ct.c_int64), ct.c_uint64, ct.c_int,
                                            ct.POINTER(ct.c_int64), ct.c_int64, ct.c_int,
                                            ct.POINTER(ct.c_int64), ct.c_uint64, ct.c_void_p]
        self.base.aclDestroyTensor.argtypes = [ct.c_void_p]

    def descriptor(self, t, dtype, private=False, fp4=False):
        shape, stride = list(t.shape), list(t.stride())
        fmt = 29 if private else 2
        if private:
            from torchair.core import _npu_graph_executor
            storage = list(_npu_graph_executor.GetNpuStorageSizes(t))
        else:
            storage = shape.copy()
        if fp4:
            shape[-1] *= 2
            stride = [s * 2 for s in stride[:-1]] + [1]
            storage[-1] *= 2
        arr = lambda vals: (ct.c_int64 * len(vals))(*vals)
        result = self.base.aclCreateTensor(arr(shape), len(shape), dtype, arr(stride), 0,
                                          fmt, arr(storage), len(storage), t.data_ptr())
        if not result:
            raise RuntimeError('aclCreateTensor failed')
        return result

    def call(self, args, expected, fp4, ta, tb, weight_nz):
        torch.npu.synchronize()  # Flush Torch producers before submitting raw ACLNN work.
        x, w, sb, sa = args
        x = x.transpose(-1, -2) if ta else x
        w = w.transpose(-1, -2) if tb else w
        sa = sa.transpose(-3, -2) if ta else sa
        y = torch.empty_like(expected, device='npu')
        tensors = []
        try:
            tensors = [self.descriptor(x, 40 if fp4 else 36, fp4=fp4),
                       self.descriptor(w, 40 if fp4 else 36, private=weight_nz, fp4=fp4),
                       self.descriptor(sa, 37), self.descriptor(sb, 37, private=True),
                       self.descriptor(y, 0)]
            prefix = 'aclnnQuantMatmulWeightNz' if weight_nz else 'aclnnQuantMatmulV5'
            query, execute = getattr(self.api, prefix + 'GetWorkspaceSize'), getattr(self.api, prefix)
            query.argtypes = [ct.c_void_p] * 9 + [ct.c_bool, ct.c_bool, ct.c_int64, ct.c_void_p,
                                                ct.POINTER(ct.c_uint64), ct.POINTER(ct.c_void_p)]
            query.restype = execute.restype = ct.c_int
            execute.argtypes = [ct.c_void_p, ct.c_uint64, ct.c_void_p, ct.c_void_p]
            workspace, executor = ct.c_uint64(), ct.c_void_p()
            status = query(*tensors[:4], None, None, None, None, None, ta, tb,
                           (1 << 32) | (1 << 16) | 32, tensors[-1], ct.byref(workspace), ct.byref(executor))
            if status:
                raise RuntimeError(f'{prefix}GetWorkspaceSize rejected input: {status}')
            memory = torch.empty(workspace.value, dtype=torch.uint8, device='npu')
            status = execute(memory.data_ptr() if workspace.value else None, workspace.value,
                             executor, torch.npu.current_stream().npu_stream)
            if status:
                raise RuntimeError(f'{prefix} failed: {status}')
            torch.npu.synchronize()
            return y
        finally:
            for t in tensors:
                self.base.aclDestroyTensor(t)


def compiled_call(mode, fp4):
    call = public_call(fp4)
    if mode == 'eager':
        return call
    import torchair
    config = torchair.CompilerConfig()
    if mode in ('aclgraph', 'aclgraph_clone'):
        config.mode = 'reduce-overhead'
        config.debug.aclgraph.clone_input = mode == 'aclgraph_clone'
    elif mode == 'npugraph_ex':
        config.mode = 'npugraph_ex'
        config.debug.aclgraph.clone_input = False
    return torch.compile(call, backend=torchair.get_npu_backend(compiler_config=config), dynamic=False, fullgraph=True)


def resolved_api_library(name):
    """Record the real op-plugin symbol target so tests cannot silently use the stock API."""
    lib = ct.CDLL(str(Path(torch_npu.__file__).parent / 'lib/libtorch_npu.so'))
    getter = getattr(lib, '_Z16GetOpApiFuncAddrPKc')
    getter.restype, getter.argtypes = ct.c_void_p, [ct.c_char_p]
    pointer = getter((name + 'GetWorkspaceSize').encode())
    class DlInfo(ct.Structure):
        _fields_ = [('file', ct.c_char_p), ('base', ct.c_void_p),
                    ('symbol', ct.c_char_p), ('address', ct.c_void_p)]
    info = DlInfo()
    dladdr = ct.CDLL(None).dladdr
    dladdr.argtypes = [ct.c_void_p, ct.POINTER(DlInfo)]
    if not pointer or not dladdr(pointer, ct.byref(info)):
        raise RuntimeError(f'Cannot resolve {name}')
    return info.file.decode()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['eager', 'ge', 'aclgraph', 'aclgraph_clone', 'npugraph_ex', 'direct'], required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--byte-scale', action='store_true', help='Exercise the existing uint8 + E8M0 dtype arguments.')
    options = parser.parse_args()
    torch.npu.set_device(0)
    libraries = {name: resolved_api_library(name) for name in ('aclnnQuantMatmulV5', 'aclnnQuantMatmulWeightNz')}
    if os.environ.get('QBMM_CUSTOM_OPAPI'):
        expected_library = Path(os.environ['QBMM_CUSTOM_OPAPI']).resolve()
        assert all(Path(name).resolve() == expected_library for name in libraries.values()), libraries
    print(json.dumps({'api_libraries': libraries, 'torch_npu_path': torch_npu.__file__}), flush=True)
    records = []
    direct = DirectAclnn() if options.mode == 'direct' else None
    specs = list(itertools.product((False, True), (False, True), (False, True), (False, True)))
    if options.smoke:
        specs = [(False, False, True, False), (True, False, True, False)]
    for fp4, ta, tb, weight_nz in specs:
        batch = 'ab' if ta and tb else ('a' if ta else ('b' if tb else 'none'))
        weight_nz_limit = fp4 and ta and weight_nz  # Existing MXFP4 WeightNZ API constraint.
        if weight_nz_limit:
            entry = dict(fp4=fp4, ta=ta, tb=tb, weight_nz=weight_nz, mode=options.mode,
                         byte_scale=options.byte_scale, status='skipped_existing_limit',
                         reason='Existing MXFP4 WeightNZ requires transposeX1=False.')
            records.append(entry)
            print(json.dumps(entry), flush=True)
            continue
        cases = [(False, False), (True, False), (False, True)] if tb else [(False, False)]
        for equal_axes, bad_scale in cases:
            if options.mode not in ('eager', 'direct'):
                torch._dynamo.reset()
            name = dict(fp4=fp4, ta=ta, tb=tb, weight_nz=weight_nz, batch=batch,
                        equal_axes=equal_axes, bad_scale=bad_scale, mode=options.mode,
                        byte_scale=options.byte_scale)
            stage = 'prepare'
            try:
                args, expected = make_case(fp4, ta, tb, weight_nz, batch, equal_axes, bad_scale,
                                           byte_scale=options.byte_scale)
                stage = 'operator'
                if direct:
                    result = direct.call(args, expected, fp4, ta, tb, weight_nz)
                else:
                    call = compiled_call(options.mode, fp4)
                    result = call(*args)
                    if options.mode != 'eager':
                        result = call(*args)  # capture replay / reuse compiled graph
                torch.npu.synchronize()
                error = float((result.cpu() - expected).abs().max())
                name.update(status='unexpected_accept' if bad_scale
                            else ('pass' if error < 1e-3 else 'wrong_result'), max_error=error)
            except Exception as exc:
                status = 'error'
                if stage == 'operator':
                    if bad_scale:
                        status = 'expected_reject'
                name.update(status=status,
                            stage=stage, error=str(exc)[:2500])
            records.append(name)
            print(json.dumps(name), flush=True)
    if options.mode == 'eager':
        for fp4 in (False, True):
            entry = dict(mode='eager', fp4=fp4, regression='ND scale keeps its transpose check')
            try:
                args, expected = make_case(fp4, False, True, False, scale_nz=False,
                                           byte_scale=options.byte_scale)
                call = public_call(fp4)
                y = call(*args)
                torch.npu.synchronize()
                assert float((y.cpu() - expected).abs().max()) < 1e-3
                x, w, sb, sa = args
                mismatch, _ = make_case(fp4, False, False, False, scale_nz=False,
                                         byte_scale=options.byte_scale)
                try:
                    call(x, w, mismatch[2], sa)
                    raise AssertionError('ND B/scale transpose mismatch was accepted')
                except RuntimeError as exc:
                    assert "transpose are not same" in str(exc), str(exc)
                entry['status'] = 'pass'
            except Exception as exc:
                entry.update(status='error', error=str(exc)[:2500])
            records.append(entry)
            print(json.dumps(entry), flush=True)
    summary = dict(torch=torch.__version__, torch_npu=torch_npu.__version__,
                   torch_npu_path=torch_npu.__file__, api_libraries=libraries, records=records)
    if options.output:
        options.output.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    if any(r['status'] not in ('pass', 'expected_reject', 'skipped_existing_limit') for r in records):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
