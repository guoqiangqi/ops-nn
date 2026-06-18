#!/usr/bin/env python3
"""Compare a pure memory-copy baseline against our Fast Hadamard ops, called the
idiomatic way: torch.ops.ascend_ops_nn.fast_hadamard / fast_hadamard_dynamic_quant
(the ecosystem torch binding), standard + fused int4 dynamic quant.

The copy baseline is pto-kernels' traffic_copy.cpp (the apples-to-apples vector-path
memory ceiling), JIT-compiled here. Timing uses NPU events, warmup+repeats, and a
rotating buffer pool to defeat cross-launch L2 reuse -- mirrors benchmark_npu_us.

Verdict: if copy ~= fht the op is memory-bound (ratio ~1.0); if fht >> copy it
is compute-bound (ratio grows with log2(N)).

Run on the NPU server container only, AFTER building+installing the ascend_ops_nn
extension (build.sh --pkg --experimental). Override the pto-kernels location with
PTO_KERNELS_DIR (default /workspace/pto-kernels).
"""
import argparse
import importlib.util
import math
import os
import sys

import torch
import torch_npu  # noqa: F401  (registers the npu backend)
import ascend_ops_nn  # noqa: F401  (registers torch.ops.ascend_ops_nn.*)

PTO = os.environ.get("PTO_KERNELS_DIR", "/workspace/pto-kernels")
FH = f"{PTO}/examples/jit_cpp/fast_hadamard"
# jit_util_common lives in FH; the per-kernel jit_util_* import from it.
sys.path.insert(0, FH)
sys.path.insert(0, f"{PTO}/python")


def load_mod(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# Only the copy baseline comes from pto JIT; the FHT ops are our installed torch.ops.
ju_copy = load_mod(f"{FH}/fuse_int4_dynamic_quant/jit_util_traffic_copy.py", "ju_copy")


def bench_us(call, warmup, repeats, flush_buf=None):
    """NPU-event wall-clock, mean us/launch -- mirrors benchmark_npu_us."""
    for i in range(warmup):
        call(i)
    torch.npu.synchronize()
    if flush_buf is not None:
        flush_buf.zero_()  # evict L2 once before the timed run
        torch.npu.synchronize()
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    for i in range(repeats):
        call(warmup + i)
    end.record()
    torch.npu.synchronize()
    return start.elapsed_time(end) / repeats * 1e3  # ms -> us


def gbs(eff_bytes, us):
    return eff_bytes / (us * 1e3) if us > 0 else 0.0


def pool(factory, n):
    return [factory() for _ in range(n)]


# Bench-only torch binding for the installed aclnnRotateQuant op (cube-matmul rotate +
# int8 dynamic quant). Kept as an inline string -- NOT a .cpp under the op dir -- so the
# op's add_sources() GLOB_RECURSE *.cpp does not sweep it into the ascend_ops_nn build.
# The acl stream is passed from Python so this TU links only -lascendcl -lcust_opapi.
_ROTATE_BINDING_SRC = r"""
#include <torch/extension.h>
#include <cstdint>
#include <tuple>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_rotate_quant.h"
namespace {
aclTensor* WrapTensor(const at::Tensor& t, aclDataType dt) {
  std::vector<int64_t> shape(t.sizes().begin(), t.sizes().end());
  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = (int64_t)shape.size() - 2; i >= 0; --i) strides[i] = shape[i + 1] * strides[i + 1];
  return aclCreateTensor(shape.data(), shape.size(), dt, strides.data(), 0, ACL_FORMAT_ND,
                         shape.data(), shape.size(), const_cast<void*>(t.data_ptr()));
}
void* EnsureWs(uint64_t need, void*& buf, uint64_t& cap) {
  if (need > cap) { if (buf) aclrtFree(buf); aclrtMalloc(&buf, need, ACL_MEM_MALLOC_HUGE_FIRST); cap = need; }
  return need ? buf : nullptr;
}
std::tuple<at::Tensor, at::Tensor> RotateQuant(const at::Tensor& x_in, const at::Tensor& rot_in,
                                               int64_t stream_ptr) {
  at::Tensor x = x_in.contiguous(), rot = rot_in.contiguous();
  auto stream = reinterpret_cast<aclrtStream>(stream_ptr);
  const int64_t b = x.size(0), n = x.size(1);
  at::Tensor y = at::empty({b, n}, x.options().dtype(at::kChar));
  at::Tensor scale = at::empty({b}, x.options().dtype(at::kFloat));
  aclTensor* xt = WrapTensor(x, ACL_FLOAT16);
  aclTensor* rt = WrapTensor(rot, ACL_FLOAT16);
  aclTensor* yt = WrapTensor(y, ACL_INT8);
  aclTensor* st = WrapTensor(scale, ACL_FLOAT);
  char roundMode[] = "rint";
  uint64_t ws = 0; aclOpExecutor* exec = nullptr;
  aclnnRotateQuantGetWorkspaceSize(xt, rt, nullptr, -1, roundMode, 0, 0.0, false, yt, st, &ws, &exec);
  static void* buf = nullptr; static uint64_t cap = 0;
  aclnnRotateQuant(EnsureWs(ws, buf, cap), ws, exec, stream);
  aclDestroyTensor(xt); aclDestroyTensor(rt); aclDestroyTensor(yt); aclDestroyTensor(st);
  return std::make_tuple(y, scale);
}
}  // namespace
TORCH_LIBRARY(rotate_baseline, m) {
  m.def("rotate_quant(Tensor x, Tensor rotation, int stream) -> (Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(rotate_baseline, PrivateUse1, m) { m.impl("rotate_quant", &RotateQuant); }
"""


def load_rotate_quant():
    """JIT-build the bench-only torch binding for the installed aclnnRotateQuant op
    (the cube-matmul rotate + int8 dynamic-quant baseline). Returns the op callable, or
    None if rotate_quant was not built into the custom package (skip the comparison)."""
    import tempfile
    from torch.utils.cpp_extension import load

    ascend = os.environ.get("ASCEND_TOOLKIT_HOME") or os.environ.get("ASCEND_HOME_PATH") \
        or "/usr/local/Ascend/cann"
    vendor = os.environ.get("CUSTOM_OP_VENDOR", "custom_nn")
    api = f"{ascend}/opp/vendors/{vendor}/op_api"
    try:
        src_dir = tempfile.mkdtemp(prefix="rotate_baseline_")
        src = os.path.join(src_dir, "rotate_quant_torch_binding.cpp")
        with open(src, "w") as f:
            f.write(_ROTATE_BINDING_SRC)
        load(
            name="rotate_baseline_ext",
            sources=[src],
            extra_include_paths=[f"{ascend}/include", f"{api}/include"],
            extra_ldflags=[
                f"-L{ascend}/lib64", "-lascendcl", "-lnnopbase", "-lacl_op_compiler",
                f"-L{api}/lib", "-lcust_opapi", f"-Wl,-rpath,{api}/lib",
            ],
            extra_cflags=["-O2", "-std=c++17"],
            verbose=False,
            is_python_module=False,  # TORCH_LIBRARY-only .so: dlopen for registration, no PyInit_
        )
        return torch.ops.rotate_baseline.rotate_quant
    except Exception as e:  # noqa: BLE001
        print(f"[WARN] rotate_quant baseline unavailable ({type(e).__name__}: {e}); "
              f"build+install it with: build.sh --pkg --soc=ascend910b --ops=rotate_quant")
        return None


def hadamard_matrix(n, dev):
    """n x n Sylvester (+-1) Hadamard rotation matrix, fp16 on device."""
    h = torch.ones(1, 1, dtype=torch.float16)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h.to(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=50)
    ap.add_argument("--pool", type=int, default=8, help="distinct buffers, rotated")
    ap.add_argument("--flush", action="store_true", help="256MB cache.zero_() before timing")
    ap.add_argument("--batches", type=int, nargs="+", default=[8192])
    ap.add_argument("--dims", type=int, nargs="+", default=[128, 256, 512, 1024, 2048])
    ap.add_argument("--hadamard-n", type=int, default=0, help="0 => full N (=n)")
    args = ap.parse_args()

    # The physical NPU is chosen via ASCEND_RT_VISIBLE_DEVICES (Ascend's CUDA_VISIBLE_DEVICES
    # analog), which the runtime remaps to logical device 0 -- so no --device flag is needed.
    torch.npu.set_device(0)
    dev = "npu:0"

    print("Compiling pto traffic_copy.cpp baseline; FHT via torch.ops.ascend_ops_nn ...")
    copy_fn = ju_copy.jit_compile(f"{FH}/fuse_int4_dynamic_quant/traffic_copy.cpp", verbose=False, device=dev)
    fast_hadamard = torch.ops.ascend_ops_nn.fast_hadamard
    fast_hadamard_dynamic_quant = torch.ops.ascend_ops_nn.fast_hadamard_dynamic_quant
    # Apples-to-apples baseline for the dynamic op: cube-matmul rotate + int8 dynamic quant.
    rotate_quant = load_rotate_quant()
    npu_stream = torch.npu.current_stream().npu_stream
    print(f"block_dim: copy={copy_fn.block_dim} (x2 vector cores)"
          f"{'' if rotate_quant else '  [rotate_quant baseline OFF]'}\n")

    flush_buf = torch.empty(256 * 1024 * 1024, dtype=torch.int8, device=dev) if args.flush else None

    hdr = (f"{'batch':>6} {'N':>6} {'hadN':>5} {'copy_us':>8} {'fht_us':>8} {'dyn_us':>8} "
           f"{'rotq_us':>8} {'fht/cp':>7} {'dyn/cp':>7} {'dyn/rq':>7} "
           f"{'cp_GBs':>8} {'fht_GBs':>8} {'dyn_GBs':>8}")
    print(hdr)
    print("-" * len(hdr))

    for n in args.dims:
        log2n = int(math.log2(n))
        hn = n if args.hadamard_n in (0, n) else min(args.hadamard_n, n)
        log2hn = int(math.log2(hn))
        for b in args.batches:
            # ---- standard FHT (torch.ops): out-of-place fp16[b,n], reads+writes b*n*2 bytes ----
            had_x = pool(lambda: torch.randn(b, n, device=dev, dtype=torch.float16), args.pool)
            had_y = pool(lambda: torch.empty(b, n, device=dev, dtype=torch.float16), args.pool)
            had_eff = 2 * b * n * 2  # read x + write y, fp16
            had_us = bench_us(lambda i: fast_hadamard(had_x[i % args.pool], had_y[i % args.pool]),
                              args.warmup, args.repeats, flush_buf)

            # ---- copy baseline matched to the standard FHT traffic ----
            cp_bytes = b * n * 2  # copy reads this and writes this => 2x = had_eff
            cp_pool = pool(lambda: torch.empty(cp_bytes, device=dev, dtype=torch.int8), args.pool)
            cp_dst = pool(lambda: torch.empty(cp_bytes, device=dev, dtype=torch.int8), args.pool)
            cp_us = bench_us(lambda i: copy_fn(cp_pool[i % args.pool], cp_dst[i % args.pool]),
                             args.warmup, args.repeats, flush_buf)

            # ---- fused FHT + int4 dynamic quant (torch.ops): hn=0 => whole row ----
            dx = pool(lambda: torch.randn(b, n, device=dev, dtype=torch.float16), args.pool)
            dy = pool(lambda: torch.empty(b, n // 2, device=dev, dtype=torch.int8), args.pool)
            ds = pool(lambda: torch.empty(b, device=dev, dtype=torch.float32), args.pool)
            dyn_hn = 0 if args.hadamard_n in (0, n) else hn
            dyn_eff = b * n * 2 + b * n // 2 + b * 4
            dyn_us = bench_us(
                lambda i: fast_hadamard_dynamic_quant(dx[i % args.pool], dyn_hn,
                                                      dy[i % args.pool], ds[i % args.pool]),
                args.warmup, args.repeats, flush_buf)

            # ---- apples-to-apples baseline: rotate_quant (cube matmul rotate + int8 quant).
            # RotateQuant requires K=N=n with K<=1024, N>=128 -> only time in that range.
            rotq_us = -1.0
            if rotate_quant is not None and 128 <= n <= 1024:
                rot = hadamard_matrix(n, dev)  # constant [n, n] rotation, shared across the pool
                rqx = pool(lambda: torch.randn(b, n, device=dev, dtype=torch.float16), args.pool)
                rotq_us = bench_us(
                    lambda i: rotate_quant(rqx[i % args.pool], rot, npu_stream),
                    args.warmup, args.repeats, flush_buf)

            rotq_str = f"{rotq_us:>8.2f}" if rotq_us >= 0 else f"{'-':>8}"
            dyn_rq = f"{dyn_us / rotq_us:>7.2f}" if rotq_us > 0 else f"{'-':>7}"
            print(f"{b:>6} {n:>6} {hn:>5} {cp_us:>8.2f} {had_us:>8.2f} {dyn_us:>8.2f} "
                  f"{rotq_str} {had_us/cp_us:>7.2f} {dyn_us/cp_us:>7.2f} {dyn_rq} "
                  f"{gbs(had_eff, cp_us):>8.1f} {gbs(had_eff, had_us):>8.1f} {gbs(dyn_eff, dyn_us):>8.1f}")


if __name__ == "__main__":
    main()
