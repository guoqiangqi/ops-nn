#!/usr/bin/env python3
"""Replicate pto-kernels' timing methodology to compare a pure memory-copy
baseline against the Fast Hadamard kernels (standard + fused int4 dynamic quant).

Self-contained: imports only the pto `jit_util_*` modules (which need
`jit_util_common`, NOT `bench_common`). Times with NPU events, warmup+repeats,
and a rotating buffer pool to defeat cross-launch L2 reuse -- exactly like
examples/.../bench_common.py::benchmark_npu_us.

Verdict: if copy ~= fht the op is memory-bound (ratio ~1.0); if fht >> copy it
is compute-bound (ratio grows with log2(N)).

Run on the NPU server container only. Override the pto-kernels location with
PTO_KERNELS_DIR (default /workspace/pto-kernels).
"""
import argparse
import importlib.util
import math
import os
import sys

import torch
import torch_npu  # noqa: F401  (registers the npu backend)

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


# Import the three loaders by explicit path (unique names, no collision).
ju_copy = load_mod(f"{FH}/fuse_int4_dynamic_quant/jit_util_traffic_copy.py", "ju_copy")
ju_had = load_mod(f"{FH}/standard/jit_util_hadamard.py", "ju_had")
ju_dyn = load_mod(
    f"{FH}/fuse_int4_dynamic_quant/jit_util_hadamard_dynamic_quant.py", "ju_dyn"
)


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=50)
    ap.add_argument("--pool", type=int, default=8, help="distinct buffers, rotated")
    ap.add_argument("--flush", action="store_true", help="256MB cache.zero_() before timing")
    ap.add_argument("--batches", type=int, nargs="+", default=[8192])
    ap.add_argument("--dims", type=int, nargs="+", default=[128, 256, 512, 1024, 2048])
    ap.add_argument("--hadamard-n", type=int, default=0, help="0 => full N (=n)")
    args = ap.parse_args()

    torch.npu.set_device(args.device)
    dev = f"npu:{args.device}"

    print("Compiling traffic_copy.cpp / fast_hadamard.cpp / fast_hadamard_dynamic_quant.cpp ...")
    copy_fn = ju_copy.jit_compile(f"{FH}/fuse_int4_dynamic_quant/traffic_copy.cpp", verbose=False, device=dev)
    had_fn = ju_had.jit_compile(f"{FH}/standard/fast_hadamard.cpp", verbose=False, device=dev)
    dyn_fn = ju_dyn.jit_compile(f"{FH}/fuse_int4_dynamic_quant/fast_hadamard_dynamic_quant.cpp", verbose=False, device=dev)
    print(f"block_dim: copy={copy_fn.block_dim} had={had_fn.block_dim} dyn={dyn_fn.block_dim} "
          f"(x2 vector cores)\n")

    flush_buf = torch.empty(256 * 1024 * 1024, dtype=torch.int8, device=dev) if args.flush else None

    hdr = (f"{'batch':>6} {'N':>6} {'hadN':>5} {'copy_us':>8} {'fht_us':>8} {'dyn_us':>8} "
           f"{'fht/cp':>7} {'dyn/cp':>7} {'cp_GBs':>8} {'fht_GBs':>8} {'dyn_GBs':>8}")
    print(hdr)
    print("-" * len(hdr))

    for n in args.dims:
        log2n = int(math.log2(n))
        hn = n if args.hadamard_n in (0, n) else min(args.hadamard_n, n)
        log2hn = int(math.log2(hn))
        for b in args.batches:
            # ---- standard FHT: in-place fp16[b,n], reads+writes b*n*2 bytes ----
            had_pool = pool(lambda: torch.randn(b, n, device=dev, dtype=torch.float16), args.pool)
            had_eff = 2 * b * n * 2  # read + write fp16
            had_us = bench_us(lambda i: had_fn(had_pool[i % args.pool], b, n, log2n),
                              args.warmup, args.repeats, flush_buf)

            # ---- copy baseline matched to the standard FHT traffic ----
            cp_bytes = b * n * 2  # copy reads this and writes this => 2x = had_eff
            cp_pool = pool(lambda: torch.empty(cp_bytes, device=dev, dtype=torch.int8), args.pool)
            cp_dst = pool(lambda: torch.empty(cp_bytes, device=dev, dtype=torch.int8), args.pool)
            cp_us = bench_us(lambda i: copy_fn(cp_pool[i % args.pool], cp_dst[i % args.pool]),
                             args.warmup, args.repeats, flush_buf)

            # ---- fused FHT + int4 dynamic quant ----
            dx = pool(lambda: torch.randn(b, n, device=dev, dtype=torch.float16), args.pool)
            dy = pool(lambda: torch.empty(b, n // 2, device=dev, dtype=torch.int8), args.pool)
            ds = pool(lambda: torch.empty(b, device=dev, dtype=torch.float32), args.pool)
            dyn_eff = b * n * 2 + b * n // 2 + b * 4
            dyn_us = bench_us(
                lambda i: dyn_fn(dx[i % args.pool], dy[i % args.pool], ds[i % args.pool], b, n, hn, log2hn),
                args.warmup, args.repeats, flush_buf)

            print(f"{b:>6} {n:>6} {hn:>5} {cp_us:>8.2f} {had_us:>8.2f} {dyn_us:>8.2f} "
                  f"{had_us/cp_us:>7.2f} {dyn_us/cp_us:>7.2f} "
                  f"{gbs(had_eff, cp_us):>8.1f} {gbs(had_eff, had_us):>8.1f} {gbs(dyn_eff, dyn_us):>8.1f}")


if __name__ == "__main__":
    main()
