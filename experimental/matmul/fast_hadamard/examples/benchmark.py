#!/usr/bin/env python3
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Minimal per-call latency benchmark for the fast Hadamard ops, called via torch.ops.

Self-contained: the copy baseline is a plain torch device-to-device copy (no external
deps). One optional column, rotq_us, times the installed rotate_quant op (cube-matmul
rotate + int8 dynamic quant) as an apples-to-apples baseline for the dynamic op; it shows
'-' unless rotate_quant is built+installed:
    bash build.sh --pkg --soc=ascend910b --ops=rotate_quant && ./build_out/*.run

Run on the NPU server, after installing the ascend_ops_nn extension:
    ASCEND_RT_VISIBLE_DEVICES=<free-id> python3 benchmark.py
"""
import os

import torch
import torch_npu  # noqa: F401  (registers the npu backend)
import ascend_ops_nn  # noqa: F401  (registers torch.ops.ascend_ops_nn.*)

WARMUP, REPEATS, POOL = 10, 50, 8
BATCH = 8192
DIMS = [128, 256, 512, 1024, 2048]


def bench_us(call):
    """Mean us/launch over a rotating buffer pool, timed with NPU events."""
    for i in range(WARMUP):
        call(i)
    torch.npu.synchronize()
    start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
    start.record()
    for i in range(REPEATS):
        call(WARMUP + i)
    end.record()
    torch.npu.synchronize()
    return start.elapsed_time(end) / REPEATS * 1e3  # ms -> us


def pool(factory):
    return [factory() for _ in range(POOL)]


def hadamard_matrix(n, dev):
    """n x n Sylvester (+-1) Hadamard rotation matrix, fp16 on device (rotate_quant input)."""
    h = torch.ones(1, 1, dtype=torch.float16)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h.to(dev)


# Optional rotate_quant baseline: a tiny aclnn-from-torch binding, JIT-compiled at runtime
# (no .cpp under the op dir). It calls the installed aclnnRotateQuant; the acl stream is
# passed from Python so it links only -lascendcl -lcust_opapi.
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
    """JIT-build the optional rotate_quant baseline binding. Returns the op or None."""
    import tempfile
    from torch.utils.cpp_extension import load

    ascend = os.environ.get("ASCEND_TOOLKIT_HOME") or os.environ.get("ASCEND_HOME_PATH") \
        or "/usr/local/Ascend/cann"
    api = f"{ascend}/opp/vendors/custom_nn/op_api"
    try:
        src = os.path.join(tempfile.mkdtemp(prefix="rotate_baseline_"), "rotate_quant_binding.cpp")
        with open(src, "w") as f:
            f.write(_ROTATE_BINDING_SRC)
        load(
            name="rotate_baseline_ext", sources=[src],
            extra_include_paths=[f"{ascend}/include", f"{api}/include"],
            extra_ldflags=[f"-L{ascend}/lib64", "-lascendcl", "-lnnopbase", "-lacl_op_compiler",
                           f"-L{api}/lib", "-lcust_opapi", f"-Wl,-rpath,{api}/lib"],
            extra_cflags=["-O2", "-std=c++17"], verbose=False, is_python_module=False,
        )
        return torch.ops.rotate_baseline.rotate_quant
    except Exception as e:  # noqa: BLE001
        print(f"[INFO] rotate_quant baseline off ({type(e).__name__}); "
              f"build it with: build.sh --pkg --soc=ascend910b --ops=rotate_quant")
        return None


def main():
    torch.npu.set_device(0)  # physical NPU chosen via ASCEND_RT_VISIBLE_DEVICES
    dev = "npu:0"
    rotate_quant = load_rotate_quant()
    npu_stream = torch.npu.current_stream().npu_stream

    hdr = f"{'batch':>6} {'N':>6} {'copy_us':>8} {'fht_us':>8} {'dyn_us':>8} {'rotq_us':>8}"
    print(hdr)
    print("-" * len(hdr))

    for n in DIMS:
        b = BATCH
        x = pool(lambda: torch.randn(b, n, device=dev, dtype=torch.float16))
        y = pool(lambda: torch.empty(b, n, device=dev, dtype=torch.float16))
        dy = pool(lambda: torch.empty(b, n // 2, device=dev, dtype=torch.int8))
        ds = pool(lambda: torch.empty(b, device=dev, dtype=torch.float32))

        copy_us = bench_us(lambda i: y[i % POOL].copy_(x[i % POOL]))
        fht_us = bench_us(lambda i: torch.ops.ascend_ops_nn.fast_hadamard(x[i % POOL], y[i % POOL]))
        dyn_us = bench_us(lambda i: torch.ops.ascend_ops_nn.fast_hadamard_dynamic_quant(
            x[i % POOL], 0, dy[i % POOL], ds[i % POOL]))

        # rotate_quant requires K=N=n with K<=1024, N>=128.
        rotq_us = -1.0
        if rotate_quant is not None and 128 <= n <= 1024:
            rot = hadamard_matrix(n, dev)
            rotq_us = bench_us(lambda i: rotate_quant(x[i % POOL], rot, npu_stream))

        rotq = f"{rotq_us:>8.2f}" if rotq_us >= 0 else f"{'-':>8}"
        print(f"{b:>6} {n:>6} {copy_us:>8.2f} {fht_us:>8.2f} {dyn_us:>8.2f} {rotq}")


if __name__ == "__main__":
    main()
