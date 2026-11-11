# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Standalone SiTU-GLU vector kernel for the shared-expert FFN sample."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import os

import torch
import torch_npu  # noqa: F401
from cannbotdsl import MemLoc, ProfileSpec, TensorSpec, dtypes, make_layout
from cannbotdsl import compile as dsl_compile
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang.constexpr import const_expr
from cannbotdsl.lang.host import host
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops import reg as rr
from cannbotdsl.ops.arch import get_block_idx, get_block_num
from cannbotdsl.ops.info import get_platform_info
from cannbotdsl.ops.memcpy import mem_copy

__all__ = ["situ_glu_pair"]

VL = 64
TANH_CLAMP = 8.8


def _make_buffer(location, dtype, shape):
    return Buffer(location, dtype, make_layout(shape))


_TARGET_VECTOR_NUM = {"dav-3510": 64}


@dataclass(frozen=True)
class SituGluTiling:
    """Runtime constants for the vector activation stage."""

    m: int
    n: int
    beta: float
    linear_beta: float
    core_count: int
    half: int
    full_vectors: int
    tail: int

    @classmethod
    def build(cls, m, n, beta, linear_beta, stream):
        half = n
        if half <= 0:
            raise ValueError("N must be greater than 1")
        info = get_platform_info(stream=stream)
        available = int(info.vector_core_num)
        if available <= 0:
            # ARM packaging compiles without an NPU; fall back to the
            # compile target's static core count.
            arch = (
                os.environ.get("CANNBOTDSL_NPU_ARCH") or info.npu_arch or ""
            ).strip().lower()
            available = _TARGET_VECTOR_NUM.get(
                arch, int(os.environ.get("CANNBOTDSL_AIV_NUM", "0"))
            )
        if available <= 0:
            raise RuntimeError(
                "cannot determine the NPU vector core count; "
                "set CANNBOTDSL_AIV_NUM for cross-compilation"
            )
        full_vectors = half // VL
        return cls(
            int(m),
            int(n),
            float(beta),
            float(linear_beta),
            min(available, max(1, int(m))),
            half,
            full_vectors,
            half - full_vectors * VL,
        )


@kernel(
    profile=ProfileSpec(
        name="situ_glu",
        op_type="SituGlu",
        inputs=("gate_gm", "up_gm"),
        outputs=("y_gm",),
    )
)
class SituGluMulKernel:
    """One vector task per output row; AIV blocks stripe the M rows."""

    def __init__(self, tiling: SituGluTiling):
        self.tiling = tiling
        self.half = tiling.half
        self.inv_beta = 1.0 / tiling.beta
        self.use_linear = tiling.linear_beta > 0.0
        self.inv_linear = 1.0 / tiling.linear_beta if self.use_linear else 0.0
        self.gate_ub = _make_buffer(MemLoc.UB, dtypes.bfloat16, (self.half,))
        self.up_ub = _make_buffer(MemLoc.UB, dtypes.bfloat16, (self.half,))
        self.out_ub = _make_buffer(MemLoc.UB, dtypes.bfloat16, (self.half,))

    @jit
    def _accumulate_row(self, gate_gm, up_gm, y_gm, row):
        half = self.half
        gate_src = gate_gm[row, 0:half].flatten()
        up_src = up_gm[row, 0:half].flatten()

        mem_copy(self.gate_ub, gate_src)
        mem_copy(self.up_ub, up_src)

        with vf(mode="simd"):
            full_mask = rr.full_mask()
            one = rr.vdups(1.0, dtypes.float32, mask=full_mask)
            two = rr.vdups(2.0, dtypes.float32, mask=full_mask)

            for segment in range(self.tiling.full_vectors):
                offset = segment * VL
                gate = rr.vcast(
                    rr.vload_unpack(
                        self.gate_ub,
                        offset,
                        unpack_mode=rr.UnpackMode.B16_TO_B32,
                    ),
                    dtypes.float32,
                    mask=full_mask,
                )
                up = rr.vcast(
                    rr.vload_unpack(
                        self.up_ub,
                        offset,
                        unpack_mode=rr.UnpackMode.B16_TO_B32,
                    ),
                    dtypes.float32,
                    mask=full_mask,
                )
                gate = rr.vmaxs(
                    rr.vmins(gate, TANH_CLAMP, mask=full_mask),
                    -TANH_CLAMP,
                    mask=full_mask,
                )
                tanh_z = rr.vexp(
                    rr.vmuls(
                        rr.vmuls(gate, self.inv_beta, mask=full_mask),
                        2.0,
                        mask=full_mask,
                    ),
                    mask=full_mask,
                )
                tanh_gate = rr.vsub(
                    one,
                    rr.vdiv(two, rr.vadd(tanh_z, one, mask=full_mask), mask=full_mask),
                    mask=full_mask,
                )
                sigmoid_gate = rr.vdiv(
                    one,
                    rr.vadd(
                        one,
                        rr.vexp(rr.vmuls(gate, -1.0, mask=full_mask), mask=full_mask),
                        mask=full_mask,
                    ),
                    mask=full_mask,
                )
                situ_a = rr.vmul(
                    rr.vmuls(tanh_gate, self.tiling.beta, mask=full_mask),
                    sigmoid_gate,
                    mask=full_mask,
                )

                if const_expr(self.use_linear):
                    up_clamped = rr.vmaxs(
                        rr.vmins(
                            rr.vmuls(up, self.inv_linear, mask=full_mask),
                            TANH_CLAMP,
                            mask=full_mask,
                        ),
                        -TANH_CLAMP,
                        mask=full_mask,
                    )
                    up_exp = rr.vexp(
                        rr.vmuls(up_clamped, 2.0, mask=full_mask), mask=full_mask
                    )
                    up_tanh = rr.vsub(
                        one,
                        rr.vdiv(
                            two, rr.vadd(up_exp, one, mask=full_mask), mask=full_mask
                        ),
                        mask=full_mask,
                    )
                    up_prime = rr.vmuls(
                        up_tanh, self.tiling.linear_beta, mask=full_mask
                    )
                else:
                    up_prime = up

                out = rr.vmul(situ_a, up_prime, mask=full_mask)
                rr.vstore_pack(
                    self.out_ub,
                    offset,
                    rr.vcast(out, dtypes.bfloat16, mask=full_mask),
                    full_mask,
                    pack_mode=rr.PackMode.B32_TO_B16,
                )

            if const_expr(self.tiling.tail != 0):
                offset = self.tiling.full_vectors * VL
                tail_mask = rr.update_mask(self.tiling.tail, elem_bits=32)[0]
                gate = rr.vcast(
                    rr.vload_unpack(
                        self.gate_ub,
                        offset,
                        unpack_mode=rr.UnpackMode.B16_TO_B32,
                    ),
                    dtypes.float32,
                    mask=tail_mask,
                )
                up = rr.vcast(
                    rr.vload_unpack(
                        self.up_ub,
                        offset,
                        unpack_mode=rr.UnpackMode.B16_TO_B32,
                    ),
                    dtypes.float32,
                    mask=tail_mask,
                )
                gate = rr.vmaxs(
                    rr.vmins(gate, TANH_CLAMP, mask=tail_mask),
                    -TANH_CLAMP,
                    mask=tail_mask,
                )
                tanh_z = rr.vexp(
                    rr.vmuls(
                        rr.vmuls(gate, self.inv_beta, mask=tail_mask),
                        2.0,
                        mask=tail_mask,
                    ),
                    mask=tail_mask,
                )
                tanh_gate = rr.vsub(
                    one,
                    rr.vdiv(two, rr.vadd(tanh_z, one, mask=tail_mask), mask=tail_mask),
                    mask=tail_mask,
                )
                sigmoid_gate = rr.vdiv(
                    one,
                    rr.vadd(
                        one,
                        rr.vexp(rr.vmuls(gate, -1.0, mask=tail_mask), mask=tail_mask),
                        mask=tail_mask,
                    ),
                    mask=tail_mask,
                )
                situ_a = rr.vmul(
                    rr.vmuls(tanh_gate, self.tiling.beta, mask=tail_mask),
                    sigmoid_gate,
                    mask=tail_mask,
                )
                if const_expr(self.use_linear):
                    up_clamped = rr.vmaxs(
                        rr.vmins(
                            rr.vmuls(up, self.inv_linear, mask=tail_mask),
                            TANH_CLAMP,
                            mask=tail_mask,
                        ),
                        -TANH_CLAMP,
                        mask=tail_mask,
                    )
                    up_exp = rr.vexp(
                        rr.vmuls(up_clamped, 2.0, mask=tail_mask), mask=tail_mask
                    )
                    up_tanh = rr.vsub(
                        one,
                        rr.vdiv(
                            two, rr.vadd(up_exp, one, mask=tail_mask), mask=tail_mask
                        ),
                        mask=tail_mask,
                    )
                    up_prime = rr.vmuls(
                        up_tanh, self.tiling.linear_beta, mask=tail_mask
                    )
                else:
                    up_prime = up
                out = rr.vmul(situ_a, up_prime, mask=tail_mask)
                rr.vstore_pack(
                    self.out_ub,
                    offset,
                    rr.vcast(out, dtypes.bfloat16, mask=tail_mask),
                    tail_mask,
                    pack_mode=rr.PackMode.B32_TO_B16,
                )

        mem_copy(y_gm[row, 0:half].flatten(), self.out_ub)

    def __call__(self, gate_gm, up_gm, y_gm):
        block_idx = get_block_idx()
        block_num = get_block_num()
        for row in range(block_idx, self.tiling.m, block_num):
            self._accumulate_row(gate_gm, up_gm, y_gm, row)


class _SituGluLauncher:
    def __init__(self, tiling: SituGluTiling):
        self.tiling = tiling

    @host
    def run(self, gate_gm, up_gm, y_gm):
        kernel_instance = SituGluMulKernel(self.tiling)
        kernel_instance[self.tiling.core_count](gate_gm, up_gm, y_gm)


@lru_cache(maxsize=64)
def _compile_situ_glu(tiling: SituGluTiling):
    gate_spec = TensorSpec(
        (tiling.m, tiling.half), dtypes.bfloat16, stride=(tiling.half, 1)
    )
    up_spec = TensorSpec(
        (tiling.m, tiling.half), dtypes.bfloat16, stride=(tiling.half, 1)
    )
    y_spec = TensorSpec(
        (tiling.m, tiling.half), dtypes.bfloat16, stride=(tiling.half, 1)
    )
    return dsl_compile(_SituGluLauncher(tiling).run, gate_spec, up_spec, y_spec)


def _launch_situ_glu_pair(gate, up, beta, linear_beta, out=None):
    m, n = gate.shape
    if up.shape != (m, n) or up.device != gate.device or up.dtype != gate.dtype:
        raise ValueError("up must match gate shape/device/dtype")
    if not up.is_contiguous():
        raise ValueError("up must be contiguous")
    if out is not None and (
        out.dtype != torch.bfloat16
        or out.shape != (m, n)
        or out.device != gate.device
        or not out.is_contiguous()
    ):
        raise ValueError("out must be contiguous bfloat16 with shape (M, N)")
    y = (
        torch.empty((m, n), dtype=torch.bfloat16, device=gate.device)
        if out is None
        else out
    )
    with torch.npu.device(gate.device):
        stream = torch.npu.current_stream(gate.device)
        tiling = SituGluTiling.build(m, n, beta, linear_beta, stream)
        compiled = _compile_situ_glu(tiling)
        compiled(gate, up, y)
    return y


def situ_glu_pair(gate, up, *, beta=1.0, linear_beta=0.0, out=None):
    """Apply SiTU-GLU to the gate/up pair directly; returns ``(M,N)``."""
    if gate.dtype != torch.bfloat16 or gate.dim() != 2:
        raise ValueError("gate must be a 2D bfloat16 tensor")
    if up.dtype != torch.bfloat16 or up.dim() != 2:
        raise ValueError("up must be a 2D bfloat16 tensor")
    if gate.shape != up.shape:
        raise ValueError("gate and up must have the same shape")
    return _launch_situ_glu_pair(gate, up, beta, linear_beta, out)
