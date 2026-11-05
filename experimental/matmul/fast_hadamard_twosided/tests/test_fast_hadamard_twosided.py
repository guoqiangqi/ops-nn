#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Validate torch.ops.ascend_ops_nn.fast_hadamard_twosided against an exact reference.

The kernel computes the UNNORMALIZED Hadamard transform: out[row] = H_n @ x[row], where
H_n is the n x n Sylvester (+-1) matrix (no 1/sqrt(n) scaling). It rounds to fp16 only
twice -- once at the L1 turnaround between the two products, once on the output -- so it
is compared against a float64 transform rather than against another fp16 implementation.
"""

import logging

import torch
import torch_npu
import ascend_ops_nn

torch_npu.__name__
ascend_ops_nn.__name__

logging.basicConfig(level=logging.INFO)

HIDDEN_DIMS = [256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
BATCHES = [1, 7, 22, 65, 1024]

TILE_BOUNDARY_DIMS = [256, 1024, 4096]
TILE_BOUNDARY_BATCHES = [1, 2, 3, 31, 32, 33, 47, 64, 65]
TILE_TIER_BATCHES = [5, 11, 23, 47, 95, 191, 383, 512]

REL_RMS_TOL = 1e-3
MAX_ELEMENT_TOL = 1e-2


def fwht_f64(x):
    """Exact natural-order (Sylvester) Walsh-Hadamard transform, on the host in float64.

    The NPU has no float64 and silently falls back to float32 for it, so the reference
    cannot run on device.
    """
    a = x.cpu().double().clone()
    batch, n = a.shape
    half = 1
    while half < n:
        a = a.reshape(batch, n // (2 * half), 2, half)
        upper = a[:, :, 0, :].clone()
        lower = a[:, :, 1, :].clone()
        a = torch.stack((upper + lower, upper - lower), dim=2).reshape(batch, n)
        half *= 2
    return a


def operands(like):
    """The caller-owned Hadamard factor buffers for `like`'s last dim."""
    return torch.ops.ascend_ops_nn.fast_hadamard_twosided_operand(like)


def relative_errors(actual, exact):
    """(relative RMS, worst element) of `actual`, both scaled by the exact RMS."""
    rms = exact.pow(2).mean().sqrt()
    diff = actual - exact
    return (
        (diff.pow(2).mean().sqrt() / rms).item(),
        (diff.abs().max() / rms).item(),
    )


def run_case(batch, n, seed=0, quiet=False):
    torch.manual_seed(seed)
    x_cpu = torch.randn(batch, n, dtype=torch.float16)
    x_npu = x_cpu.npu()
    out_npu = torch.empty_like(x_npu)
    hl, hr = operands(x_npu)
    torch.ops.ascend_ops_nn.fast_hadamard_twosided(x_npu, hl, hr, out_npu)
    torch.npu.synchronize()

    got = out_npu.cpu().double()
    assert torch.isfinite(got).all(), f"non-finite output for batch={batch} n={n}"
    rel_rms, max_element = relative_errors(got, fwht_f64(x_cpu))
    if not quiet:
        logging.info(
            f"batch={batch} n={n}: rel_rms={rel_rms:.3e} max_elem={max_element:.3e}"
        )
    assert rel_rms <= REL_RMS_TOL, (
        f"rel RMS {rel_rms:.3e} too high for batch={batch} n={n}"
    )
    assert max_element <= MAX_ELEMENT_TOL, (
        f"worst element {max_element:.3e} too high for batch={batch} n={n}"
    )
    # The input tensor is read-only to the kernel; a stray store would show up here.
    assert torch.equal(x_npu.cpu(), x_cpu), (
        f"kernel modified its input for batch={batch} n={n}"
    )


def run_rank3_case():
    """Everything but the last dimension is folded into the batch."""
    torch.manual_seed(0)
    x_cpu = torch.randn(3, 5, 1024, dtype=torch.float16)
    x_npu = x_cpu.npu()
    out_npu = torch.empty_like(x_npu)
    hl, hr = operands(x_npu)
    torch.ops.ascend_ops_nn.fast_hadamard_twosided(x_npu, hl, hr, out_npu)
    torch.npu.synchronize()

    got = out_npu.cpu().double().reshape(-1, 1024)
    rel_rms, max_element = relative_errors(got, fwht_f64(x_cpu.reshape(-1, 1024)))
    logging.info(
        f"shape={tuple(x_cpu.shape)}: rel_rms={rel_rms:.3e} max_elem={max_element:.3e}"
    )
    assert rel_rms <= REL_RMS_TOL and max_element <= MAX_ELEMENT_TOL, (
        "rank-3 input mismatch"
    )


def run_inplace_case(batch, n, seed=0):
    """In-place must give bit-for-bit what out-of-place gives on the same input."""
    torch.manual_seed(seed)
    x_cpu = torch.randn(batch, n, dtype=torch.float16)

    x_npu = x_cpu.npu()
    out_npu = torch.empty_like(x_npu)
    hl, hr = operands(x_npu)
    torch.ops.ascend_ops_nn.fast_hadamard_twosided(x_npu, hl, hr, out_npu)

    inplace = x_cpu.npu()
    torch.ops.ascend_ops_nn.fast_hadamard_twosided_(inplace, hl, hr)
    torch.npu.synchronize()

    assert torch.equal(inplace.cpu(), out_npu.cpu()), (
        f"in-place result differs from out-of-place for batch={batch} n={n}"
    )


def run_rejects():
    """Inputs the op must refuse rather than silently mis-compute.

    Every case is a valid pair but for the one defect named, so each exercises the check it
    is named after -- which means x and out must be DISTINCT tensors unless aliasing is the
    defect under test.
    """

    good = torch.randn(8, 1024, dtype=torch.float16).npu()
    hl, hr = operands(good)

    def pair(n, dtype=torch.float16):
        """x defects: the operands are valid for 1024 and the x checks run before theirs."""
        x = torch.randn(8, n, dtype=dtype).npu()
        return x, hl, hr, torch.empty_like(x)

    def alias():
        x = torch.randn(8, 1024, dtype=torch.float16).npu()
        return x, hl, hr, x

    def bad_out(dtype=torch.float16, n=1024):
        x = torch.randn(8, 1024, dtype=torch.float16).npu()
        return x, hl, hr, torch.empty(8, n, dtype=dtype).npu()

    def noncontiguous_x():
        x = torch.randn(1024, 1024, dtype=torch.float16).npu().t()
        assert not x.is_contiguous()
        return x, hl, hr, torch.empty(1024, 1024, dtype=torch.float16).npu()

    def noncontiguous_out():
        x = torch.randn(1024, 1024, dtype=torch.float16).npu()
        out = torch.empty(1024, 1024, dtype=torch.float16).npu().t()
        assert not out.is_contiguous()
        return x, hl, hr, out

    def partial_overlap():
        """Different data_ptr, same storage, overlapping ranges: a pointer compare misses it."""
        buf = torch.randn(12 * 1024, dtype=torch.float16).npu()
        x = buf[: 8 * 1024].view(8, 1024)
        out = buf[4 * 1024 : 12 * 1024].view(8, 1024)
        assert x.data_ptr() != out.data_ptr()
        return x, hl, hr, out

    def cross_device():
        x = torch.randn(8, 1024, dtype=torch.float16).npu()
        return x, hl, hr, torch.empty(8, 1024, dtype=torch.float16).to("npu:1")

    def wrong_n_operands():
        """n=1024 splits 64x16 and n=4096 splits 64x64, so the right factor's size differs."""
        x = torch.randn(8, 4096, dtype=torch.float16).npu()
        return x, hl, hr, torch.empty_like(x)

    def bad_operands(left=None, right=None):
        x = torch.randn(8, 1024, dtype=torch.float16).npu()
        return (
            x,
            left if left is not None else hl,
            right if right is not None else hr,
            torch.empty_like(x),
        )

    def noncontiguous_operand():
        h = torch.empty(2, hl.numel(), dtype=torch.float16).npu().t()
        assert not h.is_contiguous()
        return h

    cases = [
        ("n below range", lambda: pair(128)),
        ("n above range", lambda: pair(65536)),
        ("n not a power of two", lambda: pair(768)),
        ("fp32 input", lambda: pair(1024, torch.float32)),
        ("fp32 out", lambda: bad_out(dtype=torch.float32)),
        ("out shape mismatch", lambda: bad_out(n=512)),
        ("out aliases x", alias),
        ("out partially overlaps x", partial_overlap),
        ("non-contiguous input", noncontiguous_x),
        ("non-contiguous out", noncontiguous_out),
        ("operands built for another n", wrong_n_operands),
        ("left operand too short", lambda: bad_operands(left=hl[:-1])),
        ("right operand too short", lambda: bad_operands(right=hr[:-1])),
        ("fp32 operand", lambda: bad_operands(left=hl.float())),
        ("non-contiguous operand", lambda: bad_operands(left=noncontiguous_operand())),
    ]
    if torch.npu.device_count() > 1:
        cases.append(("out on another device", cross_device))
        cases.append(
            ("operand on another device", lambda: bad_operands(left=hl.to("npu:1")))
        )

    for name, make in cases:
        x, left, right, out = make()
        try:
            torch.ops.ascend_ops_nn.fast_hadamard_twosided(x, left, right, out)
        except RuntimeError:
            logging.info(f"rejected as expected: {name}")
        else:
            raise AssertionError(f"{name} was accepted")


if __name__ == "__main__":
    for n in HIDDEN_DIMS:
        for batch in BATCHES:
            run_case(batch, n, quiet=batch != 65)
        for seed in (1, 2):
            run_case(33, n, seed=seed, quiet=True)
        logging.info(f"n={n}: {len(BATCHES) + 2} batch shapes PASSED")
    for n in TILE_BOUNDARY_DIMS:
        for batch in TILE_BOUNDARY_BATCHES + TILE_TIER_BATCHES:
            run_case(batch, n, quiet=True)
        logging.info(f"n={n}: tile and tier boundaries PASSED")
    for n in HIDDEN_DIMS:
        for batch in BATCHES:
            run_inplace_case(batch, n)
        logging.info(
            f"n={n}: in-place matches out-of-place on {len(BATCHES)} batch shapes"
        )
    run_rank3_case()
    run_rejects()
    logging.info("fast_hadamard_twosided torch.ops test PASSED")
