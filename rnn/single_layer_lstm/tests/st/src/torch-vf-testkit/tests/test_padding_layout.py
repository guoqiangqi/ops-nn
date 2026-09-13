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

"""Is the host-side padding in lstm_plugin.cpp exact, and does its layout round-trip?

These two questions are the whole basis for running unaligned shapes at all, and neither needs a
card: the padding is arithmetic, and the layout is index bookkeeping. Answering them here means the
padded rows in the matrix are evidence about the kernel rather than evidence about this wrapper.

The model below is deliberately a re-derivation, not a call into the plugin. Checking the plugin
against itself would prove nothing; what is checked is that the scheme the plugin implements has
the property it is claimed to have.

numpy only -- no torch, no NPU. Runs anywhere.
"""

from __future__ import annotations

import numpy as np
import pytest


# THE TWO AXES DO NOT SHARE A FRACTAL WIDTH. C0 is 32 BYTES, so it is 8 elements at fp32 and 16 at
# fp16 and bf16. input_size is phase A's K axis -- the one place the caller's dtype reaches the cube
# -- so its rule follows the dtype. hidden_size is bounded by phase B and the epilogue, which the
# operator keeps in fp32 at every dtype, so its rule stays at 8.
C0_HIDDEN = 8            # == SingleLayerLstmFwd::C0F, every dtype
C0_INPUT = (8, 16)       # fp32, then fp16 / bf16

SHAPES = [(1, 1, 1, 1), (3, 2, 17, 17), (5, 4, 33, 25), (2, 3, 7, 9),
          (4, 2, 300, 100), (6, 1, 8, 8), (1, 5, 127, 63), (2, 2, 32, 17), (2, 2, 17, 32)]


def align(n: int, c0: int = C0_HIDDEN) -> int:
    return ((n + c0 - 1) // c0) * c0


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def reference(x, w, b, h0, c0, hidden):
    """The operator as the kernel sees it: one fused w [I+H, 4H], one bias [4H], gate order ifjo."""
    h, c = h0.copy(), c0.copy()
    ys = []
    for t in range(x.shape[0]):
        z = np.concatenate([x[t], h], axis=1) @ w + b
        i, f, j, o = (z[:, g * hidden:(g + 1) * hidden] for g in range(4))
        c = _sigmoid(f) * c + _sigmoid(i) * np.tanh(j)
        h = _sigmoid(o) * np.tanh(c)
        ys.append(h.copy())
    return np.stack(ys), c


def fuse_weights(fused, i_size, hidden, ip, hp):
    """FuseWeights: place each gate block of [I+H, 4H] into [ip+hp, 4hp], zeros elsewhere."""
    out = np.zeros((ip + hp, 4 * hp))
    for g in range(4):
        src = fused[:, g * hidden:(g + 1) * hidden]
        out[0:i_size, g * hp:g * hp + hidden] = src[0:i_size]
        out[ip:ip + hidden, g * hp:g * hp + hidden] = src[i_size:i_size + hidden]
    return out


def fuse_bias(b, hidden, hp):
    out = np.zeros(4 * hp)
    for g in range(4):
        out[g * hp:g * hp + hidden] = b[g * hidden:(g + 1) * hidden]
    return out


def narrow_gates(t, to, frm, d):
    """NarrowGates: 4*frm -> 4*to along axis `d`, first `to` entries of every gate block.

    THE AXIS IS A PARAMETER BECAUSE THE TWO WEIGHT LAYOUTS DISAGREE ABOUT IT, and the plugin's
    signature says so too (lstm_plugin.cpp:148). Forward packs [I + H, 4H], so gate blocks are
    COLUMNS; backward reads and returns [4H, I + H], so they are ROWS. Defaulting the axis is what
    let the old version of this test pass while asserting the wrong unpack.
    """
    if to == frm:
        return t
    return np.concatenate([np.take(t, range(g * frm, g * frm + to), axis=d) for g in range(4)], axis=d)


@pytest.mark.parametrize("c0_input", C0_INPUT)
@pytest.mark.parametrize("t_steps,batch,i_size,hidden", SHAPES)
def test_padding_is_exact(t_steps, batch, i_size, hidden, c0_input):
    """The padded problem reproduces the unpadded one, and the padded state stays at zero.

    Why zero: with a zero bias, zero weight rows and a zero initial state, z = 0 gives
    i = f = o = 0.5 and j = 0, so c = 0.5 * c_prev and c_prev starts at 0 -- the padded cell is
    pinned to zero for all time, and h with it. Nothing leaks back into the real columns.
    """
    rng = np.random.default_rng(7)
    ip, hp = align(i_size, c0_input), align(hidden)
    x = rng.standard_normal((t_steps, batch, i_size))
    w = rng.standard_normal((i_size + hidden, 4 * hidden)) * 0.3
    b = rng.standard_normal(4 * hidden) * 0.2
    h0 = rng.standard_normal((batch, hidden)) * 0.1
    c0 = rng.standard_normal((batch, hidden)) * 0.1

    y_ref, c_ref = reference(x, w, b, h0, c0, hidden)
    y_pad, c_pad = reference(
        np.pad(x, ((0, 0), (0, 0), (0, ip - i_size))),
        fuse_weights(w, i_size, hidden, ip, hp),
        fuse_bias(b, hidden, hp),
        np.pad(h0, ((0, 0), (0, hp - hidden))),
        np.pad(c0, ((0, 0), (0, hp - hidden))),
        hp,
    )

    assert np.abs(y_pad[..., :hidden] - y_ref).max() < 1e-12
    assert np.abs(c_pad[:, :hidden] - c_ref).max() < 1e-12
    if hp > hidden:  # an already-aligned hidden has no tail to check
        assert np.abs(y_pad[..., hidden:]).max() == 0.0, "a padded hidden column moved off zero"
        assert np.abs(c_pad[:, hidden:]).max() == 0.0, "a padded cell moved off zero"


LAYOUT_SHAPES = [(1, 1), (7, 9), (17, 17), (25, 33), (300, 100),
                 (8, 8), (127, 63), (32, 17), (17, 32), (1023, 127)]

# The two shapes the card was actually run on for the backward's unaligned-hidden probe. They are
# here so the arithmetic this file checks is the arithmetic those rows executed, not a neighbour of
# it: (T=1, B=11, I=13, H=17) and (T=2, B=9, I=19, H=7).
LAYOUT_SHAPES += [(13, 17), (19, 7)]


def _pack(i_size, hidden, ip, hp):
    """aten's three parameters, each element unique, packed the way the forward packs them."""
    w_ih = np.arange(4 * hidden * i_size).reshape(4 * hidden, i_size) + 1.0
    w_hh = np.arange(4 * hidden * hidden).reshape(4 * hidden, hidden) + 1e6
    b = np.arange(4 * hidden) + 1e9
    fused = np.concatenate([w_ih.T, w_hh.T], axis=0)  # FuseWeights' input, [I + H, 4H]
    return w_ih, w_hh, b, fuse_weights(fused, i_size, hidden, ip, hp), fuse_bias(b, hidden, hp)


@pytest.mark.parametrize("c0_input", C0_INPUT)
@pytest.mark.parametrize("i_size,hidden", LAYOUT_SHAPES)
def test_layout_round_trips(i_size, hidden, c0_input):
    """Pack aten's parameters into the padded fused weight, then unpack them the way backward does.

    BACKWARD DOES NOT READ THE FORWARD'S WEIGHT. TransposeWeightsForBackward (lstm_plugin.cpp:201)
    hands the grad kernel [4hp, ip + hp], and dw comes back in that same layout -- gate blocks are
    ROWS of hp, the input half is columns [0, ip) and the hidden half columns [ip, ip + hp). That is
    already aten's own orientation for w_ih / w_hh, so the unpack is a narrow along axis 0 and a
    column slice, WITH NO TRANSPOSE. Asserting the transpose back, as this test used to, describes
    the forward's layout and would pass just as happily if backward's were wrong.

    Gradients w.r.t. the padded entries are dropped, and that is sound -- the output does not depend
    on them, so the real entries' gradients are exactly the unpadded ones. What can still be wrong
    is the index arithmetic, so this tracks provenance rather than values: every element is unique,
    and the round trip must be the identity.
    """
    ip, hp = align(i_size, c0_input), align(hidden)
    w_ih, w_hh, b, packed, packed_b = _pack(i_size, hidden, ip, hp)

    dw = packed.T  # the layout the grad kernel reads and returns: [4hp, ip + hp]
    assert np.array_equal(narrow_gates(dw[:, 0:i_size], hidden, hp, 0), w_ih)
    assert np.array_equal(narrow_gates(dw[:, ip:ip + hidden], hidden, hp, 0), w_hh)
    assert np.array_equal(narrow_gates(packed_b, hidden, hp, 0), b)


@pytest.mark.parametrize("c0_input", C0_INPUT)
@pytest.mark.parametrize("i_size,hidden", LAYOUT_SHAPES)
def test_backward_unpack_needs_axis_zero(i_size, hidden, c0_input):
    """The axis argument is load-bearing: narrowing backward's dw along its LAST axis is wrong.

    NarrowGates early-returns at `to == from`, so on an aligned hidden the axis is never read and no
    shape can tell the two apart. Every case here is therefore required to be unaligned or skipped,
    which is what stops the coverage gap from reopening silently -- the 2026-09 backward fix added
    the axis parameter and every probe shape in flight at the time had hp == H.
    """
    ip, hp = align(i_size, c0_input), align(hidden)
    if hp == hidden:
        pytest.skip("aligned hidden: NarrowGates early-returns and the axis is not read")

    w_ih, _w_hh, _b, packed, _packed_b = _pack(i_size, hidden, ip, hp)
    dw_ih_block = packed.T[:, 0:i_size]  # [4hp, I]

    assert np.array_equal(narrow_gates(dw_ih_block, hidden, hp, 0), w_ih)
    # The last axis is I wide, not 4*hp: the wrong axis either runs off the end, or -- when I is big
    # enough that it does not -- silently keeps input columns where gate rows were meant.
    try:
        wrong = narrow_gates(dw_ih_block, hidden, hp, dw_ih_block.ndim - 1)
    except IndexError:
        return  # ran off the end; that is already a loud failure, not a wrong answer
    assert wrong.shape != w_ih.shape or not np.array_equal(wrong, w_ih)
