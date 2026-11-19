# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check the register decoder independently of projections and recurrent math."""

import cannbotdsl as dsl
from cannbotdsl import MemLoc, Tensor, TensorSpec, dtypes, make_layout
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang import host, kernel
from cannbotdsl.ops.arch import get_block_idx
from cannbotdsl.ops.memcpy import mem_copy
from cannbotdsl.tensor import tile_slice
import pytest
import torch

from test_mega_recurrent_kda import load_sample, npu_session as npu_session


decode_panel = load_sample(
    'mega_recurrent_kda/mega_recurrent_kda_common.py')._decode_mxfp8_panel_fp32_packed
pytestmark = [pytest.mark.npu, pytest.mark.usefixtures('npu_session')]


class _MXFP8FP32DecodeProbe:
    def __init__(self, panel_rows, fp8_type, scale_offset=None):
        self.panel_rows = panel_rows
        self.fp8_type = fp8_type
        self.scale_offset = scale_offset

    @kernel
    def device(self, payload: Tensor, scales: Tensor, output: Tensor):
        rows = self.panel_rows
        raw = Buffer(MemLoc.UB, dtypes.uint8, make_layout((rows, 256)))
        # Keep register-load padding outside the logical exponent rows.
        scale_storage = Buffer(MemLoc.UB, dtypes.uint8, make_layout((rows * 32 + 96,)))
        exponents = scale_storage.reinterpret(layout=make_layout((rows, 32)))
        decoded = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((rows * 256,))).reinterpret(
            layout=make_layout((rows, 256)), data_format='nz')
        panel = get_block_idx()
        mem_copy(raw, tile_slice(payload, (rows, 256), (panel, 0)))
        mem_copy(exponents, tile_slice(scales, (rows, 32), (panel, 0)))
        decode_panel(raw, exponents, decoded, self.fp8_type, rows, self.scale_offset)
        # Export raw NZ bytes so the test can invert the layout independently.
        mem_copy(tile_slice(output, (1, rows * 256), (panel, 0)),
            decoded.reinterpret(layout=make_layout((1, rows * 256)), data_format='nd'))

    @host
    def run(self, payload, scales, output):
        self.device[256 // self.panel_rows](payload, scales, output)


@pytest.mark.parametrize('panel_rows', [32, 64])
@pytest.mark.parametrize('format_name', ['float8_e4m3fn', 'float8_e5m2'])
def test_mxfp8_fp32_panel_all_payloads_and_exponents(panel_rows, format_name):
    """Cover NaNs, infinities, subnormals, overflow, underflow and signed zeros."""
    torch.set_num_threads(8)
    codes = torch.arange(256, dtype=torch.int16).to(torch.uint8)
    payload = codes.repeat(256, 1).npu()
    exponents = torch.arange(256, dtype=torch.int16).to(torch.uint8)
    scales = exponents[:, None].expand(256, 32).contiguous().npu()
    output_shape = (256 // panel_rows, panel_rows * 256)
    output = torch.empty(output_shape, dtype=torch.bfloat16, device='npu')
    probe = dsl.compile(_MXFP8FP32DecodeProbe(panel_rows, getattr(dtypes, format_name)).run,
        TensorSpec((256, 256), dtypes.uint8), TensorSpec((256, 32), dtypes.uint8),
        TensorSpec(output_shape, dtypes.bfloat16))
    try:
        probe(payload, scales, output)
        torch.npu.synchronize()
    finally:
        probe.close()
    actual = output.cpu().view(256 // panel_rows, 16, panel_rows // 16, 16, 16)
    actual = actual.permute(0, 2, 3, 1, 4).reshape(256, 256)
    multipliers = torch.exp2(exponents.float() - 127)
    multipliers[255] = float('nan')
    expected = (codes.view(getattr(torch, format_name)).float()[None, :]
        * multipliers[:, None]).bfloat16()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    zeros = expected == 0
    assert torch.equal(torch.signbit(actual[zeros]), torch.signbit(expected[zeros]))


@pytest.mark.parametrize('panel_rows', [32, 64])
@pytest.mark.parametrize('format_name', ['float8_e4m3fn', 'float8_e5m2'])
@pytest.mark.parametrize('scale_offset', [0, 8, 16, 24])
def test_mxfp8_panel_window_scales(panel_rows, format_name, scale_offset):
    """Cover all four scale windows with nonuniform exponents and all payloads."""
    torch.set_num_threads(8)
    codes = torch.arange(256, dtype=torch.int16).to(torch.uint8)
    payload = codes.repeat(256, 1).npu()
    row = torch.arange(256, dtype=torch.int32)[:, None]
    group = torch.arange(32, dtype=torch.int32)[None, :]
    exponents = ((17 * row + 29 * group) % 256).to(torch.uint8)
    scales = exponents.npu()
    output_shape = (256 // panel_rows, panel_rows * 256)
    output = torch.empty(output_shape, dtype=torch.bfloat16, device='npu')
    probe = dsl.compile(_MXFP8FP32DecodeProbe(
        panel_rows, getattr(dtypes, format_name), scale_offset).run,
        TensorSpec((256, 256), dtypes.uint8), TensorSpec((256, 32), dtypes.uint8),
        TensorSpec(output_shape, dtypes.bfloat16))
    try:
        probe(payload, scales, output)
        torch.npu.synchronize()
    finally:
        probe.close()
    actual = output.cpu().view(256 // panel_rows, 16, panel_rows // 16, 16, 16)
    actual = actual.permute(0, 2, 3, 1, 4).reshape(256, 256)
    multipliers = torch.exp2(exponents.float() - 127)
    multipliers[exponents == 255] = float('nan')
    selected = multipliers[:, scale_offset + torch.arange(256) // 32]
    expected = (codes.view(getattr(torch, format_name)).float()[None, :] * selected).bfloat16()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    zeros = expected == 0
    assert torch.equal(torch.signbit(actual[zeros]), torch.signbit(expected[zeros]))
