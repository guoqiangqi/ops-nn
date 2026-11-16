# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off

"""Precision sweep for the 56 shapes used by perf_compare.md.

The suite is opt-in because it runs the largest 64K-token, 96-head cases:

    KDA_PROLOG_RUN_PERF_CASES=1 pytest test/kda_prolog/test_kda_prolog_perf_cases.py -q

It keeps the case definitions next to the test and checks q/k/v/g_cumsum/beta/
conv_state against a chunked reference so the host never materializes a full
64K x 3P projection.
"""

import dataclasses
import os
import zlib

import pytest
import torch
import torch.nn.functional as F

from _samples_path import load_sample

pytestmark = [pytest.mark.npu, pytest.mark.slow]

if os.environ.get("KDA_PROLOG_RUN_PERF_CASES") != "1":
    pytest.skip(
        "KDA Prolog 56-case sweep is opt-in: set KDA_PROLOG_RUN_PERF_CASES=1",
        allow_module_level=True,
    )

TOL = 5e-3
OUT_TOL = 2e-2
D = 128
REF_STEP = 1024
HIDDEN_SIZE = 7168
CONV_TAPS = 4
CACHE_LENGTH = 11
BASE_HEADS = (12, 96)
BASE_TOKENS = (8192, 16384, 32768, 65536)
BASE_BATCH = (1, 2, 3, 4, 5, 6)


@dataclasses.dataclass(frozen=True)
class PerfCase:
    case_id: str
    kind: str
    heads: int
    tokens: int
    lengths: tuple
    initial: int = 1
    chunk_size: int = 32
    hidden: int = HIDDEN_SIZE
    cache_length: int = CACHE_LENGTH

    @property
    def batch(self):
        return len(self.lengths)


def split_evenly(tokens, batch):
    base, extra = divmod(tokens, batch)
    return tuple(base + (1 if index < extra else 0) for index in range(batch))


def base_cases():
    cases = []
    for heads in BASE_HEADS:
        for tokens in BASE_TOKENS:
            for batch in BASE_BATCH:
                cases.append(PerfCase(
                    case_id=f"base_n{heads}_T{tokens}_b{batch}",
                    kind="base",
                    heads=heads,
                    tokens=tokens,
                    lengths=split_evenly(tokens, batch),
                ))
    return cases


def generalization_cases():
    return [
        PerfCase("gen_n12_b4_unequal", "general", 12, 10238, (1023, 2047, 3071, 4097)),
        PerfCase("gen_n12_b6_mixed", "general", 12, 6337, (0, 1, 63, 129, 2049, 4095)),
        PerfCase("gen_n12_b3_T8191_c64_i0", "general", 12, 8191, (2730, 2730, 2731),
                 initial=0, chunk_size=64),
        PerfCase("gen_n12_b1_T32767_c64", "general", 12, 32767, (32767,), chunk_size=64),
        PerfCase("gen_n96_b2_longshort", "general", 96, 8192, (8191, 1)),
        PerfCase("gen_n96_b5_unequal", "general", 96, 15000, (1000, 2000, 3000, 4000, 5000)),
        PerfCase("gen_n96_b3_split_T64K", "general", 96, 65536, (21845, 21845, 21846)),
        PerfCase("gen_n96_b1_T16383_c64_i0", "general", 96, 16383, (16383,),
                 initial=0, chunk_size=64),
    ]


CASES = base_cases() + generalization_cases()
assert len(CASES) == 56


@dataclasses.dataclass
class Inputs:
    x: torch.Tensor
    qkv: torch.Tensor
    fa: torch.Tensor
    fb: torch.Tensor
    beta: torch.Tensor
    weight: torch.Tensor
    state: torch.Tensor
    A_log: torch.Tensor
    bias: torch.Tensor
    indices: torch.Tensor
    initial: torch.Tensor
    cu: torch.Tensor
    lower_bound: float = -1.0
    chunk_size: int = 32

    def to(self, device):
        result = Inputs(**{
            field.name: getattr(self, field.name).to(device)
            if isinstance(getattr(self, field.name), torch.Tensor) else getattr(self, field.name)
            for field in dataclasses.fields(self)
        })
        if torch.device(device).type in ("npu", "privateuseone"):
            import torch_npu
            for name in ("qkv", "fa", "fb", "beta"):
                setattr(result, name, torch_npu.npu_format_cast(getattr(result, name), 29))
        return result


def make_inputs(case):
    seed = zlib.crc32(case.case_id.encode()) & 0x7FFFFFFF
    gen = torch.Generator().manual_seed(seed)
    heads = case.heads
    hidden = case.hidden
    lengths = case.lengths
    projection = heads * D

    def rand(shape, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(shape, generator=gen) * scale).to(dtype)

    return Inputs(
        x=rand((sum(lengths), hidden)),
        qkv=rand((hidden, 3 * projection), hidden ** -0.5),
        fa=rand((hidden, D), hidden ** -0.5),
        fb=rand((D, projection), D ** -0.5),
        beta=rand((hidden, heads), hidden ** -0.5),
        weight=rand((4, 3 * projection), 0.2),
        state=rand((len(lengths) + 1, case.cache_length, 3 * projection), 0.1),
        A_log=torch.linspace(-1, 0.5, heads, dtype=torch.float32),
        bias=rand((heads, D), 0.2, torch.float32),
        indices=torch.arange(1, len(lengths) + 1, dtype=torch.int32),
        initial=torch.full((len(lengths),), int(case.initial), dtype=torch.int32),
        cu=torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32),
        chunk_size=case.chunk_size,
    )


def call(inputs, metadata=None):
    module = load_sample("kda_prolog/kda_prolog.py")
    return module.kda_prolog(
        inputs.x, inputs.qkv, inputs.weight, inputs.fa, inputs.fb, inputs.beta,
        inputs.state, inputs.A_log, inputs.bias, inputs.indices, inputs.cu,
        initial_state_mode=inputs.initial, metadata=metadata,
        chunk_size=inputs.chunk_size, lower_bound=inputs.lower_bound,
    )


def _assert(name, observed, expected, origin, atol=TOL):
    torch.testing.assert_close(
        observed.cpu().float(), expected.float(), atol=atol, rtol=TOL,
        msg=lambda msg: f"{name} at token {origin}: {msg}",
    )


def check_case(case):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")

    cpu = make_inputs(case)
    dev = cpu.to("npu")
    # ND copies for the reference matmuls; the operator consumes the NZ views.
    qkv_nd = cpu.qkv.to("npu")
    fa_nd = cpu.fa.to("npu")
    fb_nd = cpu.fb.to("npu")
    beta_nd = cpu.beta.to("npu")

    actual = call(dev)
    torch.npu.synchronize()
    q_out, k_out, v_out, g_out, beta_out, state_out = actual
    for name, tensor, shape in (
        ("q", q_out, (case.tokens, case.heads, D)),
        ("k", k_out, (case.tokens, case.heads, D)),
        ("v", v_out, (case.tokens, case.heads, D)),
        ("g_cumsum", g_out, (case.tokens, case.heads, D)),
        ("beta", beta_out, (case.tokens, case.heads)),
    ):
        assert tuple(tensor.shape) == shape, f"{name} shape {tuple(tensor.shape)} != {shape}"
        assert torch.isfinite(tensor).all(), f"{name} is not finite"

    expected_state = cpu.state.clone()
    heads = case.heads
    chunk = case.chunk_size
    projection = heads * D
    for batch, (begin, end) in enumerate(zip(cpu.cu[:-1].tolist(), cpu.cu[1:].tolist())):
        length = end - begin
        if not length:
            continue
        slot = int(cpu.indices[batch])
        history = (expected_state[slot, :3] if slot > 0 and cpu.initial[batch]
                   else torch.zeros_like(expected_state[slot, :3]))
        for offset in range(0, length, REF_STEP):
            rows = min(REF_STEP, length - offset)
            x = dev.x[begin + offset:begin + offset + rows]

            raw = torch.matmul(x, qkv_nd).cpu()
            fa = torch.matmul(x, fa_nd)
            g_raw = torch.matmul(fa, fb_nd).cpu().view(rows, heads, D)
            b_raw = torch.matmul(x, beta_nd).cpu()
            beta_ref = torch.sigmoid(b_raw.float())
            gate_ref = cpu.lower_bound * torch.sigmoid(
                torch.exp(cpu.A_log)[None, :, None] * (g_raw.float() + cpu.bias))

            padded = torch.cat((history, raw)).float()
            accumulator = padded[0:rows] * cpu.weight[0].float()
            for tap in range(1, CONV_TAPS):
                accumulator = accumulator + padded[tap:tap + rows] * cpu.weight[tap].float()
            result = F.silu(accumulator).to(torch.bfloat16)
            if slot > 0:
                expected_state[slot, :3] = padded[-3:].to(torch.bfloat16)
                history = expected_state[slot, :3]
            else:
                history = padded[-3:].to(torch.bfloat16)

            g_ref = gate_ref.clone()
            for start in range(0, rows, chunk):
                stop = min(start + chunk, rows)
                g_ref[start:stop] = gate_ref[start:stop].cumsum(0)

            q_ref, k_ref, v_ref = (
                part.view(rows, heads, D) for part in result.split(projection, dim=-1))
            q_ref = (q_ref.float() * torch.rsqrt(
                q_ref.float().square().sum(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
            k_ref = (k_ref.float() * torch.rsqrt(
                k_ref.float().square().sum(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)

            origin = begin + offset
            token = slice(origin, origin + rows)
            _assert("q", q_out[token], q_ref, origin, atol=OUT_TOL)
            _assert("k", k_out[token], k_ref, origin, atol=OUT_TOL)
            _assert("v", v_out[token], v_ref, origin, atol=OUT_TOL)
            _assert("g_cumsum", g_out[token], g_ref, origin)
            _assert("beta", beta_out[token], beta_ref, origin)

    state_copy = state_out.cpu()
    assert torch.equal(state_copy[:, 3:], cpu.state[:, 3:]), "reserved conv rows changed"
    assert torch.equal(state_copy[0], cpu.state[0]), "null cache slot changed"
    _assert("conv_state", state_copy, expected_state, 0, atol=OUT_TOL)


@pytest.mark.parametrize("case", CASES, ids=[case.case_id for case in CASES])
def test_perf_case_precision(case):
    check_case(case)
