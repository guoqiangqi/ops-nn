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

"""The one contract this testkit has with PyTorch: the same call takes the same arguments.

The three-leg comparison rests entirely on it. The tested leg is this operator, and both reference
legs are `torch._VF.lstm`; the harness hands all three one row from the case table and compares
return values slot for slot. If the argument lists ever diverge, the legs stop answering the same
question -- and the symptom is a numeric mismatch, which reads exactly like a kernel defect. That is
an expensive way to find out that `lstm.input` gained a parameter.

The schema string in `lstm_plugin.cpp` is hand-copied from `native_functions.yaml`. Nothing but this
file checks that the copy is still accurate.

`_C` links against torch_npu, so these tests run where the operator is installed and skip elsewhere.
A skip is not a pass: it means the contract was not checked on that box.
"""

from __future__ import annotations

import inspect

import pytest
import torch

import npu_vf_testkits


def _ours():
    """The registered operator's schema, or a skip if `_C` is not importable here.

    `torch.ops.<ns>.<op>` is an OpOverloadPacket. Older torch exposed `_schema` on the packet
    itself; current torch does not, and reading it raises AttributeError rather than skipping --
    which would leave the contract unchecked while looking like a broken contract. The schema
    lives on the single overload, so ask for it there.
    """
    try:
        npu_vf_testkits._ensure_registered()
    except ImportError as exc:
        pytest.skip(f"_C not importable, contract unchecked on this box: {exc}")
    packet = torch.ops.npu_vf_testkits.lstm
    return getattr(packet, "_schema", None) or packet.default._schema


def _arguments(schema):
    return [(a.name, str(a.type)) for a in schema.arguments]


def _returns(schema):
    return [str(r.type) for r in schema.returns]


def test_lstm_schema_matches_aten_lstm_input():
    ours = _ours()
    theirs = torch.ops.aten.lstm.input._schema

    assert _arguments(ours) == _arguments(theirs), (
        "npu_vf_testkits::lstm no longer takes aten::lstm.input's arguments.\n"
        f"  ours  : {_arguments(ours)}\n"
        f"  aten  : {_arguments(theirs)}\n"
        "Fix the schema in csrc/bindings/lstm_aclnn_register.cpp (or the explicitly selected "
        "csrc/diagnostics/lstm_diagnostic.cpp), and check whether the "
        "new parameter changes what the operator must compute before merely widening the signature."
    )
    assert _returns(ours) == _returns(theirs), (
        f"return types diverged: ours {_returns(ours)}, aten {_returns(theirs)}"
    )


def test_python_entry_points_take_the_same_arguments():
    """`lstm` and `lstm_train` are what the case table names, so they must not drift either.

    `lstm_train` is a plain Python function -- it has no schema of its own to keep it honest, and it
    is the entry point every backward row goes through.
    """
    expected = [name for name, _ in _arguments(torch.ops.aten.lstm.input._schema)]

    for entry in (npu_vf_testkits.lstm, npu_vf_testkits.lstm_train):
        signature = inspect.signature(entry)
        got = [p.name for p in signature.parameters.values()
               if p.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD]
        assert got == expected, (
            f"npu_vf_testkits.{entry.__name__} takes {got}, the operator takes {expected}"
        )
    seed = inspect.signature(npu_vf_testkits.lstm_train).parameters['grad_seed_dtype']
    assert seed.kind == inspect.Parameter.KEYWORD_ONLY
