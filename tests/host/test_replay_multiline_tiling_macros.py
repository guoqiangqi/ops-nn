# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""The replay parser must accept actual wrapped macro calls already in NN headers."""

import importlib.util
from pathlib import Path

import pytest


def load_generator(monkeypatch):
    root = Path(__file__).resolve().parents[2]
    path = root / "scripts/util/tiling_data_def_build.py"
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location("wrapped_tiling_generator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return root, module


@pytest.mark.parametrize(
    "relative",
    [
        "norm/batch_norm/op_host/arch35/batch_norm_tiling.h",
        "norm/batch_norm_ext2/op_host/arch35/batch_norm_ext2_tiling.h",
        "norm/batch_norm_v3/op_host/batch_norm_v3_tiling.h",
    ],
)
def test_actual_batchnorm_headers_generate_complete_fields(
    tmp_path, monkeypatch, relative
):
    root, generator = load_generator(monkeypatch)
    output = tmp_path / "generated.h"
    generator.gen_tiling(str(root / relative), str(output))
    generated = output.read_text()
    for name in [
        "formerBlockOuter",
        "formerCoreBinaryAddQuotient",
        "tailCoreBinaryAddQuotient",
    ]:
        assert f"int64_t {name} = 0;" in generated


def test_single_line_macro_control_remains_supported(tmp_path, monkeypatch):
    _, generator = load_generator(monkeypatch)
    source = tmp_path / "demo_tiling.h"
    source.write_text(
        "BEGIN_TILING_DATA_DEF(DemoTiling)\nTILING_DATA_FIELD_DEF(uint32_t, rows)\nEND_TILING_DATA_DEF\n"
    )
    output = tmp_path / "generated.h"
    generator.gen_tiling(str(source), str(output))
    assert "uint32_t rows = 0;" in output.read_text()
