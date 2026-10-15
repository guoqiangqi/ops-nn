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


@pytest.mark.parametrize(
    "text,message",
    [
        ("TILING_DATA_FIELD_DEF(uint32_t, n)", "Field outside"),
        ("END_TILING_DATA_DEF", "END without"),
        (
            "BEGIN_TILING_DATA_DEF(Broken)\nTILING_DATA_FIELD_DEF(uint8_t, n)",
            "Unterminated",
        ),
    ],
)
def test_invalid_definition_does_not_replace_existing_output(
    tmp_path, monkeypatch, text, message
):
    root = Path(__file__).resolve().parents[2]
    source = root / "scripts/util/tiling_data_def_build.py"
    monkeypatch.syspath_prepend(str(source.parent))
    spec = importlib.util.spec_from_file_location("actual_tiling_generator", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    header = tmp_path / "broken.h"
    header.write_text(text, encoding="utf-8")
    output = tmp_path / "generated.h"
    output.write_text("previous valid output", encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        module.gen_tiling(str(header), str(output))
    assert output.read_text(encoding="utf-8") == "previous valid output"
