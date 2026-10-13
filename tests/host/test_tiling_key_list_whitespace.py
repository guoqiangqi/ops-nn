# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Round-trip the actual option producer and actual consumer with spaced keys."""

import pytest

import importlib.util
from pathlib import Path


def load_helper(filename, monkeypatch):
    path = Path(__file__).resolve().parents[2] / "scripts/util" / filename
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location("options_helper", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("selected", ["1, 2, 4-6", " 1 ,2, 4-6 ", "1,2,4-6"])
def test_selected_tiling_keys_survive_option_round_trip(
    tmp_path, monkeypatch, selected
):
    producer = load_helper("ascendc_gen_options.py", monkeypatch)
    consumer = load_helper("ascendc_bin_param_build.py", monkeypatch)
    producer.gen_compile_options(
        str(tmp_path / "compile.ini"), "Demo", "ascend950", ["--tiling_key=" + selected]
    )
    keys, _ = consumer.parse_op_debug_confg(
        str(tmp_path / "custom_opc_options.ini"), "ascend950"
    )
    assert keys["Demo"] == {1, 2, 4, 5, 6}
