# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""在独立进程内记录真实 API 来源并运行设备检查，父进程负责确认正常退出。"""

import hashlib
import json
import os
from pathlib import Path

import pytest
import torch

import importlib
from cann_ops_nn import select_topk


def main():
    """先解析实际符号，再执行测试和同步；不手动创建或销毁 ACL 运行时。"""
    output = Path(os.environ["SELECT_TOP_K_TEST_EVIDENCE"])
    torch.npu.set_device(int(os.environ["SELECT_TOP_K_TEST_DEVICE"]))
    _C = importlib.import_module(select_topk.__module__).builder.load()
    sources = {}
    for name, source in _C.api_sources().items():
        path = Path(source).resolve()
        sources[name] = {
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    (output / "api_sources.json").write_text(json.dumps(sources, indent=2) + "\n")
    selection = (
        []
        if os.environ.get("SELECT_TOP_K_INCLUDE_EXTENSIONS") == "1"
        else [
            "-k",
            "test_standard or test_full_l2_routes or test_nonfinite_and_signed_zero",
        ]
    )
    status = pytest.main(
        [
            "-q",
            "-s",
            str(Path(__file__).with_name("test_device.py")),
            *selection,
            "--junitxml=" + str(output / "device.xml"),
        ]
    )
    torch.npu.synchronize()
    raise SystemExit(status)


if __name__ == "__main__":
    main()
