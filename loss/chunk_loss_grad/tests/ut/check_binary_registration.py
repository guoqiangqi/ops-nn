# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Validate generated dispatch metadata, not only successful compiler exit."""

import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--build", type=Path, default=Path("build"))
parser.add_argument("--soc", default="ascend910b")
parser.add_argument("--keys", type=int, nargs="+", default=[0])
args = parser.parse_args()
base = args.build / "binary" / args.soc / "bin"
registry = json.loads(
    (base / "config" / args.soc / "binary_info_config.json").read_text()
)
assert "ChunkLossGrad" in registry, (
    "Binary registry must use the registered OpType, not a filename prefix"
)
variants = registry["ChunkLossGrad"]["binaryList"]
assert len(variants) == 2, "Expected exactly fp16 and bf16 variants"
seen = set()
for entry in variants:
    metadata = json.loads((base / entry["jsonPath"]).read_text())
    assert (base / entry["binPath"]).stat().st_size > 0
    keys = {kernel["tilingKey"] for kernel in metadata["kernelList"]}
    assert set(args.keys) <= keys, f"Missing kernels for Host keys {args.keys}: {keys}"
    assert all(kernel["taskRation"] == "1:2" for kernel in metadata["kernelList"])
    inputs = metadata["supportInfo"]["inputs"]
    outputs = metadata["supportInfo"]["outputs"]
    assert len(inputs) == 6 and len(outputs) == 1
    assert [tensor["name"] for tensor in inputs] == [
        "hidden",
        "weight",
        "labels",
        "softmax_max",
        "softmax_sum",
        "grad_output",
    ]
    assert outputs[0]["name"] == "grad_weight"
    dtype = inputs[0]["dtype"]
    assert inputs[1]["dtype"] == dtype == outputs[0]["dtype"]
    assert inputs[2]["dtype"] == "int64"
    assert all(t["dtype"] == "float32" for t in inputs[3:])
    attrs = metadata["supportInfo"].get("attrs", [])
    assert len(attrs) == 2 and attrs[0]["name"] == "alpha"
    assert attrs[0]["dtype"] == "float" and attrs[0]["value"] == 1.0
    assert attrs[1]["name"] == "ignore_index"
    assert attrs[1]["dtype"] == "int" and attrs[1]["value"] == -100
    seen.add(dtype)
assert seen == {"float16", "bfloat16"}
print(
    f"PASS {args.soc}: ChunkLossGrad registry, fp16/bf16, TilingKeys={args.keys}, MIX 1:2"
)
