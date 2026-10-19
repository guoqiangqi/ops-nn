# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Generate an Ascend ONNX model and reproducible input files."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("out"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    shape = [1, 2, 16, 16]
    rng = np.random.default_rng(2026)
    inputs = [
        helper.make_tensor_value_info("x", TensorProto.INT32, shape),
        helper.make_tensor_value_info("deq_scale", TensorProto.UINT64, [1]),
    ]
    scale_bits = np.asarray(0.3, dtype=np.float32).view(np.uint32).item()
    values = [
        rng.integers(-1024, 1024, size=shape, dtype=np.int32),
        np.asarray([scale_bits], dtype=np.uint64),
    ]
    node = helper.make_node(
        "AscendDequant",
        ["x", "deq_scale"],
        ["y"],
        name="dequant",
        relu_flag=0,
        dtype=0,
        sqrt_mode=0,
    )
    output = helper.make_tensor_value_info("y", TensorProto.FLOAT, shape)
    graph = helper.make_graph([node], "onnx_example", inputs, [output])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, args.output / "model.onnx")
    for index, value in enumerate(values):
        np.save(args.output / f"input_{index}.npy", value)
        value.tofile(args.output / f"input_{index}.bin")
    print(f"Generated model and {len(values)} input tensor(s) in {args.output}")


if __name__ == "__main__":
    main()
