#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""Generate TF frozen GraphDef pbs for the atc offline pathway smoke test.

4 models: ApplyAdagradDA (V1) / ResourceApplyAdagradDA (Resource) x float32 / float16.

In-session validated details (do not "simplify" these away):
- global_step placeholder is ALWAYS DT_INT64: an fp16/int-float global_step is
  rejected by the op (supported: {DT_INT32, DT_INT64}).
- Scalar shapes are set via explicit CopyFrom: leaving the shape submessage
  unset serialises an EMPTY AttrValue, which the TF parser rejects silently.
- versions.producer = 2474 keeps the GraphDef accepted by the domi parser.

The V1 (ApplyAdagradDA) node cannot be EXECUTED in TF2 eager
("apply_adagrad_da op does not support eager execution. Arg 'out' is a ref."),
but the pb serialises fine -- the atc offline pathway is the only way to
exercise the V1 plugin route on a TF2 environment.

Requires a TensorFlow-capable python (CPU is enough); no NPU needed.
"""
import argparse
from pathlib import Path

import tensorflow as tf
from tensorflow.core.framework import graph_pb2, node_def_pb2, tensor_shape_pb2, types_pb2

VARIANTS = ("ApplyAdagradDA", "ResourceApplyAdagradDA")
DTYPES = (("fp32", types_pb2.DT_FLOAT), ("fp16", types_pb2.DT_HALF))
VARIANT_TAG = {"ApplyAdagradDA": "v1", "ResourceApplyAdagradDA": "resource"}

# (name, shape); () marks the rank-0 scalar tensors
INPUTS = (
    ("var", (256,)),
    ("gradient_accumulator", (256,)),
    ("gradient_squared_accumulator", (256,)),
    ("grad", (256,)),
    ("lr", ()),
    ("l1", ()),
    ("l2", ()),
    ("global_step", ()),
)
NODE_NAME = "apply_adagrad_da"


def placeholder(name, dtype, shape):
    nd = node_def_pb2.NodeDef()
    nd.name = name
    nd.op = "Placeholder"
    nd.attr["dtype"].type = dtype
    sp = tensor_shape_pb2.TensorShapeProto()
    for d in shape:
        sp.dim.add().size = d
    nd.attr["shape"].shape.CopyFrom(sp)
    return nd


def gen_serialized(variant, dtype_enum):
    gd = graph_pb2.GraphDef()
    names = []
    for name, shape in INPUTS:
        # global_step keeps int64 regardless of T
        dt = types_pb2.DT_INT64 if name == "global_step" else dtype_enum
        gd.node.append(placeholder(name, dt, shape))
        names.append(name)
    nd = node_def_pb2.NodeDef()
    nd.name = NODE_NAME
    nd.op = variant
    nd.input.extend(names)
    nd.attr["T"].type = dtype_enum
    nd.attr["use_locking"].b = False
    gd.node.append(nd)
    gd.versions.producer = 2474
    return gd.SerializeToString()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=".", help="output directory for the generated pbs")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for variant in VARIANTS:
        for dtype_name, dtype_enum in DTYPES:
            path = out / f"apply_adagrad_da_{VARIANT_TAG[variant]}_{dtype_name}.pb"
            path.write_bytes(gen_serialized(variant, dtype_enum))
            print(f"wrote {path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
