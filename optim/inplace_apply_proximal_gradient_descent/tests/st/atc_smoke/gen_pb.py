#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Generate V1 (non-Resource) frozen GraphDef pbs for the ApplyProximalGradientDescent atc routing smoke.

Mirrors 1:1 the ttk_e2e cases of this operator (../ttk_e2e_inplace_apply_proximal_gradient_descent_st.csv):
same shapes / dtypes / attributes, only the op name differs
(ResourceApplyX -> ApplyProximalGradientDescent). The compile-level routing of the V1 branch is thus
exercised exactly on the e2e case matrix.

In-session validated details (do not "simplify" away):
- scalar placeholders keep an EXPLICIT (possibly empty) TensorShapeProto via
  CopyFrom; leaving the shape submessage unset serialises an empty AttrValue,
  which the domi parser rejects silently.
- versions.producer = 2474 keeps the GraphDef accepted by the domi parser.
- V1 optimizer ops are ref-based and cannot run in TF2 eager; the atc offline
  pathway is the only way to exercise the V1 plugin route on a TF2 environment.

Requires a TensorFlow-capable python (CPU is enough); no NPU needed.
"""
import argparse
import ast
import csv
from pathlib import Path

import tensorflow as tf
from tensorflow.core.framework import graph_pb2, node_def_pb2, tensor_shape_pb2, types_pb2

ST_DIR = Path(__file__).resolve().parents[1]
CSV_PATH = ST_DIR / "ttk_e2e_inplace_apply_proximal_gradient_descent_st.csv"
V1_OP = "ApplyProximalGradientDescent"
NODE_NAME = "apply_proximal_gradient_descent"
INPUT_NAMES = ['var', 'alpha', 'l1', 'l2', 'delta']

DT_ENUM = {"float32": types_pb2.DT_FLOAT, "float16": types_pb2.DT_HALF,
           "int64": types_pb2.DT_INT64}


def placeholder(name, dtype_enum, shape):
    nd = node_def_pb2.NodeDef()
    nd.name = name
    nd.op = "Placeholder"
    nd.attr["dtype"].type = dtype_enum
    sp = tensor_shape_pb2.TensorShapeProto()
    for d in shape:
        sp.dim.add().size = d
    nd.attr["shape"].shape.CopyFrom(sp)
    return nd


def gen_case(shapes, dtypes, attrs):
    gd = graph_pb2.GraphDef()
    for name, shape, dt in zip(INPUT_NAMES, shapes, dtypes):
        gd.node.append(placeholder(name, DT_ENUM[dt], shape))
    nd = node_def_pb2.NodeDef()
    nd.name = NODE_NAME
    nd.op = V1_OP
    nd.input.extend(INPUT_NAMES)
    nd.attr["T"].type = DT_ENUM[dtypes[0]]
    for key, value in attrs.items():
        if key in ("use_locking", "use_nesterov"):
            nd.attr[key].b = bool(value)
    gd.node.append(nd)
    gd.versions.producer = 2474
    return gd.SerializeToString()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "atc_out"),
                    help="output directory for the generated pbs")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with open(CSV_PATH, newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        name = row["testcase_name"]
        shapes = ast.literal_eval(row["tensor_view_shapes"])
        dtypes = ast.literal_eval(row["tensor_dtypes"])
        attrs_raw = row["attributes"].strip()
        attrs = ast.literal_eval(attrs_raw) if attrs_raw else {}
        if not (len(shapes) == len(dtypes) == len(INPUT_NAMES)):
            raise ValueError(f"{name}: {len(shapes)} shapes vs {len(dtypes)} dtypes vs "
                             f"{len(INPUT_NAMES)} inputs of {V1_OP}")
        (out / f"{name}_v1.pb").write_bytes(gen_case(shapes, dtypes, attrs))
        print(f"wrote {name}_v1.pb ({V1_OP}, {dtypes[0]})")
    print(f"total: {len(rows)} pbs")


if __name__ == "__main__":
    main()
