#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Generate ONNX test models for DeformableConv2D torch graph pathway verification.
# Usage: python3 gen_models.py  (outputs to ./models/)

import os
import onnx
from onnx import helper, TensorProto


def make_dfm_node(
    name, ic, kn, kh, kw, stride, pad, dil, groups, dfm_groups, with_bias
):
    """Create one NPUDeformableConv2d ONNX node with plugin-expected attribute names."""
    inputs = ["x", "offsets", "weight"]
    if with_bias:
        inputs.append("bias")
    oh = (8 + pad[0] + pad[1] - dil[0] * (kh - 1) - 1) // stride[0] + 1
    ow = (8 + pad[2] + pad[3] - dil[1] * (kw - 1) - 1) // stride[1] + 1
    attrs = dict(
        strides=[1, 1, stride[0], stride[1]],
        paddings=[pad[0], pad[1], pad[2], pad[3]],
        dilations=[1, 1, dil[0], dil[1]],
        out_channel=kn,
        kernel=[kh, kw],
        groups=groups,
        deformable_groups=dfm_groups,
        modulated=True,
    )
    node = helper.make_node(
        "NPUDeformableConv2d",
        inputs=inputs,
        outputs=["y"],
        name=name,
        domain="npu",
        **attrs,
    )
    x_info = helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, ic, 8, 8])
    off_ch = dfm_groups * kh * kw * 3
    off_info = helper.make_tensor_value_info(
        "offsets", TensorProto.FLOAT16, [1, off_ch, oh, ow]
    )
    w_info = helper.make_tensor_value_info(
        "weight", TensorProto.FLOAT16, [kn, ic // groups, kh, kw]
    )
    in_infos = [x_info, off_info, w_info]
    if with_bias:
        in_infos.append(
            helper.make_tensor_value_info("bias", TensorProto.FLOAT16, [kn])
        )
    y_info = helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1, kn, oh, ow])
    return node, in_infos, [y_info]


def save_model(name, node, in_infos, out_infos):
    graph = helper.make_graph([node], name, in_infos, out_infos)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("npu", 1)])
    model.ir_version = 8
    path = os.path.join(os.path.dirname(__file__), "models", name + ".onnx")
    onnx.save(model, path)
    onnx.checker.check_model(model)
    print(f"  {name}.onnx  ({node.input} -> {node.output})")


def main():
    out_dir = os.path.join(os.path.dirname(__file__), "models")
    os.makedirs(out_dir, exist_ok=True)
    print("Generating ONNX models for torch graph pathway E2E:")

    # e01: basic NCHW with bias
    n, i, o = make_dfm_node(
        "e01_basic",
        ic=4,
        kn=4,
        kh=3,
        kw=3,
        stride=[1, 1],
        pad=[0, 0, 0, 0],
        dil=[1, 1],
        groups=1,
        dfm_groups=1,
        with_bias=True,
    )
    save_model("e01_basic_nchw", n, i, o)

    # e02: stride2 + pad
    n, i, o = make_dfm_node(
        "e02",
        ic=4,
        kn=4,
        kh=3,
        kw=3,
        stride=[2, 2],
        pad=[1, 1, 1, 1],
        dil=[1, 1],
        groups=1,
        dfm_groups=1,
        with_bias=False,
    )
    save_model("e02_stride2_pad", n, i, o)

    # e03: dilation2
    n, i, o = make_dfm_node(
        "e03",
        ic=4,
        kn=4,
        kh=3,
        kw=3,
        stride=[1, 1],
        pad=[0, 0, 0, 0],
        dil=[2, 2],
        groups=1,
        dfm_groups=1,
        with_bias=False,
    )
    save_model("e03_dilation2", n, i, o)

    # e04: groups=2
    n, i, o = make_dfm_node(
        "e04",
        ic=4,
        kn=4,
        kh=3,
        kw=3,
        stride=[1, 1],
        pad=[0, 0, 0, 0],
        dil=[1, 1],
        groups=2,
        dfm_groups=1,
        with_bias=False,
    )
    save_model("e04_groups2", n, i, o)

    # e05: deformable_groups=2
    n, i, o = make_dfm_node(
        "e05",
        ic=4,
        kn=4,
        kh=3,
        kw=3,
        stride=[1, 1],
        pad=[0, 0, 0, 0],
        dil=[1, 1],
        groups=1,
        dfm_groups=2,
        with_bias=False,
    )
    save_model("e05_dfm_groups2", n, i, o)

    # e06: FP32 (rebuild infos with FLOAT type)
    n, i, o = make_dfm_node(
        "e06",
        ic=4,
        kn=4,
        kh=3,
        kw=3,
        stride=[1, 1],
        pad=[0, 0, 0, 0],
        dil=[1, 1],
        groups=1,
        dfm_groups=1,
        with_bias=True,
    )

    def get_shape(v):
        return [d.dim_value for d in v.type.tensor_type.shape.dim]

    i_f32 = [
        helper.make_tensor_value_info(v.name, TensorProto.FLOAT, get_shape(v))
        for v in i
    ]
    o_f32 = [
        helper.make_tensor_value_info(v.name, TensorProto.FLOAT, get_shape(v))
        for v in o
    ]
    save_model("e06_fp32", n, i_f32, o_f32)

    # e07: zero input H=0 (zero tensor)
    n, i, o = make_dfm_node(
        "e07",
        ic=4,
        kn=4,
        kh=3,
        kw=3,
        stride=[1, 1],
        pad=[0, 0, 0, 0],
        dil=[1, 1],
        groups=1,
        dfm_groups=1,
        with_bias=False,
    )
    # Override x shape to H=0
    i[0] = helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, 4, 0, 8])
    # offsets also H=0
    i[1] = helper.make_tensor_value_info("offsets", TensorProto.FLOAT16, [1, 27, 0, 6])
    o[0] = helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1, 4, 0, 6])
    save_model("e07_zero_input_h", n, i, o)

    print("\nAll ONNX models generated. Run gen_data.py to create test data.")


if __name__ == "__main__":
    main()
