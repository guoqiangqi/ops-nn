#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software Software License Agreement Version 2.0 (the "License").
# ----------------------------------------------------------------------------
"""Generate cla_gate_backward ATK test-case JSON (PTA dual-benchmark).

Fields follow CustomOP-master/atk/AiInfraApplyRotaryPosEmb/ai_infra_apply_rotary_pos_emb_A3.json
(api_type=function_*, standard=cv_fused_double_benchmark L2).
Shapes follow the op spec: T dynamic, N in {64,96,128}, D in {128,256}, fp16/bf16,
plus a couple of small shapes.
"""

import json
import os

OP_NAME = "cla_gate_backward"
API_TYPE = f"function_{OP_NAME}"

# (dtype, T, N, D) — D 是归约轴，N 每 head 数
_CASES = [
    # bf16 泛化（网络典型：T 百~千，N∈{64,96,128}，D∈{128,256}）
    ("bf16", 1, 64, 128),
    ("bf16", 8, 64, 256),
    ("bf16", 64, 96, 128),
    ("bf16", 64, 96, 256),
    ("bf16", 128, 128, 128),
    ("bf16", 256, 128, 256),
    ("bf16", 1024, 64, 256),
    ("bf16", 2048, 96, 128),
    # fp16 泛化
    ("fp16", 1, 64, 128),
    ("fp16", 8, 64, 256),
    ("fp16", 64, 96, 256),
    ("fp16", 256, 128, 128),
    ("fp16", 1024, 128, 256),
    ("fp16", 2048, 96, 128),
]


def _tensor_input(name, dtype, shape, low=-5.0, high=5.0):
    return {
        "name": name,
        "type": "tensor",
        "required": True,
        "dtype": dtype,
        "shape": list(shape),
        "range_values": [low, high],
        "backward": False,
        "align_32B": None,
        "outlier_values": None,
    }


def build():
    cases = []
    for i, (dtype, t, n, d) in enumerate(_CASES):
        gate_shape = [t, n]
        tnd_shape = [t, n, d]
        inputs = [
            _tensor_input("grad_merged", dtype, tnd_shape, -5.0, 5.0),
            _tensor_input("global_attn", dtype, tnd_shape, -5.0, 5.0),
            _tensor_input("local_attn", dtype, tnd_shape, -5.0, 5.0),
            # gate logits：sigmoid 前值，范围可比 value 略大
            _tensor_input("global_gate_logits", dtype, gate_shape, -8.0, 8.0),
            _tensor_input("local_gate_logits", dtype, gate_shape, -8.0, 8.0),
        ]
        case = {
            "id": i,
            "name": f"{OP_NAME}_{dtype}_T{t}_N{n}_D{d}_ID{i:06d}_level0_{267000 + i}",
            "aclnn_name": "aclnnClaGateBackward",
            "triton_name": None,
            "kernel_name": None,
            "version": "v2.1",
            "expected_error_msg": None,
            "api": "pytorch",
            "api_type": API_TYPE,
            "aclnn_api_type": "aclnn_function",
            "triton_api_type": "triton_function",
            "fusion_api_type": "fusion_function",
            "fusion_mode": None,
            "dist_api_type": "dist_function",
            "kernel_api_type": "kernel_function",
            "backward": False,
            "standard": {
                "acc": {
                    "cv_fused_double_benchmark": {
                        "max_re_ratio": 2,
                        "avg_re_ratio": 1.2,
                        "root_mean_squared_ratio": 1.2,
                    }
                },
                "perf": "not_key",
                "mem": 1.1,
            },
            "outputs": None,
            "inputs": inputs,
            "acl_json": "",
            "method_inputs": None,
            "tensor_input": None,
            "compute_times": None,
            "save_name": None,
            "uuid": None,
            "downloaded": False,
            "is_boundary": False,
            "xrun_cs_name": None,
            "xrun_data": None,
        }
        cases.append(case)
    return cases


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(here, f"{OP_NAME}_A3.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(build(), f, indent=1, ensure_ascii=False)
    print(f"wrote {out}: {len(_CASES)} cases")
