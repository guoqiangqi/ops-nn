#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
"""Step 5 Case Mapper（ApplyAdamD 白盒）。

将 S2P2 抽象参数组合（6 reachable 路径 = 3 dtype x 2 use_nesterov）映射为合法 tensor 构造配置：
  - path 覆盖：每个 reachable TilingKey 一条代表用例（小对齐 shape / 非对齐 tail-block shape 兼顾）。
  - network 用例：优化器典型 1D 权重 shape（4096 / 1024）。
  - 空 tensor 补全：shape=[0] returns_empty 路径。

shape_mapping 来源：S2P1_operator_model.json（运行时加载，dtype 合法集合校验）。
tensors.inputs 仅承载 4 个同形 ND 张量（var/m/v/grad），各带 shape/dtype/_data_range；
6 个标量固定 shape=[1] 且取受控 normal 值，存于 params（不参与 data_range 展开，保证数学良态）。

产物：
  S5_mapped_cases_path.json     （路径覆盖，all normal）
  S5_mapped_cases_network.json  （网络用例，all normal）
  S5_mapped_cases_low.json      （path + network + empty，全 normal）
  S5_mapped_cases_high.json     （path/network 经 data_range 全统一展开 + empty）

data_range 展开策略（5d）：采用「全统一」(all-uniform) 变体——_all_normal + _all_{8 非 normal}。
不做 per-input one-hot：本算子 4 张量同形且二阶矩 v 语义恒 >=0，全统一展开下数学保持自洽良态
（避免单输入 one-hot 导致 v_new<0 → sqrt(NaN) 等与硬件 IEEE 行为相关的脆弱比对），且已覆盖
全部 8 个非 normal data_range 取值；high(73) 远超 minimum_gate_cases(25) 且 > low(9)。
"""
import copy
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "S2P1_operator_model.json")

# 6 个标量固定受控 normal 取值（典型 Adam 超参；保证 lr_t、分母良态）
SCALARS = {
    "beta1_power": 0.9, "beta2_power": 0.999, "lr": 0.001,
    "beta1": 0.9, "beta2": 0.999, "epsilon": 1.0e-8,
}
MAIN = ["var", "m", "v", "grad"]
OUT = ["var", "m", "v"]

NON_NORMAL = ["zero", "extreme", "negative", "tiny_pos",
              "all_ones", "near_zero", "with_inf", "with_nan"]

# C_DT: FLOAT=0, FLOAT16=1, BF16=27 ；TilingKey = C_DT + (use_nesterov<<8)
C_DT = {"float32": 0, "float16": 1, "bfloat16": 27}


def tiling_key(dtype, nes):
    return C_DT[dtype] + (256 if nes else 0)


def group_of(nes):
    return "nesterov_on" if nes else "nesterov_off"


def make_case(cid, dtype, nes, shape):
    """构造一个 all-normal base case（tensors.inputs = 4 主张量；标量入 params）。"""
    n_inputs = {name: {"shape": list(shape), "dtype": dtype, "_data_range": "normal"} for name in MAIN}
    n_outputs = {name: {"shape": list(shape), "dtype": dtype} for name in OUT}
    params = {
        "dtype": dtype,
        "use_nesterov": bool(nes),
        "use_locking": False,
        "shape": list(shape),
        "tiling_key": tiling_key(dtype, nes),
        "_group": group_of(nes),
    }
    params.update(SCALARS)
    return {
        "id": cid,
        "enabled": True,
        "params": params,
        "tensors": {"inputs": n_inputs, "outputs": n_outputs},
    }


def set_all_data_range(case, dr):
    for spec in case["tensors"]["inputs"].values():
        if spec is None:
            continue
        spec["_data_range"] = dr
    return case


def expand_high(cases):
    """全统一 data_range 展开：每 base → _all_normal + _all_{8 非 normal}。"""
    expanded = []
    for c in cases:
        nc = copy.deepcopy(c)
        nc["id"] = f"{c['id']}_all_normal"
        set_all_data_range(nc, "normal")
        expanded.append(nc)
        for dr in NON_NORMAL:
            nc = copy.deepcopy(c)
            nc["id"] = f"{c['id']}_all_{dr}"
            set_all_data_range(nc, dr)
            expanded.append(nc)
    return expanded


_COMPACT_KEYS = ("shape", "dtype", "id", "_group", "_data_range")


def _compact_json(text):
    for key in _COMPACT_KEYS:
        text = re.sub(
            rf'("{key}"): \[\s*\n((?:\s+[^\n]+,\n)*\s+[^\n]+\n\s*)\]',
            lambda m: f'{m.group(1)}: [{", ".join(l.strip().rstrip(",") for l in m.group(2).strip().splitlines() if l.strip())}]',
            text, flags=re.MULTILINE,
        )
        text = re.sub(
            rf'("{key}"): ("[^"]*"|\d+(?:\.\d+)?(?:e[+-]?\d+)?)',
            rf'\1: \2',
            text, flags=re.MULTILINE,
        )
    return text


def main():
    # 运行时加载 operator_model（dtype 合法集合校验，禁止硬编码）
    with open(MODEL) as f:
        model = json.load(f)
    valid_dtypes = set(model["shape_mapping"]["dtype"]["values"])

    # --- path 覆盖：6 reachable TilingKey 各一条（小对齐 / 非对齐 tail-block 兼顾）---
    path_specs = [
        ("case00001", "float32",  0, [2, 3]),    # key 0   FP32 no-cast non-nesterov 单 loop
        ("case00002", "float32",  1, [4093]),    # key 256 FP32 nesterov 多 loop + tail
        ("case00003", "float16",  0, [4093]),    # key 1   FP16 cast-up non-nesterov tail
        ("case00004", "float16",  1, [2, 3]),    # key 257 FP16 cast-up nesterov 单 loop
        ("case00005", "bfloat16", 0, [2, 3]),    # key 27  BF16 cast-up non-nesterov 单 loop
        ("case00006", "bfloat16", 1, [4093]),    # key 283 BF16 cast-up nesterov tail
    ]
    # --- network 用例：优化器典型 1D 权重 ---
    network_specs = [
        ("network00001", "float32", 0, [4096]),
        ("network00002", "float16", 0, [1024]),
    ]
    # --- 空 tensor ---
    empty_specs = [
        ("case00007_empty", "float32", 0, [0]),
    ]

    for _, dt, _, _ in path_specs + network_specs + empty_specs:
        assert dt in valid_dtypes, f"dtype {dt} not in operator_model"

    path_cases = [make_case(*s) for s in path_specs]
    network_cases = [make_case(*s) for s in network_specs]
    empty_cases = [make_case(*s) for s in empty_specs]
    for c in empty_cases:
        c["params"]["_group"] = "var_m_v_grad_empty"

    # path / network 中间产物
    with open(os.path.join(HERE, "S5_mapped_cases_path.json"), "w") as f:
        json.dump({"cases": path_cases}, f, ensure_ascii=False, indent=2)
    with open(os.path.join(HERE, "S5_mapped_cases_network.json"), "w") as f:
        json.dump({"cases": network_cases}, f, ensure_ascii=False, indent=2)

    # low：path + network + empty，全 normal
    low = [set_all_data_range(copy.deepcopy(c), "normal") for c in path_cases + network_cases + empty_cases]
    with open(os.path.join(HERE, "S5_mapped_cases_low.json"), "w") as f:
        raw = json.dumps({"cases": low}, indent=2, ensure_ascii=False)
        f.write(_compact_json(raw))

    # high：path/network 经全统一 data_range 展开 + empty（normal）
    high = expand_high(path_cases) + empty_cases + expand_high(network_cases)
    with open(os.path.join(HERE, "S5_mapped_cases_high.json"), "w") as f:
        json.dump({"cases": high}, f, ensure_ascii=False, indent=2)

    print(f"[S5] path={len(path_cases)} network={len(network_cases)} empty={len(empty_cases)}")
    print(f"[S5] low={len(low)} high={len(high)}")
    # 覆盖自检
    keys_low = sorted({c["params"]["tiling_key"] for c in low})
    keys_high = sorted({c["params"]["tiling_key"] for c in high})
    print(f"[S5] tiling_keys low={keys_low} high={keys_high}")


if __name__ == "__main__":
    main()
