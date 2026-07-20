#!/usr/bin/env python3
# coding: utf-8
"""
S5_map_network.py — Step 5b：S2P1_low_configs.json -> S2P2_network_cases.json -> S5_mapped_cases_network.json

映射规则翻译自 S5_mapping_spec.md §网络用例映射。
"""

import json
import math
import os

from S5_case_mapper import main

HERE = os.path.dirname(os.path.abspath(__file__))

# §网络用例映射：6 个控制标量的 default 补全值
_SCALAR_DEFAULTS = {
    "beta1_power": 0.9,
    "beta2_power": 0.999,
    "lr": 0.001,
    "beta1": 0.9,
    "beta2": 0.999,
    "epsilon": 1e-08,
}


def map_network_to_path_cases(configs_file):
    """将 S2P1_low_configs.json 转换为 S2P2_network_cases.json 格式"""
    with open(configs_file) as f:
        configs = json.load(f)

    cases = []
    for cfg in configs:
        case = {}

        # dtype 映射：dtypes -> var_dtype（透传）
        case["var_dtype"] = cfg["dtypes"]

        # 直接映射：shapes.var_shape -> var_shape（保留真实网络 rank 与逐维取值）
        var_shape = list(cfg["shapes"]["var_shape"])
        case["var_shape"] = var_shape

        # 乘积映射：var_shape 各维乘积 -> totalNum（对齐 tiling 的 GetShapeSize 语义）
        case["totalNum"] = math.prod(var_shape)

        # attr 补全（不采样，取 default）
        for name, default in _SCALAR_DEFAULTS.items():
            case.setdefault(name, default)

        # m/v/vhat/grad_shape 与 6 个标量 shape 字段：忽略（由 mapper 从 var_shape / 规格构造）
        # network_name / layer_context：元数据，不写入 params

        case["_group"] = "network"
        cases.append(case)

    return cases


def run():
    low_configs_file = os.path.join(HERE, "S2P1_low_configs.json")
    network_cases_file = os.path.join(HERE, "S2P2_network_cases.json")
    network_out_file = os.path.join(HERE, "S5_mapped_cases_network.json")

    # 1. 语义 -> 算子参数
    cases = map_network_to_path_cases(low_configs_file)
    with open(network_cases_file, "w") as f:
        json.dump(cases, f, indent=2)
    print("Written %d cases to S2P2_network_cases.json" % len(cases))

    # 2. 复用 5a 管道
    main(network_cases_file, network_out_file, id_prefix="network")

    # 3. 附加元数据（network_name -> _source, layer_context -> _reason）
    with open(low_configs_file) as f:
        low_configs = json.load(f)
    with open(network_out_file) as f:
        mapped = json.load(f)
    for i, mc in enumerate(mapped["cases"]):
        mc["_source"] = low_configs[i].get("network_name")
        mc["_reason"] = low_configs[i].get("layer_context")
    with open(network_out_file, "w") as f:
        json.dump(mapped, f, indent=2)
    print("Written S5_mapped_cases_network.json")


if __name__ == "__main__":
    run()
