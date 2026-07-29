"""S5_map_network.py — Step 5b：网络 config -> network cases -> 复用 map_case 管道

由 S5_mapping_spec.md §网络用例映射 翻译生成。
"""
import json
import math
import os

from S5_case_mapper import main

out_dir = os.path.dirname(os.path.abspath(__file__))
low_configs_file = os.path.join(out_dir, "S2P1_low_configs.json")
network_cases_file = os.path.join(out_dir, "S2P2_network_cases.json")
network_out_file = os.path.join(out_dir, "S5_mapped_cases_network.json")

TENSORLIST_MAX = 50


def map_network_to_path_cases(configs_file):
    with open(configs_file) as f:
        configs = json.load(f)

    cases = []
    for cfg in configs:
        case = {}
        params_shapes = cfg["shapes"]["paramsRef_shapes"]

        # tensor_count 映射（DYNAMIC）：params 列表长度（截断至硬件上限 50）
        count = min(len(params_shapes), TENSORLIST_MAX)
        case["tensorNum"] = count
        case["params_count"] = count

        # shape 乘积映射：取首个 tensor 的 numel
        case["shape"] = int(math.prod(params_shapes[0]))

        # dtype 映射：直接透传
        case["params_dtype"] = cfg["dtypes"]

        # _group 固定
        case["_group"] = "network"

        cases.append(case)

    return cases


if __name__ == "__main__":
    # 1. 语义 -> 算子参数，写 S2P2_network_cases.json（可审查）
    cases = map_network_to_path_cases(low_configs_file)
    with open(network_cases_file, "w") as f:
        json.dump(cases, f, indent=2)
    print(f"Written {len(cases)} cases to S2P2_network_cases.json")

    # 2. 复用 5a 管道
    main(network_cases_file, network_out_file, id_prefix="network")

    # 3. 附加元数据（low_configs 无 source/reason 字段，用 network_name/layer_context）
    low_configs = json.load(open(low_configs_file))
    with open(network_out_file) as f:
        mapped = json.load(f)
    for i, mc in enumerate(mapped["cases"]):
        mc["_source"] = low_configs[i].get("source", low_configs[i].get("network_name"))
        mc["_reason"] = low_configs[i].get("reason", low_configs[i].get("layer_context"))
    with open(network_out_file, "w") as f:
        json.dump(mapped, f, indent=2)
    print("Written S5_mapped_cases_network.json")
