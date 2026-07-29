"""S5_gen_network.py — 将 S2P1_low_configs.json 映射为网络用例并复用 5a 管道

由 S5_mapping_spec.md §网络用例映射 翻译生成。
产出 S2P2_network_cases.json（可审查）+ S5_mapped_cases_network.json（最终）。
"""
import json
import math
import os

from S5_case_mapper import main

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def map_network_to_path_cases(configs_file):
    """S2P1_low_configs.json -> 算子参数名 case 列表（_group="network"）。"""
    with open(configs_file) as f:
        configs = json.load(f)

    cases = []
    for cfg in configs:
        case = {}
        # shape：乘积映射（var 逐元素张量总元素数）
        var_shape = cfg["shapes"]["varRef_shape"]
        case["shape"] = int(math.prod(var_shape)) if var_shape else 1
        # dtype 映射：直接透传
        case["var_dtype"] = cfg["dtypes"]
        # _group 固定
        case["_group"] = "network"
        cases.append(case)

    return cases


def run():
    low_configs_file = os.path.join(OUT_DIR, "S2P1_low_configs.json")
    network_cases_file = os.path.join(OUT_DIR, "S2P2_network_cases.json")
    network_out_file = os.path.join(OUT_DIR, "S5_mapped_cases_network.json")

    # 1. 语义 -> 算子参数
    cases = map_network_to_path_cases(low_configs_file)
    with open(network_cases_file, "w") as f:
        json.dump(cases, f, indent=2)
    print(f"Written {len(cases)} cases to S2P2_network_cases.json")

    # 2. 复用 5a 管道
    main(network_cases_file, network_out_file, id_prefix="network")

    # 3. 附加元数据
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
