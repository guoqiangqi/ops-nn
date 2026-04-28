#!/usr/bin/env python3
import json
from pathlib import Path
ROOT = Path("/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad") # 修改为你的silu_grad目录
CASE_DIR = ROOT / "cases"
GOLDEN_FILE = ROOT / "golden/silu_grad_expect.py"

# 数据类型与误差阈值配置
DTYPE_CONFIG = {
    "float16": {"threshold": [0.001, 0.001], "label": "float16"},
    "bfloat16": {"threshold": [0.008, 0.008], "label": "bfloat16"},
}

# Shape 配置
SHAPE_CONFIG = {
    "aligned": {
        "small": [256],
        "medium": [20480],
        "large": [262144],
    }
}

# SiluGrad 测试场景 (无属性参数)
SCENARIOS = {
    "mixed_sign": {
        "dy_range": [0, 1],      # 上游梯度通常为正
        "x_range": [-10.0, 10.0],
    }

}

def make_tensor_desc(name, dtype, shape, value_range):
    return {
        "name": name,
        "format": "ND",
        "data_type": dtype,
        "param_type": "required",
        "shape": shape,
        "data_path": "",
        "value_range": value_range,
    }

def make_output_desc(dtype, shape):
    return {
        "name": "dx",
        "format": "ND",
        "data_type": dtype,
        "param_type": "required",
        "shape": shape,
        "data_path": "",
        "golden_path": "",
        "err_threshold": DTYPE_CONFIG[dtype]["threshold"],
    }

def make_silu_grad_case(dtype, shape_type, size_class, scenario_name):
    shape = SHAPE_CONFIG[shape_type][size_class]
    scenario = SCENARIOS[scenario_name]
    case_name = f"{DTYPE_CONFIG[dtype]['label']}_{shape_type}_{scenario_name}_{size_class}"
    return {
        "case_name": case_name,
        "op_name": "SiluGrad",
        "case_path": str(ROOT),
        "expect_func": f"{GOLDEN_FILE}:silu_grad_custom_expect",
        "input_desc": [
            make_tensor_desc("dy", dtype, shape, scenario["dy_range"]),
            make_tensor_desc("x", dtype, shape, scenario["x_range"]),
        ],
        "output_desc": [make_output_desc(dtype, shape)],
        "attr_desc": [],  # SiluGrad 没有属性参数
    }

def generate_custom_cases():
    cases = []
    for dtype in DTYPE_CONFIG:
        for shape_type in SHAPE_CONFIG:
            for scenario_name in SCENARIOS:
                for size_class in ("small", "medium", "large"):
                    cases.append(make_silu_grad_case(dtype, shape_type, size_class, scenario_name))
    return cases

def main():
    CASE_DIR.mkdir(parents=True, exist_ok=True)
    custom_cases = generate_custom_cases()
    (CASE_DIR / "silu_grad_custom_cases.json").write_text(
        json.dumps(custom_cases, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"generated custom cases: {len(custom_cases)}")

if __name__ == "__main__":
    main()