#!/usr/bin/env python3
import csv
import random

header = "testcase_name,op_name,stc_input_dtypes,other_compilation_params,stc_inputs,output_dtypes,stc_outputs,stc_input_formats,output_formats,dyn_inputs,dyn_input_dtypes,dyn_outputs,input_data_ranges,precision_tolerances,absolute_precision"

x_dtypes = ["float16", "bfloat16"]
gamma_dtypes_map = {
    "float16": ["float16", "float32"],
    "bfloat16": ["bfloat16", "float32"]
}

fp8_configs = [
    {"output_dtype": "float8_e4m3fn", "dst_type": 36, "name": "f8e4m3fn"},
    {"output_dtype": "float8_e5m2", "dst_type": 35, "name": "f8e5m2"},
]

fp4_configs = [
    {"output_dtype": "float4_e2m1", "dst_type": 40, "name": "f4e2m1"},
    {"output_dtype": "float4_e1m2", "dst_type": 39, "name": "f4e1m2"},
]

scale_algs = [0, 1]
n_values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13, 15, 16, 17, 18, 22, 26, 31, 32, 33, 37, 39, 40, 41, 45, 53, 63, 64, 65, 77, 92, 110, 127, 128, 132, 158, 189, 227, 255, 256, 272, 326, 390, 468, 511, 512, 560, 672, 805, 964, 1023, 1024, 1155, 1384, 1658, 1987, 2048, 2381, 2853, 3418, 4096, 4908, 5881, 7046, 8192, 8443, 10116, 10240, 12121, 14523, 16384, 17402, 20851, 24984, 29935, 32768, 35869, 42978, 51496, 61703, 65536, 73932, 88585, 106143, 127181, 131072, 152388, 182592, 196608, 218781, 262144]

data_ranges_options = [
    ("(-10, 10)", "(-10, 10)", "(-10, 10)"),
    ("(-100, 100)", "(-100, 100)", "(-100, 100)"),
    ("(-1, 1)", "(-1, 1)", "(-1, 1)"),
    ("(-2, 2)", "(-2, 2)", "(-2, 2)"),
    ("(-5, 5)", "(-5, 5)", "(-5, 5)"),
    ("(-0.5, 0.5)", "(-0.5, 0.5)", "(-0.5, 0.5)"),
    ("(-50, 50)", "(-50, 50)", "(-50, 50)"),
    ("(-0.01, 0.01)", "(-0.01, 0.01)", "(-0.01, 0.01)"),
    ("(-1, 0)", "(-1, 0)", "(-1, 0)"),
    ("(0, 1)", "(0, 1)", "(0, 1)"),
    ("(-100, 100)", "(-1, 1)", "(-1, 1)"),
    ("(-10, 10)", "(-2, 2)", "(-2, 2)"),
    ("(-2, 2)", "(-0.5, 0.5)", "(-0.5, 0.5)"),
    ("(-1, 0)", "(-0.5, 0.5)", "(-0.5, 0.5)"),
    ("(-5, 5)", "(-1, 0)", "(-1, 0)"),
]

def generate_testcase(idx, config, x_dtype, gamma_dtype, n, scale_alg, has_beta, suffix=""):
    output_dtype = config["output_dtype"]
    dst_type = config["dst_type"]
    name_suffix = config["name"]
    
    x_range = "(-65504, 65504)" if x_dtype == "float16" else "(-100, 100)"
    
    if gamma_dtype == "float32":
        gamma_range = "(-2, 2)"
        beta_range = "(-2, 2)"
    else:
        gamma_range = "(-10, 10)"
        beta_range = "(-10, 10)"
    
    data_range = random.choice(data_ranges_options)
    x_range, gamma_range, beta_range = data_range
    
    if x_dtype == "float16":
        x_range = "(-65504, 65504)" if "-100" in x_range or "100" in x_range else x_range
    
    stc_input_dtypes = f"('{x_dtype}', '{gamma_dtype}', '{gamma_dtype}')"
    
    other_params = f"{{'epsilon': 1e-06, 'dst_type': {dst_type}, 'scale_alg': {scale_alg}, 'round_mode': 'rint', 'output_rstd': True}}"
    
    if has_beta:
        stc_inputs = f"(({n}, 2560), (2560,), (2560,))"
        stc_outputs = f"('{output_dtype}', 'float8_e8m0', 'float32')"
        out_shapes = f"(({n}, 2560), ({n}, 40, 2), ({n}, 1))"
        dyn_inputs = f"((-1, -1), (-1,), (-1,))"
    else:
        stc_inputs = f"(({n}, 2560), (2560,), None)"
        stc_outputs = f"('{output_dtype}', 'float8_e8m0', 'float32')"
        out_shapes = f"(({n}, 2560), ({n}, 40, 2), ({n}, 1))"
        dyn_inputs = f"((-1, -1), (-1,), None)"
    
    stc_input_formats = "('ND', 'ND', 'ND')"
    output_formats = "('ND', 'ND', 'ND')"
    dyn_input_dtypes = f"('{x_dtype}', '{gamma_dtype}', '{gamma_dtype}')"
    dyn_outputs = "((-1, -1), (-1, -1, -1), (-1, -1))"
    input_data_ranges = f"({x_range}, {gamma_range}, {beta_range})"
    precision_tolerances = "((0.005, 0.005), (0.005, 0.005), (0.001, 0.001),)"
    absolute_precision = 0
    
    suffix_str = ""
    if has_beta:
        suffix_str = "_b"
    if gamma_dtype == "float32":
        suffix_str += "sf"
    if suffix_str:
        suffix_str = "_" + suffix_str
    
    testcase_name = f"N{idx:03d}_{x_dtype[:2]}16_{name_suffix}_{n}x2560{suffix_str}"
    
    row = [
        testcase_name,
        "rms_norm_dynamic_mx_quant",
        stc_input_dtypes,
        other_params,
        stc_inputs,
        stc_outputs,
        out_shapes,
        stc_input_formats,
        output_formats,
        dyn_inputs,
        dyn_input_dtypes,
        dyn_outputs,
        input_data_ranges,
        precision_tolerances,
        absolute_precision
    ]
    return row

def generate_testcases(num_cases, configs, start_idx):
    testcases = []
    idx = start_idx
    
    cases_per_config = num_cases // len(configs)
    
    for config in configs:
        for _ in range(cases_per_config):
            x_dtype = random.choice(x_dtypes)
            gamma_dtype = random.choice(gamma_dtypes_map[x_dtype])
            n = random.choice(n_values)
            scale_alg = random.choice(scale_algs)
            has_beta = random.choice([True, False])
            
            row = generate_testcase(idx, config, x_dtype, gamma_dtype, n, scale_alg, has_beta)
            testcases.append(row)
            idx += 1
    
    remaining = num_cases - len(testcases)
    for _ in range(remaining):
        config = random.choice(configs)
        x_dtype = random.choice(x_dtypes)
        gamma_dtype = random.choice(gamma_dtypes_map[x_dtype])
        n = random.choice(n_values)
        scale_alg = random.choice(scale_algs)
        has_beta = random.choice([True, False])
        
        row = generate_testcase(idx, config, x_dtype, gamma_dtype, n, scale_alg, has_beta)
        testcases.append(row)
        idx += 1
    
    return testcases

random.seed(42)

fp8_testcases = generate_testcases(100, fp8_configs, 1)
with open('/home/zzz/code/ops-nn_4719/fp8_testcases.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(header.split(','))
    writer.writerows(fp8_testcases)

fp4_testcases = generate_testcases(100, fp4_configs, 1)
with open('/home/zzz/code/ops-nn_4719/fp4_testcases.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(header.split(','))
    writer.writerows(fp4_testcases)

print(f"Generated {len(fp8_testcases)} FP8 test cases -> fp8_testcases.csv")
print(f"Generated {len(fp4_testcases)} FP4 test cases -> fp4_testcases.csv")
