#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate generalized test cases for rms_norm_dynamic_mx_quant operator
"""

import csv
import random
import math

def generate_testcase_row(testcase_id, dst_type_str, dst_type_val, scale_alg, input_dtype, gamma_dtype, 
                          has_beta, numM, numN, data_range_x, data_range_gamma):
    """Generate a single test case row"""
    testcase_name = f"G{testcase_id:03d}_{input_dtype}_{dst_type_str}_{numM}x{numN}"
    
    if has_beta:
        testcase_name += "_b"
    
    op_name = "rms_norm_dynamic_mx_quant"
    
    # Input dtypes
    stc_input_dtypes = f"('{input_dtype}', '{gamma_dtype}', '{gamma_dtype}')"
    
    # Compilation params
    other_compilation_params = f"{{'epsilon': 1e-06, 'dst_type': {dst_type_val}, 'round_mode': 'rint', 'scale_alg': {scale_alg}, 'output_rstd': True}}"
    
    # Input shapes
    if has_beta:
        stc_inputs = f"(({numM}, {numN}), ({numN},), ({numN},))"
        dyn_inputs = f"((-1, -1), (-1,), (-1,))"
    else:
        stc_inputs = f"(({numM}, {numN}), ({numN},), None)"
        dyn_inputs = f"((-1, -1), (-1,), None)"
    
    # Output types
    if dst_type_str == "f8e4m3fn":
        output_dtype = "float8_e4m3fn"
    elif dst_type_str == "f8e5m2":
        output_dtype = "float8_e5m2"
    elif dst_type_str == "f4e2m1":
        output_dtype = "float4_e2m1"
    elif dst_type_str == "f4e1m2":
        output_dtype = "float4_e1m2"
    else:
        output_dtype = dst_type_str
    
    output_dtypes = f"('{output_dtype}', 'float8_e8m0', 'float32')"
    
    # Output shapes - mxscale shape is (m, ceil(n/32), 2)
    mx_block_num = (numN + 31) // 32
    mx_block_num_aligned = (mx_block_num + 1) // 2 * 2
    stc_outputs = f"(({numM}, {numN}), ({numM}, {mx_block_num}, 2), ({numM}, 1))"
    
    # Formats
    stc_input_formats = "('ND', 'ND', 'ND')"
    output_formats = "('ND', 'ND', 'ND')"
    
    # Dynamic shapes
    dyn_input_dtypes = stc_input_dtypes
    dyn_outputs = f"((-1, -1), (-1, -1, -1), (-1, -1))"
    
    # Data ranges
    input_data_ranges = f"(({data_range_x[0]}, {data_range_x[1]}), ({data_range_gamma[0]}, {data_range_gamma[1]}), ({data_range_gamma[0]}, {data_range_gamma[1]}))"
    
    # Precision tolerances
    precision_tolerances = "((0.005, 0.005), (0.005, 0.005), (0.001, 0.001),)"
    
    # Absolute precision
    absolute_precision = 0
    
    return [
        testcase_name,
        op_name,
        stc_input_dtypes,
        other_compilation_params,
        stc_inputs,
        output_dtypes,
        stc_outputs,
        stc_input_formats,
        output_formats,
        dyn_inputs,
        dyn_input_dtypes,
        dyn_outputs,
        input_data_ranges,
        precision_tolerances,
        absolute_precision
    ]

def get_data_range(dtype):
    """Get appropriate data range for dtype"""
    if dtype == "float16":
        return [(-10, 10), (-2, 2)]
    elif dtype == "bfloat16":
        return [(-100, 100), (-5, 5)]
    elif dtype == "float32":
        return [(-10, 10), (-2, 2)]
    else:
        return [(-10, 10), (-2, 2)]

def generate_fp8_testcases():
    """Generate 100 FP8 test cases"""
    testcases = []
    
    # FP8 dst types
    fp8_types = [("f8e4m3fn", 36), ("f8e5m2", 35)]
    
    # Input dtypes
    input_dtypes = [("bfloat16", "bfloat16"), ("float16", "float16"), 
                    ("bfloat16", "float32"), ("float16", "float32")]
    
    # numN values covering different segments (1-8000)
    # Key boundaries: 32 (MX_BLOCK_SIZE), 64, 128, 256, 512, 1024, 2048, 4096, 8000
    numN_values = [
        1, 2, 4, 7, 8, 16, 31, 32, 33, 63, 64, 65, 95, 96, 97,
        127, 128, 129, 159, 160, 161, 191, 192, 193, 194, 195, 196, 197, 198, 199,
        200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216,
        217, 218, 219, 220, 221, 222, 223, 224, 225,
        255, 256, 257, 383, 384, 385, 511, 512, 513, 767, 768, 769,
        1023, 1024, 1025, 1026,
        1535, 1536, 2047, 2048, 2049,
        3071, 3072, 4095, 4096, 4097,
        6143, 6144, 7999, 8000
    ]
    
    # numM values
    numM_values = [1, 2, 4, 7, 8, 16, 32, 37, 64, 128, 256, 512, 1024, 2048, 4096, 10240]
    
    testcase_id = 1
    for i in range(100):
        # Select parameters
        dst_type_str, dst_type_val = fp8_types[i % len(fp8_types)]
        input_dtype, gamma_dtype = input_dtypes[i % len(input_dtypes)]
        scale_alg = i % 2  # Alternate between 0 and 1
        has_beta = (i % 3) != 0  # 2/3 have beta
        
        # Select numN covering different segments
        if i < 30:
            numN = numN_values[i % len(numN_values)]
        elif i < 60:
            numN = random.randint(1, 1000)
        else:
            numN = random.randint(1000, 8000)
        
        # Select numM
        numM = numM_values[i % len(numM_values)]
        
        # Get data ranges
        data_range_x, data_range_gamma = get_data_range(input_dtype)
        
        # Generate testcase
        row = generate_testcase_row(
            testcase_id, dst_type_str, dst_type_val, scale_alg,
            input_dtype, gamma_dtype, has_beta, numM, numN,
            data_range_x, data_range_gamma
        )
        testcases.append(row)
        testcase_id += 1
    
    return testcases

def generate_fp4_testcases():
    """Generate 100 FP4 test cases"""
    testcases = []
    
    # FP4 dst types
    fp4_types = [("f4e2m1", 40), ("f4e1m2", 39)]
    
    # Input dtypes
    input_dtypes = [("bfloat16", "bfloat16"), ("float16", "float16"), 
                    ("bfloat16", "float32"), ("float16", "float32")]
    
    # numN values covering different segments (1-8000)
    numN_values = [
        1, 2, 4, 7, 8, 16, 31, 32, 33, 63, 64, 65, 95, 96, 97,
        127, 128, 129, 159, 160, 161, 191, 192, 193, 194, 195, 196, 197, 198, 199,
        200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216,
        217, 218, 219, 220, 221, 222, 223, 224, 225,
        255, 256, 257, 383, 384, 385, 511, 512, 513, 767, 768, 769,
        1023, 1024, 1025, 1026,
        1535, 1536, 2047, 2048, 2049,
        3071, 3072, 4095, 4096, 4097,
        6143, 6144, 7999, 8000
    ]
    
    # numM values
    numM_values = [1, 2, 4, 7, 8, 16, 32, 37, 64, 128, 256, 512, 1024, 2048, 4096, 10240]
    
    testcase_id = 1
    for i in range(100):
        # Select parameters
        dst_type_str, dst_type_val = fp4_types[i % len(fp4_types)]
        input_dtype, gamma_dtype = input_dtypes[i % len(input_dtypes)]
        scale_alg = i % 2  # Alternate between 0 and 1
        has_beta = (i % 3) != 0  # 2/3 have beta
        
        # Select numN covering different segments
        if i < 30:
            numN = numN_values[i % len(numN_values)]
        elif i < 60:
            numN = random.randint(1, 1000)
        else:
            numN = random.randint(1000, 8000)
        
        # Select numM
        numM = numM_values[i % len(numM_values)]
        
        # Get data ranges
        data_range_x, data_range_gamma = get_data_range(input_dtype)
        
        # Generate testcase
        row = generate_testcase_row(
            testcase_id, dst_type_str, dst_type_val, scale_alg,
            input_dtype, gamma_dtype, has_beta, numM, numN,
            data_range_x, data_range_gamma
        )
        testcases.append(row)
        testcase_id += 1
    
    return testcases

def write_csv(filename, testcases):
    """Write test cases to CSV file"""
    header = [
        "testcase_name", "op_name", "stc_input_dtypes", "other_compilation_params",
        "stc_inputs", "output_dtypes", "stc_outputs", "stc_input_formats",
        "output_formats", "dyn_inputs", "dyn_input_dtypes", "dyn_outputs",
        "input_data_ranges", "precision_tolerances", "absolute_precision"
    ]
    
    with open(filename, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(header)
        for testcase in testcases:
            writer.writerow(testcase)

def main():
    """Main function"""
    random.seed(42)  # For reproducibility
    
    # Generate FP8 test cases
    fp8_testcases = generate_fp8_testcases()
    write_csv('/home/zzz/code/ops-nn_4719/op_testcases_fp8.csv', fp8_testcases)
    print(f"Generated {len(fp8_testcases)} FP8 test cases")
    
    # Generate FP4 test cases
    fp4_testcases = generate_fp4_testcases()
    write_csv('/home/zzz/code/ops-nn_4719/op_testcases_fp4.csv', fp4_testcases)
    print(f"Generated {len(fp4_testcases)} FP4 test cases")

if __name__ == "__main__":
    main()
