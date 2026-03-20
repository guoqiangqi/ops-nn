#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
swiglu_mx_quant 算子测试用例生成脚本
"""

import csv
import math
import random

# 算子名
OP_NAME = 'swiglu_mx_quant'

# 输入信息组合取值范围
X_DTYPES = ['float16', 'bfloat16']
GROUP_DTYPES = ['int32', 'int64']
ACTIVATE_LEFT_OPTIONS = [False, True]
SWIGLU_MODE_OPTIONS = [0, 1]

# 输出y类型/dst_type/round_mode/scale_alg 映射
OUTPUT_CONFIGS = [
    ('float8_e5m2', 35, 'rint', 0),
    ('float8_e4m3fn', 36, 'rint', 0),
    ('float4_e2m1', 40, 'rint', 0),
    ('float4_e2m1', 40, 'round', 0),
    ('float4_e2m1', 40, 'floor', 0),
    ('float4_e1m2', 41, 'rint', 0),
    ('float4_e1m2', 41, 'round', 0),
    ('float4_e1m2', 41, 'floor', 0),
    ('float8_e5m2', 35, 'rint', 1),
    ('float8_e4m3fn', 36, 'rint', 1),
]

# 固定参数
FIXED_PARAMS = {
    'activate_dim': -1,
    'group_mode': 0,
    'axis': -1,
    'clamp_limit': 7.0,
    'glu_alpha': 1.702,
    'glu_bias': 1.0,
}
MXSCALE_DTYPE = 'float8_e8m0'

# input_data_ranges 取值范围及概率
# float16: 概率 [0.2, 0.2, 0.2, 0.2, 0.1, 0.1]
FLOAT16_DATA_RANGES = [
    ((-6.10352e-05, 6.10352e-05), (1, 2)),
    ((-1, 1), (1, 2)),
    ((-10, 10), (1, 2)),
    ((-512, 512), (1, 2)),
    ((-8192, 8192), (1, 2)),
    ((-65504, 65504), (1, 2)),
    ((float('-inf'), float('inf'), float('nan'), 0, -0), (1, 2)),
]
FLOAT16_WEIGHTS = [0.1, 0.2, 0.2, 0.2, 0.1, 0.1, 0.1]

# bfloat16: 概率 [0.2, 0.2, 0.2, 0.2, 0.1, 0.1]
BFLOAT16_DATA_RANGES = [
    ((-1.1755e-38, 1.1755e-38), (1, 2)),
    ((-1, 1), (1, 2)),
    ((-10, 10), (1, 2)),
    ((-4096, 4096), (1, 2)),
    ((-16777216, 16777216), (1, 2)),
    ((-3.4028234e+38, 3.4028234e+38), (1, 2)),
    ((float('-inf'), float('inf'), float('nan'), 0, -0), (1, 2)),
]
BFLOAT16_WEIGHTS = [0.1, 0.2, 0.2, 0.2, 0.1, 0.1, 0.1]


def format_data_ranges(data_range):
    """格式化 input_data_ranges，处理特殊值"""
    x_range, group_range = data_range
    # 处理x_range中的特殊值
    formatted_x = []
    for val in x_range:
        if isinstance(val, float):
            if val == float('-inf'):
                formatted_x.append('-inf')
            elif val == float('inf'):
                formatted_x.append('inf')
            elif val != val:  # NaN check
                formatted_x.append('nan')
            elif val == 0.0 and str(val) == '-0.0':
                formatted_x.append('-0')
            else:
                formatted_x.append(val)
        else:
            formatted_x.append(val)
    return (tuple(formatted_x), group_range)


def generate_x_shape():
    """生成x的shape：2D-7D维度泛化，尾轴是4的倍数，所有轴乘积不大于20000000"""
    ndim = random.randint(2, 7)

    shape = []
    # 生成各维度大小，完全使用随机值
    for i in range(ndim - 1):
        # 前面的维度取值范围：1-2048，完全随机
        dim_size = random.randint(1, 2048)
        shape.append(dim_size)

    # 最后一维必须是4的倍数，使用随机值
    # 尾轴范围：4到32768，且是4的倍数
    # last_dim_base = random.randint(1, 8192)  # 1*4=4 到 8192*4=32768
    last_dim_base = random.randint(8192, 20480)  # 8192*4=32768 到 20480*4=81920，非全载
    last_dim = last_dim_base * 4

    # 检查总乘积是否超过限制
    total_size = 1
    for d in shape:
        total_size *= d
    total_size *= last_dim

    # 如果超过限制，缩小维度
    while total_size > 20000000:
        if len(shape) > 0:
            idx = random.randint(0, len(shape) - 1)
            if shape[idx] > 1:
                shape[idx] = max(1, shape[idx] - random.randint(1, max(1, shape[idx] // 2)))
        else:
            last_dim = max(64, last_dim - random.randint(4, max(4, last_dim // 4)))
            last_dim = (last_dim // 4) * 4  # 保持是4的倍数

        total_size = 1
        for d in shape:
            total_size *= d
        total_size *= last_dim

    shape.append(last_dim)
    return tuple(shape)


def generate_group_shape():
    """生成group的shape：1D，尾轴取值在1到256之间；或 None 表示不存在"""
    if random.random() < 0.5:
        # None 表示不存在
        return None
    else:
        # 1D，尾轴取值在1到256之间
        last_dim = random.randint(1, 256)
        return (last_dim,)


def derive_y_shape(x_shape):
    """推导y的shape：尾轴是x的一半，其余轴与x一致"""
    y_shape = list(x_shape[:-1]) + [x_shape[-1] // 2]
    return tuple(y_shape)


def derive_mxscale_shape(x_shape, group_shape):
    """
    推导mxscale的shape：
    - mxscale的shape总维度比x多一维，最后一维等于2
    - 当group的shape为None时，倒数第二维等于ceil(x的shape尾轴, 64)
    - 当group不为None时，倒数第二维等于floor(x的shape尾轴, 64) + group_shape的尾轴值
    - 前面各维度shape值与x的前若干维一致
    """
    x_last_dim = x_shape[-1]

    if False : # group_shape is not None and axis != -1:
        group_last_dim = group_shape[-1]
        # floor(x_last_dim / 64) + group_last_dim
        scale_dim = math.floor((x_last_dim  / 2) / 64) + group_last_dim
    else:
        # ceil(x_last_dim / 64)
        scale_dim = math.ceil((x_last_dim  / 2) / 64)

    # mxscale的shape: x的前面维度 + [scale_dim, 2]
    mxscale_shape = list(x_shape[:-1]) + [scale_dim, 2]
    return tuple(mxscale_shape)


def format_shape_tuple(x_shape, group_shape):
    """将shape格式化为正确的字符串格式: ((x_shape), (group_shape)) 或 ((x_shape), None)"""
    if group_shape is None:
        return f"({x_shape}, None)"
    else:
        return f"({x_shape}, {group_shape})"


def generate_test_case(case_num):
    """生成一条测试用例"""
    # 1. 随机选择输入信息组合
    x_dtype = random.choice(X_DTYPES)
    group_dtype = random.choice(GROUP_DTYPES)
    activate_left = random.choice(ACTIVATE_LEFT_OPTIONS)
    swiglu_mode = random.choice(SWIGLU_MODE_OPTIONS)
    y_dtype, dst_type, round_mode, scale_alg = random.choice(OUTPUT_CONFIGS)

    # 2. 生成shape
    x_shape = generate_x_shape()
    group_shape = generate_group_shape()
    y_shape = derive_y_shape(x_shape)
    mxscale_shape = derive_mxscale_shape(x_shape, group_shape)

    # 3. 生成动态shape（将值变为-1）
    x_dyn_shape = tuple(-1 for _ in x_shape)
    group_dyn_shape = None if group_shape is None else tuple(-1 for _ in group_shape)
    y_dyn_shape = tuple(-1 for _ in y_shape)
    mxscale_dyn_shape = tuple(-1 for _ in mxscale_shape)

    # 4. 组装stc_inputs
    stc_inputs = format_shape_tuple(x_shape, group_shape)
    dyn_inputs = format_shape_tuple(x_dyn_shape, group_dyn_shape)

    # 5. 组装stc_outputs
    stc_outputs = format_shape_tuple(y_shape, mxscale_shape)
    dyn_outputs = format_shape_tuple(y_dyn_shape, mxscale_dyn_shape)

    # 6. 组装dtypes
    stc_input_dtypes = (x_dtype, group_dtype if group_shape is not None else 'bool')
    dyn_input_dtypes = stc_input_dtypes
    output_dtypes = (y_dtype, MXSCALE_DTYPE)

    # 7. 组装other_compilation_params
    params = FIXED_PARAMS.copy()
    params['activate_left'] = activate_left
    params['swiglu_mode'] = swiglu_mode
    params['scale_alg'] = scale_alg
    params['dst_type'] = dst_type
    params['round_mode'] = round_mode

    # 8. input_data_ranges 根据x_dtype选择
    if x_dtype == 'float16':
        input_data_ranges = random.choices(FLOAT16_DATA_RANGES, weights=FLOAT16_WEIGHTS, k=1)[0]
    else:  # bfloat16
        input_data_ranges = random.choices(BFLOAT16_DATA_RANGES, weights=BFLOAT16_WEIGHTS, k=1)[0]
    input_data_ranges = format_data_ranges(input_data_ranges)

    # 9. testcase_name 和 op_name
    testcase_name = f"{OP_NAME}_{case_num:03d}"

    return {
        'testcase_name': testcase_name,
        'op_name': OP_NAME,
        'stc_inputs': stc_inputs,
        'dyn_inputs': dyn_inputs,
        'stc_ori_inputs': stc_inputs,
        'dyn_ori_inputs': dyn_inputs,
        'stc_outputs': stc_outputs,
        'stc_ori_outputs': stc_outputs,
        'dyn_outputs': dyn_outputs,
        'dyn_ori_outputs': dyn_outputs,
        'stc_input_dtypes': stc_input_dtypes,
        'dyn_input_dtypes': dyn_input_dtypes,
        'output_dtypes': output_dtypes,
        'other_compilation_params': params,
        'input_data_ranges': input_data_ranges,
    }


def main():
    """主函数：生成200条测试用例"""
    output_file = '/home/code/ops-nn/quant/swiglu_mx_quant/swiglu_mx_quant2.csv'

    # 表头
    fieldnames = [
        'testcase_name', 'op_name',
        'stc_inputs', 'dyn_inputs', 'stc_ori_inputs', 'dyn_ori_inputs',
        'stc_outputs', 'stc_ori_outputs', 'dyn_outputs', 'dyn_ori_outputs',
        'stc_input_dtypes', 'dyn_input_dtypes', 'output_dtypes',
        'other_compilation_params', 'input_data_ranges'
    ]

    # 生成200条用例
    test_cases = []
    for i in range(400, 601):
        test_case = generate_test_case(i)
        test_cases.append(test_case)

    # 写入CSV文件
    with open(output_file, 'w', newline='') as f:
        # 先写入表头
        f.write(','.join(fieldnames) + '\n')
        # 再写入数据行，testcase_name和op_name不加引号，其他列加引号
        for case in test_cases:
            row = []
            for i, key in enumerate(fieldnames):
                value = case[key]
                if key in ('testcase_name', 'op_name'):
                    # 不加引号
                    row.append(str(value))
                else:
                    # 加引号
                    row.append(f'"{value}"')
            f.write(','.join(row) + '\n')

    print(f"成功生成 {len(test_cases)} 条测试用例，保存至 {output_file}")


if __name__ == '__main__':
    random.seed(42)  # 设置随机种子以确保可复现
    main()