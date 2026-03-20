#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
为CSV文件添加remark列
"""

import csv
import ast

def get_data_range_type(x_range, x_dtype):
    """根据input_data_ranges和输入类型判断数据范围类型"""
    # 解析范围
    try:
        if isinstance(x_range, str):
            # 处理字符串格式
            x_range_clean = x_range.strip("()")
            vals = []
            for v in x_range_clean.split(','):
                v = v.strip().strip("'\"")
                # 检查特殊值
                if v in ('-inf', 'inf', 'nan', '-0'):
                    return 'special'
                try:
                    vals.append(float(v))
                except:
                    pass
        elif isinstance(x_range, (list, tuple)):
            # 检查是否有特殊值
            for val in x_range:
                if isinstance(val, str) and val in ('-inf', 'inf', 'nan', '-0'):
                    return 'special'
                if isinstance(val, float):
                    if val != val:  # NaN check
                        return 'special'
                    if val == float('-inf') or val == float('inf'):
                        return 'special'
            vals = [abs(v) for v in x_range if isinstance(v, (int, float))]
        else:
            return 'normal'

        if len(vals) >= 2:
            max_val = max(vals)

            # 根据输入类型判断
            if x_dtype == 'float16':
                # float16 subnormal range: about 5.96e-8 to 6.1e-5
                if max_val <= 6.2e-5:
                    return 'subnormal'
                # float16 max: 65504 (使用>=判断)
                elif max_val >= 65504:
                    return 'maximum'
                else:
                    return 'normal'
            else:  # bfloat16
                # bfloat16 subnormal range: about 1.18e-38
                if max_val <= 1.2e-38:
                    return 'subnormal'
                # bfloat16 max: about 3.4e38
                elif max_val >= 3.4e38:
                    return 'maximum'
                else:
                    return 'normal'
    except:
        return 'normal'

    return 'normal'


def parse_case(row):
    """解析一行用例，提取关键信息"""
    # 解析stc_input_dtypes
    dtypes_str = row['stc_input_dtypes']
    # 移除外层的方括号
    if dtypes_str.startswith('[') and dtypes_str.endswith(']'):
        dtypes_str = dtypes_str[1:-1]
    dtypes = ast.literal_eval(dtypes_str)
    x_dtype = dtypes[0]
    group_dtype = dtypes[1]

    # 解析stc_inputs判断group是否为None
    inputs_str = row['stc_inputs']
    if 'None' in inputs_str:
        group_status = 'None'
    else:
        # 解析group shape
        try:
            inputs = ast.literal_eval(inputs_str)
            if inputs[1] is None:
                group_status = 'None'
            else:
                group_status = group_dtype
        except:
            group_status = group_dtype

    # 解析output_dtypes
    out_dtypes_str = row['output_dtypes']
    if out_dtypes_str.startswith('[') and out_dtypes_str.endswith(']'):
        out_dtypes_str = out_dtypes_str[1:-1]
    out_dtypes = ast.literal_eval(out_dtypes_str)
    y_dtype = out_dtypes[0]

    # 解析other_compilation_params
    params_str = row['other_compilation_params']
    if params_str.startswith('[') and params_str.endswith(']'):
        params_str = params_str[1:-1]
    params = ast.literal_eval(params_str)
    round_mode = params.get('round_mode', 'rint')
    swiglu_mode = params.get('swiglu_mode', 0)
    activate_left = params.get('activate_left', False)

    # 解析input_data_ranges
    ranges_str = row['input_data_ranges']
    if ranges_str.startswith('[') and ranges_str.endswith(']'):
        ranges_str = ranges_str[1:-1]
    try:
        ranges = ast.literal_eval(ranges_str)
        x_range = ranges[0]
        data_range_type = get_data_range_type(x_range, x_dtype)
    except:
        data_range_type = 'normal'

    return {
        'x_dtype': x_dtype,
        'group_status': group_status,
        'y_dtype': y_dtype,
        'round_mode': round_mode,
        'swiglu_mode': swiglu_mode,
        'activate_left': activate_left,
        'data_range_type': data_range_type
    }


def generate_remark(info):
    """生成remark字符串"""
    # 格式: input fp16/bf16, group None/int32/int64, output fp8_e4m3fn/fp8_e5m2/fp4_e2m1/fp4_e1m2,
    #       roundmode rint/round/floor, swiglu_mode 0/1, activate_left False/True, data_range subnormal/normal/maximum

    x_dtype = 'fp16' if info['x_dtype'] == 'float16' else 'bf16'
    group = info['group_status']
    y_dtype = info['y_dtype']
    round_mode = info['round_mode']
    swiglu_mode = info['swiglu_mode']
    activate_left = info['activate_left']
    data_range = info['data_range_type']

    remark = f"input {x_dtype}, group {group}, output {y_dtype}, roundmode {round_mode}, swiglu_mode {swiglu_mode}, activate_left {activate_left}, data_range {data_range}"

    return remark


def main():
    input_file = '/home/code/ops-nn/quant/swiglu_mx_quant/swiglu_mx_quant.csv'
    output_file = '/home/code/ops-nn/quant/swiglu_mx_quant/swiglu_mx_quant.csv'

    # 读取所有行
    rows = []
    fieldnames = []

    with open(input_file, 'r', newline='') as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        for row in reader:
            # 跳过重复的表头行
            if row['testcase_name'] == 'testcase_name':
                continue
            rows.append(row)

    print(f"读取 {len(rows)} 条用例")

    # 为每行添加remark
    for row in rows:
        info = parse_case(row)
        remark = generate_remark(info)
        row['remark'] = remark

    # 写回文件
    with open(output_file, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"成功添加remark列，保存至 {output_file}")


if __name__ == '__main__':
    main()