#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""
parse_tiling_keys.py
解析算子的tiling key模板参数
"""

import os
import re
import json
import sys
import glob
from pathlib import Path


def get_op_type_from_def(op_name, ops_dir):
    """从def文件中获取op_type"""
    def_files = glob.glob(f"{ops_dir}/**/{op_name}_def.cpp", recursive=True)
    if not def_files:
        return None
    
    with open(def_files[0], 'r', encoding='utf-8') as f:
        content = f.read()
        
    # 查找OP_ADD行
    match = re.search(r'OP_ADD\s*\(\s*(\w+)\s*\)', content)
    if match:
        return match.group(1)
    
    return None


def find_template_params_in_file(file_path):
    """在文件中查找模板参数"""
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 查找template <...> 行
    template_pattern = r'template\s*<([^>]+)>'
    template_matches = re.findall(template_pattern, content)
    
    template_params = []
    for match in template_matches:
        # 提取参数名，例如 "int8_t API_LEVEL, int8_t A_TRANS, ..."
        params = match.split(',')
        for param in params:
            # 查找参数名，忽略类型前缀
            param_parts = param.strip().split()
            if len(param_parts) >= 2:
                param_name = param_parts[-1]  # 取最后一个部分作为参数名
                # 移除可能的修饰符
                param_name = re.sub(r'[*&<>]', '', param_name)
                if param_name and not param_name.startswith('int'):
                    template_params.append(param_name)
            else:
                # 如果格式不标准，尝试从末尾提取参数名
                param_match = re.search(r'(\w+)$', param.strip())
                if param_match:
                    param_name = param_match.group(1)
                    if param_name not in ['int', 'int8_t', 'int16_t', 'int32_t', 'int64_t', 'bool', 'char', 'float', 'double', 'size_t']:
                        template_params.append(param_name)
    
    return template_params


def find_kernel_file(op_name, ops_dir):
    """根据op名称查找kernel文件"""
    # 首先尝试精确匹配
    exact_pattern = f"{ops_dir}/**/{op_name}_apt.cpp"
    files = glob.glob(exact_pattern, recursive=True)
    if files:
        return files[0]
    
    # 尝试模糊匹配
    fuzzy_patterns = [
        f"{ops_dir}/**/*{op_name}*.cpp",
        f"{ops_dir}/**/{op_name}*.cpp"
    ]
    
    for pattern in fuzzy_patterns:
        files = glob.glob(pattern, recursive=True)
        for file in files:
            if '_apt.cpp' in file or 'kernel' in file.lower() or 'kernel' in os.path.basename(file).lower():
                return file
    
    return None


def get_available_tiling_keys(op_name, ops_dir, mapping_file):
    """获取指定算子的所有可用tiling keys"""
    # 加载映射文件
    with open(mapping_file, 'r', encoding='utf-8') as f:
        op_mapping = json.load(f)
    
    # 首先尝试从映射中查找精确匹配
    op_type = None
    template_params = []
    
    for mapped_op, info in op_mapping.items():
        if op_name.lower() == mapped_op.lower():
            op_type = mapped_op
            template_params = info.get('template_params', [])
            break
    
    if not op_type:
        # 如果没找到精确匹配，尝试模糊匹配
        for mapped_op, info in op_mapping.items():
            if op_name.lower() in mapped_op.lower() or mapped_op.lower() in op_name.lower():
                op_type = mapped_op
                template_params = info.get('template_params', [])
                break
    
    # 如果还是没找到，尝试从def文件获取op_type
    if not op_type:
        op_type = get_op_type_from_def(op_name, ops_dir)
        if not op_type:
            print(f"警告: 无法找到算子 {op_name} 的op_type，尝试从kernel文件解析")
    
    # 查找kernel文件
    kernel_file = find_kernel_file(op_name, ops_dir)
    if not kernel_file:
        print(f"错误: 无法找到算子 {op_name} 的kernel文件")
        return None, []
    
    print(f"使用kernel文件: {kernel_file}")
    
    # 如果从映射中没有找到参数，则从kernel文件解析
    if not template_params:
        template_params = find_template_params_in_file(kernel_file)
    
    return op_type or op_name, template_params


def validate_tiling_keys(user_keys, available_params):
    """验证用户提供的tiling keys是否与可用参数匹配"""
    if not user_keys:
        return True, "未提供tiling keys，无需验证"
    
    # 解析用户输入的keys
    user_keys_list = [key.strip() for key in user_keys.split(',')]
    
    # 验证所有提供的keys是否在可用参数列表中
    invalid_keys = []
    for key in user_keys_list:
        if key not in available_params:
            invalid_keys.append(key)
    
    if invalid_keys:
        return False, f"无效的tiling key参数: {invalid_keys}，可用参数: {available_params}"
    
    return True, "tiling keys验证通过"


def main():
    if len(sys.argv) < 4:
        print("用法: python parse_tiling_keys.py <op_name> <ops_dir> <mapping_file> [tiling_keys]")
        sys.exit(1)
    
    op_name = sys.argv[1]
    ops_dir = sys.argv[2]
    mapping_file = sys.argv[3]
    
    op_type, available_params = get_available_tiling_keys(op_name, ops_dir, mapping_file)
    
    if not op_type:
        print(f"无法确定算子 {op_name} 的类型")
        sys.exit(1)
    
    print(f"算子名称: {op_name}")
    print(f"算子类型: {op_type}")
    print(f"可用模板参数: {available_params}")
    
    if len(sys.argv) > 4:
        user_keys = sys.argv[4]
        is_valid, message = validate_tiling_keys(user_keys, available_params)
        print(f"验证结果: {message}")
        if not is_valid:
            sys.exit(1)
    
    return 0


if __name__ == "__main__":
    main()