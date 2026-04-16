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

import os
import sys
import argparse
import logging
import subprocess


KEYS = ['OP_CATEGORY', 'OP_NAME', 'HOSTNAME', 'MODE', 'DIR', 'OPTYPE', 'ACLNNTYPE', 'DEPENDENCIES']
OP_CATEGORY_SET = {''}
logger = logging.getLogger()
logging.basicConfig(level=logging.INFO, stream=sys.stdout)


def args_parse():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ops',
                        nargs='?',
                        required=True,
                        help='Operators that need to find dependency.')

    parser.add_argument('-p',
                        '--path',
                        nargs='?',
                        required=True,
                        help='Build path.')

    return parser.parse_args()


def set_dict_value(dict_value, key, value):
    if key not in dict_value:
        dict_value[key] = []
    dict_value[key].append(value)


class OpDependenciesParser:
    def __init__(self, build_path):
        self.all_ops_dependency = {}
        self.all_ops_reverse_dependency = {}
        self.all_ops = ["add_example", "add_example_aicpu"]
        self.all_category_ops = {}
        self.parse_dependency(build_path)
        self.scan_pe_ops_from_experimental(build_path)
        pass

    def find_all_dependency(self, op, result_dependencies, all_dependencies, src_op):
        if op not in self.all_ops:
            logging.error('%s is not exists, please check.', op)
            raise RuntimeError(f"{op} is not exists, please check.")
        if op in result_dependencies:
            return
        result_dependencies.append(op)
        for sub_op in all_dependencies.get(op, []):
            self.find_all_dependency(sub_op, result_dependencies, all_dependencies, src_op)


    def parse_line(self, line):
        last_key = None
        op_type = None
        op_category = None
        common_name = None
        for value in line.strip().split(';'):
            if value in KEYS:
                last_key = value
                continue
            if last_key == 'OP_CATEGORY':
                op_category = value
                common_name = op_category + '.common'
            if last_key == 'OP_NAME':
                op_type = value
                if op_type == 'common':
                    op_type = common_name
                set_dict_value(self.all_category_ops, op_category, op_type)
                self.all_ops.append(op_type)
            if last_key == 'DEPENDENCIES':
                set_dict_value(self.all_ops_dependency, op_type, value)
                set_dict_value(self.all_ops_reverse_dependency, value, op_type)


    def parse_dependency(self, build_path):
        build_path = os.path.abspath(build_path)
        file_path = os.path.join(build_path, 'tmp', 'ops_config.txt')
        if not os.path.exists(file_path):
            logging.error('%s config file is not exists.', file_path)
            raise RuntimeError(f"{file_path} config file is not exists.")
        with open(file_path, 'r', encoding='utf-8') as file:
            for line in file:
                self.parse_line(line)
        for (op_category, ops) in self.all_category_ops.items():
            common_name = op_category + '.common'
            self.all_ops.append(common_name)
            if common_name in ops:
                self.all_ops_reverse_dependency[common_name] = []
                self.all_ops_reverse_dependency[common_name].extend(ops)
                for op in ops:
                    set_dict_value(self.all_ops_dependency, op, common_name)


    def scan_pe_ops_from_experimental(self, build_path):
        import re
        experimental_path = os.path.join(os.path.abspath(build_path), '../experimental')
        if not os.path.exists(experimental_path):
            logging.warning('experimental directory not found: %s', experimental_path)
            return

        add_sources_pattern = re.compile(r'add_sources\s*\([^)]*\)')
        comment_pattern = re.compile(r'#[^\n]*')

        for op_class in os.listdir(experimental_path):
            op_class_path = os.path.join(experimental_path, op_class)
            if not os.path.isdir(op_class_path):
                continue
            for op_name in os.listdir(op_class_path):
                op_name_path = os.path.join(op_class_path, op_name)
                if not os.path.isdir(op_name_path):
                    continue
                cmake_file = os.path.join(op_name_path, 'CMakeLists.txt')
                if not os.path.exists(cmake_file):
                    continue
                try:
                    with open(cmake_file, 'r', encoding='utf-8') as f:
                        content = f.read()
                        content_no_comment = comment_pattern.sub('', content)
                        if add_sources_pattern.search(content_no_comment):
                            set_dict_value(self.all_category_ops, op_class, op_name)
                            if op_name not in self.all_ops:
                                self.all_ops.append(op_name)
                except (IOError, UnicodeDecodeError) as e:
                    logging.warning('Failed to read CMakeLists.txt: %s, error: %s', cmake_file, e)
                    continue


    def get_dependencies_by_ops(self, ops):
        result_ops = []
        reverse_ops = []
        for op in ops:
            if op not in reverse_ops:
                self.find_all_dependency(op, reverse_ops, self.all_ops_reverse_dependency, op)
            if op not in result_ops:
                self.find_all_dependency(op, result_ops, self.all_ops_dependency, op)
        return (result_ops, reverse_ops)


    def get_category_list(self):
        return self.all_category_ops.keys()


def find_category(ops_list, all_category_ops):
    result = []
    for value in ops_list.split(';'):
        keys = [key for key, val in all_category_ops.items() if value in val]
        if keys:
            result.append(keys[0])
    return result


def main():
    args = args_parse()
    parser = OpDependenciesParser(args.path)
    (op_dependencies, reverse_op_dependencies) = parser.get_dependencies_by_ops(args.ops.split(';'))
    op_dependencies = ';'.join(op_dependencies)
    reverse_op_dependencies = ';'.join(reverse_op_dependencies)
    category_set = set(find_category(op_dependencies, parser.all_category_ops))
    enable_asc_build = 'FALSE'
    if category_set == OP_CATEGORY_SET:
        enable_asc_build = 'TRUE'
    
    logging.info('op_dependencies:%s, reverse_op_dependencies:%s', op_dependencies, reverse_op_dependencies)
    subprocess.run(['cmake', 
                    '-DASCEND_COMPILE_OPS=' + op_dependencies, 
                    '-DENABLE_ASC_BUILD=' + enable_asc_build, '..'], 
                    cwd=args.path)


if __name__ == '__main__':
    main()
