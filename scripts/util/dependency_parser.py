#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import argparse
import logging


KEYS = ['HOSTNAME', 'MODE', 'DIR', 'OPTYPE', 'ACLNNTYPE', 'DEPENDENCIES']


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
                        help='Tmp config path of operators sub build.')

    parser.add_argument('-r',
                        '--reverse',
                        action='store_true',
                        help='Is need reverse dependency.')

    return parser.parse_args()


def find_all_dependency(op, result_dependencies, all_dependencies, src_op):
    if op not in all_dependencies or op in result_dependencies:
        if op == src_op:
            logging.warning('%s has circular dependency problem.', src_op)
        return
    result_dependencies.append(op)
    for sub_op in all_dependencies[op]:
        find_all_dependency(sub_op, result_dependencies, all_dependencies, src_op)


def parse_line(line, all_ops_dependency, all_ops_reverse_dependency):
    last_key = None
    op_type = None
    for value in line.strip().split(';'):
        if value in KEYS:
            last_key = value
            continue
        if last_key == 'OPTYPE':
            op_type = value
            all_ops_dependency[op_type] = []
            all_ops_reverse_dependency[op_type] = []
        if last_key == 'DEPENDENCIES' and op_type in all_ops_dependency:
            all_ops_dependency[op_type].append(value)


def parse_dependency(file_path, ops, is_reverse):
    all_ops_dependency = {}
    all_ops_reverse_dependency = {}
    with open(file_path, 'r', encoding='utf-8') as file:
        for line in file:
            parse_line(line, all_ops_dependency, all_ops_reverse_dependency)
    for main_op in all_ops_dependency:
        if is_reverse:
            break
        dependencies = all_ops_dependency[main_op]
        for sub_op in dependencies:
            if sub_op in all_ops_reverse_dependency:
                all_ops_reverse_dependency[sub_op].append(main_op)
    ops_list = ops.split(';')
    result_ops = []
    all_dependencies = all_ops_reverse_dependency if is_reverse else all_ops_dependency
    for op in ops_list:
        if op not in all_dependencies or op in result_ops:
            continue
        find_all_dependency(op, result_ops, all_dependencies, op)
    print(';'.join(result_ops), end='')


def main():
    args = args_parse()
    parse_dependency(args.path, args.ops, args.reverse)


if __name__ == '__main__':
    main()
