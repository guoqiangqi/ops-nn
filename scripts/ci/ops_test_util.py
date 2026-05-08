#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import argparse
import csv
import os
import sys
import re


def parse_precision(value):
    """解析精度值：如果能提取百分数则格式化，否则保留原值"""
    if not value:
        return 'N/A'
    match = re.search(r'([\d.]+)%', str(value))
    if match:
        return f"{float(match.group(1)):.2f}%"
    return str(value)[:30]


def check_precision_status(result_csv, op_name, testcase_name):
    """检查精度状态
    
    Args:
        result_csv: 结果CSV文件路径
        op_name: 算子名称
        testcase_name: 测试用例名称
    
    Returns:
        0: 全部通过
        1: 有失败用例
    """
    if not os.path.exists(result_csv):
        print(f"[WARNING] Result csv file not found: {result_csv}")
        return 1
    
    try:
        with open(result_csv, 'r') as f:
            reader = csv.reader(f)
            headers = next(reader)
            try:
                precision_idx = headers.index('precision_status')
            except ValueError:
                print("[WARNING] precision_status column not found in result csv")
                return 1
            
            total_cases = 0
            passed_cases = 0
            
            for row in reader:
                if len(row) <= precision_idx:
                    continue
                status = row[precision_idx]
                total_cases += 1
                
                if status == "PASS":
                    passed_cases += 1
            
            failed_cases = total_cases - passed_cases
            if failed_cases > 0:
                return 1
            
            return 0
    except Exception as e:
        print(f"[ERROR] Failed to parse result csv: {e}")
        return 1


def summarize_op_results(result_csv, op_name, test_type, summary_file):
    """汇总测试结果
    
    Args:
        result_csv: 结果CSV文件路径
        op_name: 算子名称
        test_type: 测试类型 (kernel/aclnn/e2e)
        summary_file: 汇总CSV文件路径
    """
    if not os.path.exists(result_csv):
        return
    
    summary_header = "op_name,testcase_name,test_type,result_csv,status,precision"
    
    if not os.path.exists(summary_file):
        with open(summary_file, 'w') as f:
            f.write(summary_header + '\n')
    
    try:
        with open(result_csv, 'r') as f:
            reader = csv.reader(f)
            headers = next(reader)
            
            precision_status_idx = -1
            dyn_precision_idx = -1
            
            for i, h in enumerate(headers):
                if h == 'precision_status':
                    precision_status_idx = i
                elif h == 'dyn_precision':
                    dyn_precision_idx = i
            
            with open(summary_file, 'a') as out_f:
                for row in reader:
                    if len(row) == 0:
                        continue
                    tc_name = row[0]
                    status = "FAIL"
                    precision = "N/A"
                    
                    if precision_status_idx >= 0 and len(row) > precision_status_idx:
                        status = row[precision_status_idx]
                    elif precision_status_idx == -1:
                        status = "PASS"
                    
                    if dyn_precision_idx >= 0 and len(row) > dyn_precision_idx:
                        precision = parse_precision(row[dyn_precision_idx])
                    
                    out_f.write(f"{op_name},{tc_name},{test_type},{result_csv},{status},{precision}\n")
    except Exception as e:
        print(f"[ERROR] Failed to process {result_csv}: {e}")


def print_summary_table(log_path):
    """打印可视化表格
    
    Args:
        log_path: 日志目录路径
    """
    summary_files = ["kernel_summary.csv", "aclnn_summary.csv", "e2e_summary.csv"]
    
    COL_WIDTHS = {
        'op': 20,
        'testcase': 70,
        'type': 8,
        'status': 8,
        'precision': 25
    }
    
    def print_separator():
        line = '+' + '-' * COL_WIDTHS['op'] + '+' + '-' * COL_WIDTHS['testcase'] + \
               '+' + '-' * COL_WIDTHS['type'] + '+' + '-' * COL_WIDTHS['status'] + \
               '+' + '-' * COL_WIDTHS['precision'] + '+'
        print(line)
    
    def print_header():
        print_separator()
        header = '| {:^18} | {:^68} | {:^6} | {:^6} | {:^23} |'.format(
            'Op Name', 'Testcase Name', 'Type', 'Status', 'Precision')
        print(header)
        print_separator()
    
    def print_row(op, tc, typ, status, precision):
        status_display = '\033[31mFAIL\033[0m'
        
        tc_display = tc if len(tc) <= COL_WIDTHS['testcase'] else tc[:35] + '...' + tc[-32:]
        
        row = '| {:<18} | {:<68} | {:^6} | {:^6} | {:^23} |'.format(
            op, tc_display, typ, status_display, precision or 'N/A')
        print(row)
    
    def print_summary(total, passed, failed):
        print_separator()
        pass_rate = (passed / total * 100) if total > 0 else 0.0
        summary_line = '| TOTAL: {:^5} | PASSED: {:^4} | FAILED: {:^4} | PASS RATE: {:.2f}%{} |'.format(
            total, passed, failed, pass_rate, ' ' * 33)
        print(summary_line)
        print_separator()
    
    all_rows = []
    for sf in summary_files:
        filepath = os.path.join(log_path, sf)
        if os.path.exists(filepath):
            with open(filepath, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    all_rows.append(row)
    
    if not all_rows:
        print("[WARNING] No summary data found")
        return
    
    total = len(all_rows)
    passed = sum(1 for r in all_rows if r.get('status', '').upper() == 'PASS')
    failed = total - passed
    
    print()
    print('=' * 131)
    print('{:^129}'.format('PRECISION TEST RESULTS SUMMARY'))
    print('=' * 131)
    
    if failed > 0:
        print_header()
        
        failed_rows = [r for r in all_rows if r.get('status', '').upper() != 'PASS']
        for row in failed_rows:
            print_row(
                row.get('op_name', ''),
                row.get('testcase_name', ''),
                row.get('test_type', ''),
                row.get('status', ''),
                row.get('precision', '')
            )
    
    print_summary(total, passed, failed)


def main():
    parser = argparse.ArgumentParser(description='OPS Test Utilities')
    parser.add_argument('--action', required=True,
                        choices=['check_precision', 'summarize', 'print_table'],
                        help='Action to perform')
    parser.add_argument('--result_csv', help='Result CSV file path')
    parser.add_argument('--op_name', help='Operator name')
    parser.add_argument('--testcase_name', help='Testcase name')
    parser.add_argument('--test_type', help='Test type (kernel/aclnn/e2e)')
    parser.add_argument('--summary_file', help='Summary CSV file path')
    parser.add_argument('--log_path', help='Log directory path')
    
    args = parser.parse_args()
    
    if args.action == 'check_precision':
        ret = check_precision_status(args.result_csv, args.op_name, args.testcase_name)
        sys.exit(ret)
    elif args.action == 'summarize':
        summarize_op_results(args.result_csv, args.op_name, args.test_type, args.summary_file)
    elif args.action == 'print_table':
        print_summary_table(args.log_path)


if __name__ == '__main__':
    main()