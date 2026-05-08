#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import argparse
import csv
import logging
import os
import re
import sys

logging.basicConfig(
    level=logging.INFO,
    format='[%(levelname)s] %(message)s',
    stream=sys.stderr
)
logger = logging.getLogger(__name__)


def parse_precision(value):
    """解析精度值：如果能提取百分数则格式化，否则保留原值
    
    Args:
        value: 精度值字符串
    
    Returns:
        str: 格式化后的精度值
    """
    if not value:
        return 'N/A'
    match = re.search(r'([\d.]+)%', str(value))
    if match:
        return f"{float(match.group(1)):.2f}%"
    return str(value)[:30]


def _count_precision_results(reader, precision_idx):
    """统计精度测试结果
    
    Args:
        reader: CSV reader对象
        precision_idx: precision_status列索引
    
    Returns:
        tuple: (总数, 通过数)
    """
    total_cases = 0
    passed_cases = 0
    
    for row in reader:
        if len(row) <= precision_idx:
            continue
        total_cases += 1
        if row[precision_idx] == "PASS":
            passed_cases += 1
    
    return total_cases, passed_cases


def check_precision_status(result_csv, op_name, testcase_name):
    """检查精度状态
    
    Args:
        result_csv: 结果CSV文件路径
        op_name: 算子名称
        testcase_name: 测试用例名称
    
    Returns:
        int: 0表示全部通过，1表示有失败用例
    """
    if not os.path.exists(result_csv):
        logger.warning(f"Result csv file not found: {result_csv}")
        return 1
    
    try:
        with open(result_csv, 'r') as f:
            reader = csv.reader(f)
            headers = next(reader)
            
            if 'precision_status' not in headers:
                logger.warning("precision_status column not found in result csv")
                return 1
            
            precision_idx = headers.index('precision_status')
            total_cases, passed_cases = _count_precision_results(reader, precision_idx)
            
            if total_cases - passed_cases > 0:
                return 1
            return 0
    except Exception as e:
        logger.error(f"Failed to parse result csv: {e}")
        return 1


def _find_column_indices(headers):
    """查找关键列索引
    
    Args:
        headers: CSV表头列表
    
    Returns:
        dict: 包含precision_status和dyn_precision的索引
    """
    indices = {'precision_status': -1, 'dyn_precision': -1}
    for i, h in enumerate(headers):
        if h == 'precision_status':
            indices['precision_status'] = i
        elif h == 'dyn_precision':
            indices['dyn_precision'] = i
    return indices


def _write_summary_row(out_f, row, op_name, test_type, result_csv, indices):
    """写入单行汇总结果
    
    Args:
        out_f: 输出文件对象
        row: CSV行数据
        op_name: 算子名称
        test_type: 测试类型
        result_csv: 结果文件路径
        indices: 列索引字典
    """
    if len(row) == 0:
        return
    
    tc_name = row[0]
    status = "PASS" if indices['precision_status'] == -1 else "FAIL"
    precision = "N/A"
    
    if indices['precision_status'] >= 0 and len(row) > indices['precision_status']:
        status = row[indices['precision_status']]
    
    if indices['dyn_precision'] >= 0 and len(row) > indices['dyn_precision']:
        precision = parse_precision(row[indices['dyn_precision']])
    
    out_f.write(f"{op_name},{tc_name},{test_type},{result_csv},{status},{precision}\n")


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
            indices = _find_column_indices(headers)
            
            with open(summary_file, 'a') as out_f:
                for row in reader:
                    _write_summary_row(out_f, row, op_name, test_type, result_csv, indices)
    except Exception as e:
        logger.error(f"Failed to process {result_csv}: {e}")


class SummaryTablePrinter:
    """汇总表格打印器"""
    
    COL_WIDTHS = {
        'op': 20,
        'testcase': 70,
        'type': 8,
        'status': 8,
        'precision': 25
    }
    
    def __init__(self):
        pass
    
    def _print_separator(self):
        """打印分隔线"""
        line = '+' + '-' * self.COL_WIDTHS['op'] + '+' + '-' * self.COL_WIDTHS['testcase'] + \
               '+' + '-' * self.COL_WIDTHS['type'] + '+' + '-' * self.COL_WIDTHS['status'] + \
               '+' + '-' * self.COL_WIDTHS['precision'] + '+'
        print(line)
    
    def _print_header(self):
        """打印表头"""
        self._print_separator()
        header = '| {:^18} | {:^68} | {:^6} | {:^6} | {:^23} |'.format(
            'Op Name', 'Testcase Name', 'Type', 'Status', 'Precision')
        print(header)
        self._print_separator()
    
    def _print_row(self, op, tc, typ, status, precision):
        """打印单行数据"""
        status_display = '\033[31mFAIL\033[0m'
        
        tc_display = tc if len(tc) <= self.COL_WIDTHS['testcase'] else tc[:35] + '...' + tc[-32:]
        
        row = '| {:<18} | {:<68} | {:^6} | {:^6} | {:^23} |'.format(
            op, tc_display, typ, status_display, precision or 'N/A')
        print(row)
    
    def _print_summary(self, total, passed, failed):
        """打印汇总统计"""
        self._print_separator()
        pass_rate = (passed / total * 100) if total > 0 else 0.0
        summary_line = '| TOTAL: {:^5} | PASSED: {:^4} | FAILED: {:^4} | PASS RATE: {:.2f}%{} |'.format(
            total, passed, failed, pass_rate, ' ' * 33)
        print(summary_line)
        self._print_separator()
    
    def _load_summary_data(self, log_path, summary_files):
        """加载汇总数据
        
        Args:
            log_path: 日志目录路径
            summary_files: 汇总文件列表
        
        Returns:
            list: 所有数据行
        """
        all_rows = []
        for sf in summary_files:
            filepath = os.path.join(log_path, sf)
            if os.path.exists(filepath):
                with open(filepath, 'r') as f:
                    reader = csv.DictReader(f)
                    all_rows.extend(reader)
        return all_rows
    
    def print_table(self, log_path):
        """打印可视化表格
        
        Args:
            log_path: 日志目录路径
        """
        summary_files = ["kernel_summary.csv", "aclnn_summary.csv", "e2e_summary.csv"]
        
        all_rows = self._load_summary_data(log_path, summary_files)
        
        if not all_rows:
            logger.warning("No summary data found")
            return
        
        total = len(all_rows)
        passed = sum(1 for r in all_rows if r.get('status', '').upper() == 'PASS')
        failed = total - passed
        
        print()
        print('=' * 131)
        print('{:^129}'.format('PRECISION TEST RESULTS SUMMARY'))
        print('=' * 131)
        
        if failed > 0:
            self._print_header()
            
            failed_rows = [r for r in all_rows if r.get('status', '').upper() != 'PASS']
            for row in failed_rows:
                self._print_row(
                    row.get('op_name', ''),
                    row.get('testcase_name', ''),
                    row.get('test_type', ''),
                    row.get('status', ''),
                    row.get('precision', '')
                )
        
        self._print_summary(total, passed, failed)


def print_summary_table(log_path):
    """打印可视化表格（封装函数）
    
    Args:
        log_path: 日志目录路径
    """
    printer = SummaryTablePrinter()
    printer.print_table(log_path)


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