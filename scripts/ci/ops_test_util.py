#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Copyright (c) 2026 Huawei Technologies Co., Ltd.

This program is free software; you can redistribute it and/or modify
it under the terms of the CANN Open Software License Agreement Version 2.0.

You should have received a copy of the License along with this program.
If not, please contact Huawei Technologies Co., Ltd.

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
See the CANN Open Software License Agreement for more details.
"""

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


class PrecisionChecker:
    """精度状态检查器"""
    
    def check(self, result_csv, op_name, testcase_name):
        """检查精度状态
        
        Args:
            result_csv: 结果CSV文件路径
            op_name: 算子名称
            testcase_name: 测试用例名称
        
        Returns:
            int: 0表示全部通过，1表示有失败用例
        """
        if not self._validate_file(result_csv):
            return 1
        
        try:
            with open(result_csv, 'r') as f:
                reader = csv.reader(f)
                headers = next(reader)
                precision_idx = self._find_precision_column(headers)
                
                if precision_idx == -1:
                    logger.warning("precision_status column not found in result csv")
                    return 1
                
                total_cases, passed_cases = self._count_results(reader, precision_idx)
                
                if total_cases - passed_cases > 0:
                    return 1
                return 0
        except Exception as e:
            logger.error(f"Failed to parse result csv: {e}")
            return 1
    
    def _validate_file(self, result_csv):
        """验证文件是否存在
        
        Args:
            result_csv: 结果CSV文件路径
        
        Returns:
            bool: 文件存在返回True
        """
        if not os.path.exists(result_csv):
            logger.warning(f"Result csv file not found: {result_csv}")
            return False
        return True
    
    def _find_precision_column(self, headers):
        """查找precision_status列索引
        
        Args:
            headers: CSV表头列表
        
        Returns:
            int: 列索引，未找到返回-1
        """
        try:
            return headers.index('precision_status')
        except ValueError:
            return -1
    
    def _count_results(self, reader, precision_idx):
        """统计测试结果
        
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


class ResultSummarizer:
    """测试结果汇总器"""
    
    def summarize(self, result_csv, op_name, test_type, summary_file):
        """汇总测试结果
        
        Args:
            result_csv: 结果CSV文件路径
            op_name: 算子名称
            test_type: 测试类型 (kernel/aclnn/e2e)
            summary_file: 汇总CSV文件路径
        """
        if not os.path.exists(result_csv):
            return
        
        self._ensure_summary_file(summary_file)
        self._process_csv(result_csv, op_name, test_type, summary_file)
    
    def _ensure_summary_file(self, summary_file):
        """确保汇总文件存在并写入表头
        
        Args:
            summary_file: 汇总文件路径
        """
        if not os.path.exists(summary_file):
            summary_header = "op_name,testcase_name,test_type,result_csv,status,precision"
            with open(summary_file, 'w') as f:
                f.write(summary_header + '\n')
    
    def _process_csv(self, result_csv, op_name, test_type, summary_file):
        """处理CSV文件并写入汇总
        
        Args:
            result_csv: 结果CSV文件路径
            op_name: 算子名称
            test_type: 测试类型
            summary_file: 汇总文件路径
        """
        try:
            headers, rows = self._read_csv_rows(result_csv)
            if headers is None:
                return
            
            precision_idx, dyn_idx = self._find_column_indices(headers)
            self._write_summary_rows(rows, op_name, test_type, result_csv, 
                                     summary_file, precision_idx, dyn_idx)
        except Exception as e:
            logger.error(f"Failed to process {result_csv}: {e}")
    
    def _read_csv_rows(self, result_csv):
        """读取CSV文件
        
        Args:
            result_csv: CSV文件路径
        
        Returns:
            tuple: (headers, rows) 或 (None, None)
        """
        try:
            with open(result_csv, 'r') as f:
                reader = csv.reader(f)
                headers = next(reader)
                rows = list(reader)
                return headers, rows
        except Exception as e:
            logger.error(f"Failed to read {result_csv}: {e}")
            return None, None
    
    def _find_column_indices(self, headers):
        """查找关键列索引
        
        Args:
            headers: CSV表头列表
        
        Returns:
            tuple: (precision_status索引, dyn_precision索引)
        """
        precision_idx = -1
        dyn_idx = -1
        
        for i, h in enumerate(headers):
            if h == 'precision_status':
                precision_idx = i
            elif h == 'dyn_precision':
                dyn_idx = i
        
        return precision_idx, dyn_idx
    
    def _write_summary_rows(self, rows, op_name, test_type, result_csv,
                            summary_file, precision_idx, dyn_idx):
        """写入汇总行数据
        
        Args:
            rows: 数据行列表
            op_name: 算子名称
            test_type: 测试类型
            result_csv: 结果CSV路径
            summary_file: 汇总文件路径
            precision_idx: precision_status列索引
            dyn_idx: dyn_precision列索引
        """
        with open(summary_file, 'a') as out_f:
            for row in rows:
                if len(row) == 0:
                    continue
                self._write_single_row(out_f, row, op_name, test_type, 
                                       result_csv, precision_idx, dyn_idx)
    
    def _write_single_row(self, out_f, row, op_name, test_type, 
                          result_csv, precision_idx, dyn_idx):
        """写入单行数据
        
        Args:
            out_f: 输出文件对象
            row: 数据行
            op_name: 算子名称
            test_type: 测试类型
            result_csv: 结果CSV路径
            precision_idx: precision_status列索引
            dyn_idx: dyn_precision列索引
        """
        tc_name = row[0]
        status = self._get_status(row, precision_idx)
        precision = self._get_precision(row, dyn_idx)
        
        out_f.write(f"{op_name},{tc_name},{test_type},{result_csv},{status},{precision}\n")
    
    def _get_status(self, row, precision_idx):
        """获取状态值
        
        Args:
            row: 数据行
            precision_idx: precision_status列索引
        
        Returns:
            str: 状态值
        """
        if precision_idx == -1:
            return "PASS"
        if precision_idx >= 0 and len(row) > precision_idx:
            return row[precision_idx]
        return "FAIL"
    
    def _get_precision(self, row, dyn_idx):
        """获取精度值
        
        Args:
            row: 数据行
            dyn_idx: dyn_precision列索引
        
        Returns:
            str: 精度值
        """
        if dyn_idx >= 0 and len(row) > dyn_idx:
            return self._parse_precision(row[dyn_idx])
        return "N/A"
    
    def _parse_precision(self, value):
        """解析精度值
        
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


class SummaryTablePrinter:
    """汇总表格打印器
    """
    
    col_widths = {
        'op': 20,
        'testcase': 70,
        'type': 8,
        'status': 8,
        'precision': 25
    }
    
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
        
        self._print_title_section()
        
        if failed > 0:
            self._print_failed_rows(all_rows)
        
        self._print_summary(total, passed, failed)
    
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
                rows = self._read_summary_file(filepath)
                all_rows.extend(rows)
        return all_rows
    
    def _read_summary_file(self, filepath):
        """读取单个汇总文件
        
        Args:
            filepath: 文件路径
        
        Returns:
            list: 数据行列表
        """
        try:
            with open(filepath, 'r') as f:
                reader = csv.DictReader(f)
                return list(reader)
        except Exception as e:
            logger.error(f"Failed to read {filepath}: {e}")
            return []
    
    def _print_title_section(self):
        """打印标题区域"""
        print('')
        print('=' * 131)
        print('{:^129}'.format('PRECISION TEST RESULTS SUMMARY'))
        print('=' * 131)
    
    def _print_failed_rows(self, all_rows):
        """打印失败的行数据
        
        Args:
            all_rows: 所有数据行列表
        """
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
    
    def _print_header(self):
        """打印表头"""
        self._print_separator()
        header = '| {:^18} | {:^68} | {:^6} | {:^6} | {:^23} |'.format(
            'Op Name', 'Testcase Name', 'Type', 'Status', 'Precision')
        print(header)
        self._print_separator()
    
    def _print_separator(self):
        """打印分隔线"""
        line = '+' + '-' * self.col_widths['op'] + '+' + '-' * self.col_widths['testcase'] + \
               '+' + '-' * self.col_widths['type'] + '+' + '-' * self.col_widths['status'] + \
               '+' + '-' * self.col_widths['precision'] + '+'
        print(line)
    
    def _print_row(self, op, tc, typ, status, precision):
        """打印单行数据
        
        Args:
            op: 算子名称
            tc: 测试用例名称
            typ: 测试类型
            status: 状态
            precision: 精度值
        """
        status_display = '\033[31mFAIL\033[0m'
        
        tc_display = tc if len(tc) <= self.col_widths['testcase'] else tc[:35] + '...' + tc[-32:]
        
        row = '| {:<18} | {:<68} | {:^6} | {:^6} | {:^23} |'.format(
            op, tc_display, typ, status_display, precision or 'N/A')
        print(row)
    
    def _print_summary(self, total, passed, failed):
        """打印汇总统计
        
        Args:
            total: 总数
            passed: 通过数
            failed: 失败数
        """
        self._print_separator()
        pass_rate = (passed / total * 100) if total > 0 else 0.0
        summary_line = '| TOTAL: {:^5} | PASSED: {:^4} | FAILED: {:^4} | PASS RATE: {:.2f}%{} |'.format(
            total, passed, failed, pass_rate, ' ' * 33)
        print(summary_line)
        self._print_separator()


class OpTestUtil:
    """OPS测试工具主类"""
    
    def __init__(self):
        self.precision_checker = PrecisionChecker()
        self.result_summarizer = ResultSummarizer()
        self.table_printer = SummaryTablePrinter()
    
    def check_precision(self, result_csv, op_name, testcase_name):
        """检查精度状态
        
        Args:
            result_csv: 结果CSV文件路径
            op_name: 算子名称
            testcase_name: 测试用例名称
        
        Returns:
            int: 0表示全部通过，1表示有失败用例
        """
        return self.precision_checker.check(result_csv, op_name, testcase_name)
    
    def summarize_results(self, result_csv, op_name, test_type, summary_file):
        """汇总测试结果
        
        Args:
            result_csv: 结果CSV文件路径
            op_name: 算子名称
            test_type: 测试类型 (kernel/aclnn/e2e)
            summary_file: 汇总CSV文件路径
        """
        self.result_summarizer.summarize(result_csv, op_name, test_type, summary_file)
    
    def print_summary_table(self, log_path):
        """打印可视化表格
        
        Args:
            log_path: 日志目录路径
        """
        self.table_printer.print_table(log_path)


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
    
    util = OpTestUtil()
    
    if args.action == 'check_precision':
        ret = util.check_precision(args.result_csv, args.op_name, args.testcase_name)
        sys.exit(ret)
    elif args.action == 'summarize':
        util.summarize_results(args.result_csv, args.op_name, args.test_type, args.summary_file)
    elif args.action == 'print_table':
        util.print_summary_table(args.log_path)


if __name__ == '__main__':
    main()