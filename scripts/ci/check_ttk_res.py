# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import pandas as pd
import sys
import os

def convert_float_check(value):
    try:
        float(value)
        return True
    except (ValueError, TypeError):
        return False

class rdv_op_checker:
    def __init__(self, soc_version, op_class, op_type, log_path):
        self.soc_version = soc_version
        self.op_class = op_class
        self.op_type = op_type
        self.log_path = log_path
        self.ttk_relust = dict()
        self.ttk_perf_benchmark = dict()
        self.case_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                      self.op_class, self.op_type, "tests", "st")
        self.case_list = self.__get_case_list()

    #遍历本地原来pre下的csv,加入列表
    def __get_perf_csv(self):
        perf_csv_list = list()
        for root, dirs, files in os.walk(self.perf_benchmark_path):
            # 只遍历perf目录
            if root == self.perf_benchmark_path:
                for csv_name in files:
                    if csv_name.endswith('.csv'):
                        perf_csv_list.append(csv_name)
        return perf_csv_list

    def __get_case_with_csv(self, csv_file):
        df = pd.read_csv(csv_file)
        return df['testcase_name'].tolist()

    def __get_enabled_case_with_csv(self,csv_file):
        df = pd.read_csv(csv_file)
        # 检查是否存在is_enabled列
        if 'is_enabled' in df.columns:
            enabled_df = df[df['is_enabled'] == 1]
            return enabled_df['testcase_name'].tolist()
        else:
            return df['testcase_name'].tolist()

    def __get_case_list(self):
        case_list = list()
        for root, dirs, files in os.walk(self.case_path):
            # 只遍历当前目录
            if root == self.case_path:
                for csv_name in files:
                    if csv_name.endswith('.csv'):
                        case_list.append(csv_name.split(".")[0])
        return case_list

    def __check_log(self):
        result_log = os.path.join(self.log_path, "result.log")
        for testcase_name in self.ttk_relust:
            check_result = "fail"
            precision_res = self.ttk_relust[testcase_name].get("precision_status")
            if precision_res == "PASS":
                check_result = "pass"
            perf_check = self.ttk_relust[testcase_name].get("perf_check")
            if perf_check and perf_check == "FAIL":
                check_result = "fail"
            
            print(f"{testcase_name} {check_result}")

            with open(result_log, "a") as file:
                try:
                    file.write(f"{testcase_name} {check_result}\n")
                finally:
                    file.close()

    def __save_res_csv(self):
        column_names = ["testcase_name", "precision_status", "bin_perf", "cst_perf"]
        ttk_result = list()
        for testcase_name, metrics in self.ttk_relust.items():
            row = {"testcase_name": testcase_name}
            row.update(metrics)
            ttk_result.append(row)
        df_check = pd.DataFrame(ttk_result, columns=column_names)
        df_check.to_csv(os.path.join(self.log_path, f"{self.op_type}_ttk_check_res.csv"))

    def __parse_ttk_csv(self, csv_file):
        df = pd.read_csv(csv_file)
        testcase_names = df['testcase_name'].tolist()
        for index, testcase_name in enumerate(testcase_names):
            precision_status = df.at[index, "precision_status"]
            bin_perf = df.at[index, "bin_perf_us"]
            cst_perf = df.at[index, "cst_perf_us"]
            self.ttk_relust[testcase_name] = {"precision_status": precision_status,
                                               "bin_perf": bin_perf,
                                               "cst_perf": cst_perf}

    def check_result(self):
        if not self.__check():
            return
        found_case_result_flag = False
        for case in self.case_list:
            for dirpath, dirnames, filenames in os.walk(self.log_path):
                if f"{case}_result.csv" in filenames:
                    case_csv = os.path.join(dirpath, f"{case}_result.csv")
                    self.__parse_ttk_csv(case_csv)
                    found_case_result_flag = True
                    
            if not found_case_result_flag:
                self.ttk_relust[case] = {"precision_status": "NO RES CSV",
                                         "bin_perf": "",
                                         "cst_perf": ""}
        self.__check_op_perf_result()
        self.__check_log()
        self.__save_res_csv()


if __name__ == "__main__":
    if not (len(sys.argv) == 4):
        print("[ERROR] input params error, Example: \npython3 check_perf.py {soc_version} {op_type} {log_path}")
    soc_version = sys.argv[1]
    op_type = sys.argv[2]
    log_path = sys.argv[3]
    
    if len(sys.argv) == 4:
       ttk_perf_checker = rdv_op_checker(soc_version, op_type, log_path)
       ttk_perf_checker.check_result()