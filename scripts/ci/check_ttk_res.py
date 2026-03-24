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
import glob
from typing import Dict, List

SOC_SPECIFIC_CASE_DIR = {
    "ascend910b": "arch22",
    "ascend950": "arch35",
}


class RdvOpChecker:
    def __init__(self, soc_version: str, op_class: str, op_name: str, log_path: str):
        self.soc_version = soc_version
        self.op_class = op_class
        self.op_name = op_name
        self.log_path = log_path
        self.ttk_result: Dict[str, Dict] = {}
        self.case_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                      op_class, op_name, "tests", "st")
        if self._check():
            self.case_list = self._get_case_list()

    def _check(self) -> bool:
        if not os.path.exists(self.case_path):
            print(f"Case path does not exist: {self.case_path}")
            return False
        return True

    def _get_case_list(self) -> List[str]:
        case_list = []
        soc_specific_case_path = os.path.join(self.case_path, SOC_SPECIFIC_CASE_DIR.get(self.soc_version, "default"))
        
        for path in [self.case_path, soc_specific_case_path]:
            if os.path.exists(path):
                csv_files = glob.glob(os.path.join(path, "*.csv"))
                case_list.extend([os.path.basename(f).split(".")[0] for f in csv_files])
        
        return case_list

    def _check_log(self) -> None:
        result_log = os.path.join(self.log_path, "result.log")
        all_passed = True
        
        for testcase_name, metrics in self.ttk_result.items():
            check_result = "pass" if metrics.get("precision_status") == "PASS" else "fail"
            all_passed = all_passed and (check_result == "pass")
            
            print(f"{testcase_name} {check_result}")
            with open(result_log, "a") as f:
                f.write(f"{testcase_name} {check_result}\n")
        
        print("ttk check success" if all_passed else "ttk check failed")


    def _save_res_csv(self) -> None:
        column_names = ["testcase_name", "precision_status", "bin_perf", "cst_perf"]
        ttk_result = []
        for testcase_name, metrics in self.ttk_result.items():
            row = {"testcase_name": testcase_name}
            row.update(metrics)
            ttk_result.append(row)
        df_check = pd.DataFrame(ttk_result, columns=column_names)
        df_check.to_csv(os.path.join(self.log_path, f"{self.op_name}_ttk_check_res.csv"), index=False)

    def _parse_ttk_csv(self, csv_file: str) -> None:
        df = pd.read_csv(csv_file)
        for _, row in df.iterrows():
            self.ttk_result[str(row['testcase_name'])] = {
                "precision_status": str(row["precision_status"]),
                "bin_perf": str(row["bin_perf_us"]),
                "cst_perf": str(row["cst_perf_us"])
            }

    def check_result(self) -> None:
        if not self._check():
            return
        
        for case in self.case_list:
            case_csv = glob.glob(os.path.join(self.log_path, "**", f"{case}_result.csv"), recursive=True)
            if case_csv:
                self._parse_ttk_csv(case_csv[0])
            else:
                self.ttk_result[case] = {
                    "precision_status": "NO RES CSV",
                    "bin_perf": "",
                    "cst_perf": ""
                }
        
        self._check_log()
        self._save_res_csv()


if __name__ == "__main__":
    if len(sys.argv) != 5:
        print("[ERROR] input params error, Example: \npython3 check_perf.py {soc_version} {op_type} {op_name} {log_path}")
        sys.exit(1)
    
    soc_version = sys.argv[1]
    op_type = sys.argv[2]
    op_name = sys.argv[3]
    log_path = sys.argv[4]
    
    ttk_perf_checker = RdvOpChecker(soc_version, op_type, op_name, log_path)
    ttk_perf_checker.check_result()