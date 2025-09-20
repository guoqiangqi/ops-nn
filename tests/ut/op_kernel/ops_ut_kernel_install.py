# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================
"""
ops_ut_kernel_install.py
"""

import sys
import os
import shutil
import argparse

kernel_class_lists = ["activation", "conv", "foreach", "vfusion", "index", "loss", "matmul", "norm", "optim",
                      "pooling", "quant", "rnn", "control"]


class KernelInstall:
    def __init__(self: any, args: any):
        self.src_path = args.src_path
        self.dst_path = args.dst_path

    def copy_kernel_file(self: any, kernel_src_path: str):
        for kernel_name in os.listdir(kernel_src_path):
            kernel_name_path = os.path.join(kernel_src_path, kernel_name)
            if not os.path.isdir(kernel_name_path):
                continue

            kernel_name_path = os.path.join(kernel_name_path, "op_kernel")
            if not os.path.isdir(kernel_name_path):
                continue
                
            kernel_dst_path = os.path.join(self.dst_path, kernel_name)
            if not os.path.exists(kernel_dst_path):
                os.makedirs(kernel_dst_path)

            for kernel_file in os.listdir(kernel_name_path):
                kernel_file_path = os.path.join(kernel_name_path, kernel_file)
                kernel_target_path = os.path.join(kernel_dst_path, kernel_file)
                if os.path.isdir(kernel_file_path):
                    if os.path.exists(kernel_target_path):
                        continue
                    #print("copy directory ", kernel_file_path, " to ", kernel_target_path)
                    shutil.copytree(kernel_file_path, kernel_target_path)
                else:
                    #print("copy file ", kernel_file_path, " to ", kernel_dst_path)
                    shutil.copy(kernel_file_path, kernel_dst_path)

    def install_kernel(self: any, mode="kernel"):
        print("install_kernel src_path:", self.src_path)
        print("install_kernel dst_path:", self.dst_path)

        if self.src_path is None or self.dst_path is None:
            print("Please enter the correct src path and dst path")
            return

        if not os.path.exists(self.src_path):
            print("Src directory not exist, please check input")
            return

        if not os.path.exists(self.dst_path):
            print("Dst directory not exist, create new directory ", self.dst_path)
            os.makedirs(self.dst_path)

        if mode == "common":
            common_src_path = self.src_path + "/common/op_kernel"
            common_dst_path = self.dst_path + "/common/op_kernel"
            #print("copy common directory ", common_src_path, " to ", common_dst_path)
            if os.path.exists(common_dst_path):
                return
            if os.path.exists(common_src_path):
                shutil.copytree(common_src_path, common_dst_path)
        else:
            for kernel_class_name in kernel_class_lists:
                kernel_src_path = os.path.join(self.src_path, kernel_class_name)
                if not os.path.exists(kernel_src_path):
                    print(kernel_src_path, " directory not exist")
                    continue
                self.copy_kernel_file(kernel_src_path)


def args_parse():
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--src-path", nargs="?", help="Op kernel source path.")
    parser.add_argument("-d", "--dst-path", nargs="?", help="Op kernel destination path.")
    return parser.parse_args()

if __name__ == "__main__":
    args = args_parse()
    kernel_install = KernelInstall(args)
    kernel_install.install_kernel("kernel")
    kernel_install.install_kernel("common")