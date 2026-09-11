#!/bin/bash

# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------s.

set -e

KIRIN_CANN_TEST_URL="https://gitcode.com/funna2000/kirin_cann_test.git"
KIRIN_CANN_TEST_DIR="kirin_cann_test"
# 完整性校验文件：目录存在但缺少该文件视为下载损坏
KIRIN_CANN_TEST_ENTRY="harmony-infer-chs/rdv_kirin9030_gitcode.sh"

# 克隆 kirin_cann_test 仓库到 KIRIN_CANN_TEST_DIR
clone_kirin_cann_test() {
    echo "Downloading kirin_cann_test..."
    git clone "${KIRIN_CANN_TEST_URL}" "${KIRIN_CANN_TEST_DIR}" || {
        echo "ERROR: Failed to clone kirin_cann_test"
        exit 1
    }
    echo "kirin_cann_test downloaded successfully"
}

# 确保 kirin_cann_test 可用：目录缺失/损坏时下载，已存在则跳过
download_kirin_cann_test() {
    if [[ ! -d "${KIRIN_CANN_TEST_DIR}" ]]; then
        clone_kirin_cann_test
    elif [[ ! -f "${KIRIN_CANN_TEST_DIR}/${KIRIN_CANN_TEST_ENTRY}" ]]; then
        echo "WARNING: kirin_cann_test directory exists but appears corrupted, re-downloading..."
        rm -rf "${KIRIN_CANN_TEST_DIR}"
        clone_kirin_cann_test
    else
        echo "kirin_cann_test already exists, skipping download"
    fi
}

echo "#########################打印SN号#########################"
hdc list targets
echo "#########################下载kirin_cann_test代码仓#########################"
download_kirin_cann_test
cd "${KIRIN_CANN_TEST_DIR}/harmony-infer-chs"
cp ../entry-default-signed.hap ./
bash rdv_kirin9030_gitcode.sh $(hdc list targets) nn.json Kirin9030 ${repo_name} ${MERGE_ID} ${obs_path}
echo "#########################查看用例执行结果#########################"
cat result.txt
echo "#########################打印SN号#########################"
hdc list targets
echo "#########################清空工作目录#########################"
rm -rf ../../../ops-*
