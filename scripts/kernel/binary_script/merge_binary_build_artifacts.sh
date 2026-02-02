#!/bin/bash
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

set -e

function MergeOpsInfo()
{
    local srcOpsInfoDir=$SRC_TBE_DIR/config
    local dstOpsInfoDir=$DST_TBE_DIR/config

    for socVersion in $(ls -1 $srcOpsInfoDir); do
        if [ ! -d $srcOpsInfoDir/$socVersion ]; then
            continue
        fi

        local srcSocOpsInfo=$srcOpsInfoDir/$socVersion/aic-${socVersion}-ops-info.json
        local dstSocOpsInfo=$dstOpsInfoDir/$socVersion/aic-${socVersion}-ops-info-nn.json
        if [ ! -d $dstOpsInfoDir/$socVersion ]; then
            mkdir -p $dstOpsInfoDir/$socVersion
            cp $srcSocOpsInfo $dstSocOpsInfo
            continue
        fi

        # TODO: merge，也许不需要合并，已经切到asc的算子信息库在老流程下还能生成
        # python3 $TOP_DIR/scripts/kernel/binary_script/merge_ops_config_json.py
    done
}

function MergeOpsImpl()
{
    local srcOpsImplDir=$SRC_TBE_DIR/custom_nn_impl/dynamic
    local dstOpsImplDir=$DST_TBE_DIR/impl/ops_nn/dynamic
    mkdir -p $dstOpsImplDir
    cp -f $srcOpsImplDir/*.py $dstOpsImplDir/
}

function MergeKernel()
{
    # TODO: 考虑jit不编kernel的场景
    local srcKernelDir=$SRC_TBE_DIR/kernel
    local dstKernelDir=$DST_TBE_DIR/kernel

    if [ ! -d $srcKernelDir ]; then
        return
    fi

    for socVersion in $(ls -1 $srcKernelDir | grep -v config); do
        if [ ! -d $srcKernelDir/$socVersion ]; then
            continue
        fi

        if [ ! -d $dstKernelDir/$socVersion/ops_nn ]; then
            mkdir -p $dstKernelDir/$socVersion/ops_nn
            cp -r $srcKernelDir/$socVersion/* $dstKernelDir/$socVersion/ops_nn/
            continue
        fi

        for opName in $(ls -1 $srcKernelDir/$socVersion); do
            if [ ! -d $srcKernelDir/$socVersion/$opName ]; then
                continue
            fi

            rm -fr $dstKernelDir/$socVersion/ops_nn/$opName
            cp -r $srcKernelDir/$socVersion/$opName $dstKernelDir/$socVersion/ops_nn/
        done
    done
}

function MergeKernelConfig()
{
    # TODO: 考虑jit不编kernel的场景
    local srcKernelConfigDir=$SRC_TBE_DIR/kernel/config
    local dstKernelConfigDir=$DST_TBE_DIR/kernel/config

    if [ ! -d $srcKernelConfigDir ]; then
        return
    fi

    for socVersion in $(ls -1 $srcKernelConfigDir); do
        if [ ! -d $srcKernelConfigDir/$socVersion ]; then
            continue
        fi

        if [ ! -d $dstKernelConfigDir/$socVersion/ops_nn ]; then
            mkdir -p $dstKernelConfigDir/$socVersion/ops_nn
            cp -r $srcKernelConfigDir/$socVersion/* $dstKernelConfigDir/$socVersion/ops_nn/
            continue
        fi

        if [ ! -f $dstKernelConfigDir/$socVersion/ops_nn/binary_info_config.json ]; then
           cp $srcKernelConfigDir/$socVersion/*.json $dstKernelConfigDir/$socVersion/ops_nn/
           continue
        fi

        # TODO: merge binary_info_config.json 待确认正确性
        local baseCfg=$dstKernelConfigDir/$socVersion/ops_nn/binary_info_config.json
        local updateCfg=$srcKernelConfigDir/$socVersion/binary_info_config.json
        local outputCfg=$srcKernelConfigDir/$socVersion/binary_info_config_new.json
        local mergeScript=$TOP_DIR/scripts/package/common/py/merge_binary_info_config.py
        python3 $mergeScript --base-file=$baseCfg --update-file=$updateCfg --output-file=$outputCfg
        mv $outputCfg $updateCfg
        cp $srcKernelConfigDir/$socVersion/*.json $dstKernelConfigDir/$socVersion/ops_nn/
    done
}

main() {
    echo "[INFO]excute file: $0"
    local workdir=$(
        cd $(dirname $0)
        pwd
    )
    TOP_DIR=$(readlink -f ${workdir}/../../..)

    local srcBaseDir=$1
    local dstBaseDir=$2
    SRC_TBE_DIR=$srcBaseDir/packages/vendors/custom_nn/op_impl/ai_core/tbe
    DST_TBE_DIR=$dstBaseDir/opp/built-in/op_impl/ai_core/tbe
    if [ ! -d $SRC_TBE_DIR ]; then
        echo "[INFO]no need to merge binary build artifacts."
        return 0
    fi

    MergeOpsInfo
    if [ $? -ne 0 ]; then
        echo "[ERROR] merge ops info failed."
        return 1
    fi

    MergeOpsImpl
    if [ $? -ne 0 ]; then
        echo "[ERROR] merge ops impl failed."
        return 1
    fi

    MergeKernel
    if [ $? -ne 0 ]; then
        echo "[ERROR] merge kernel failed."
        return 1
    fi

    MergeKernelConfig
    if [ $? -ne 0 ]; then
        echo "[ERROR] merge kernel config failed."
        return 1
    fi

    echo "[INFO]merge binary build artifacts success."
}

set -o pipefail
main "$@" | gawk '{print strftime("[%Y-%m-%d %H:%M:%S]"), $0}'
