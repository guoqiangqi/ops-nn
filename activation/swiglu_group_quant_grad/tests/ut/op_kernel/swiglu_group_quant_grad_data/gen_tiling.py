#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# ----------------------------------------------------------------------------

import struct
import os

def generate_tiling_bin(
    totalTokens, dim2H, 
    hasWeight=0, hasYOrigin=0, hasGroupIndex=0, hasClampLimit=0, needSplitH=0,
    clampLimit=0.0, groupNum=0, truncValue=0,
    tileTokens=0, tileH=0, numHTiles=1, totalTiles=1,
    usedCoreNum=1, tokensPerCore=0, coreTokenStart=0,
    coreNumAll=1, ubSize=262144,
    output_dir="."
):
    """
    Generate tiling binary file for swiglu_group_quant_grad kernel test.
    
    TilingData struct fields (all uint32_t except clampLimit which is float):
        coreNumAll, ubSize, totalTokens, dim2H, dimH,
        hasWeight, hasYOrigin, hasGroupIndex, hasClampLimit, needSplitH,
        clampLimit (float),
        groupNum, truncValue,
        tileTokens, tileH, numHTiles, totalTiles,
        usedCoreNum, tokensPerCore, coreTokenStart
    """
    dimH = dim2H // 2
    
    if tileTokens == 0:
        tileTokens = totalTokens
    if tileH == 0:
        tileH = dimH
    if tokensPerCore == 0:
        tokensPerCore = totalTokens
    if truncValue == 0:
        truncValue = totalTokens
    
    numHTiles = 1 if tileH >= dimH else (dimH // tileH + 1 if dimH % tileH != 0 else dimH // tileH)
    totalTiles = numHTiles * (totalTokens // tileTokens + 1 if totalTokens % tileTokens != 0 else totalTokens // tileTokens)
    
    data = struct.pack(
        'IIIIIIIIII f IIIIIIIII',
        coreNumAll,
        ubSize,
        totalTokens,
        dim2H,
        dimH,
        hasWeight,
        hasYOrigin,
        hasGroupIndex,
        hasClampLimit,
        needSplitH,
        clampLimit,
        groupNum,
        truncValue,
        tileTokens,
        tileH,
        numHTiles,
        totalTiles,
        usedCoreNum,
        tokensPerCore,
        coreTokenStart
    )
    
    filepath = os.path.join(output_dir, "tiling.bin")
    with open(filepath, 'wb') as f:
        f.write(data)
    
    print(f"Generated tiling.bin: {len(data)} bytes")
    print(f"  totalTokens={totalTokens}, dim2H={dim2H}, dimH={dimH}")
    print(f"  tileTokens={tileTokens}, tileH={tileH}, numHTiles={numHTiles}")
    print(f"  hasWeight={hasWeight}, hasClampLimit={hasClampLimit}, clampLimit={clampLimit}")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 3:
        print("Usage: python gen_tiling.py <totalTokens> <dim2H> [hasWeight] [hasClampLimit] [clampLimit]")
        sys.exit(1)
    
    totalTokens = int(sys.argv[1])
    dim2H = int(sys.argv[2])
    hasWeight = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    hasClampLimit = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    clampLimit = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
    
    generate_tiling_bin(totalTokens, dim2H, 
                        hasWeight=hasWeight, hasClampLimit=hasClampLimit, clampLimit=clampLimit)