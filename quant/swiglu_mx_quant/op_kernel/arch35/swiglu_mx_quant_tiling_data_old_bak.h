/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file swiglu_mx_quant_tiling_data.h
 * \brief swiglu_mx_quant_tiling_data.h
 */

#ifndef _SWIGLU_MX_QUANT_TILING_DATA_H_
#define _SWIGLU_MX_QUANT_TILING_DATA_H_

struct SwigluMxQuantTilingData {
    int64_t realCoreNum; // 运行的总核数
    int64_t swigluMode; // swigluMode 0 是左右激活， 1是奇偶激活
    int64_t activateLeft; // 0 表示false，右半部分激活， 1表示true，左半部分激活
    int64_t scaleAlg; // 0表示ocp算法 目前只做0
    int64_t dim0Size; // 和轴后0维度大小  和轴后的shape是 M,2N,  dim0Size_ = M
    int64_t dim1Size; // 和轴后1维度大小 dim1Size_ = 2N
    int64_t dim1HalfSize; // 和轴后1维一半的大小，也就是swiglu输出dim1的大小 dim1HalfSize_ = N 是否需要这个tilingdata ???
    int64_t factorDim0Size; // 和轴后0维基本块大小 基本块大小是按照1* 256个数来的
    int64_t factorDim1Size; // 和轴后1维基本块大小  注意基本块是按照N计算的，不是2N， 也就是可以放多少个256个数
    int64_t isPad_; // 1维是否需要补pad，也就是是否32个数对齐 是否需要这个tilingdata ??
    int64_t isFullLoad; // 1维是否可以全载  是否需要这个tilingdata ??
    int64_t blockFactor; // 对dim0分核，每个核处理多少行， 例如行数172，核数realCoreNum_=64，blockFactor_ = 172/ 64
    int64_t tailBlock; // 取余的结果，例如核数64， 行数是172，那么blockFactor = 172/ 64 =2， 前44行每个核处理3行，后面20个核每个核处理2行
    int64_t loopTimesBDim0; // 前面的核0维循环次数，也就是tailBlock_个核循环次数
    int64_t tailBDim0; // 前面的核0维循环尾块大小，也就是tailBlock_个核循环最后一次处理多少行
    int64_t loopTimesTDim0; // 后面的核0维循环次数，也就是大于tailBlock_的核循环次数
    int64_t tailTDim0; //后面的核0维循环尾块，也就是大于tailBlock_的核循环最后一次处理多少数
    int64_t loopTimesDim1; // 1维循环次数
    int64_t tailDim1; // 1维最后一次循环的尾块大小，肯定小于256 注意这个也是swiglu后的一般的个数
    int64_t groupIndexNum; // groupIndex 的shape
    int64_t roundMode; // roundMode属性结果 roundMode 0== rint  1 == round  2 == floor
    float clampLimt; //swiglu 上限值
    float gluBias; // 变体glu的bias
    float gluAlpha; //变体glu的alpha
    float maxDtypeValue;
    /*
    int64_t realCoreNum; //usedCoreNum // 运行的总核数
    int64_t swigluMode; // swigluMode 0 是左右激活， 1是奇偶激活
    int64_t activateLeft; // 0 表示false，右半部分激活， 1表示true，左半部分激活
    int64_t scaleAlg; //scaleAlg // 0表示ocp算法 目前只做0
    int64_t dim0Size; //inputDimY// 和轴后0维度大小  和轴后的shape是 M,2N,  dim0Size_ = M
    int64_t dim1Size; //inputDimX// 和轴后1维度大小 dim1Size_ = 2N
    int64_t dim1HalfSize; //outputDimX // 和轴后1维一半的大小，也就是swiglu输出dim1的大小 dim1HalfSize_ = N 是否需要这个tilingdata ???
    int64_t factorDim0Size; //maxBasicNumUbDimY // 和轴后0维基本块大小 基本块大小是按照1* 256个数来的
    int64_t factorDim1Size; //maxBasicNumUbDimX // 和轴后1维基本块大小  注意基本块是按照N计算的，不是2N， 也就是可以放多少个256个数
    int64_t isPad_; // 1维是否需要补pad，也就是是否32个数对齐 是否需要这个tilingdata ??
    int64_t isFullLoad; //isFullLoad // 1维是否可以全载  是否需要这个tilingdata ??
    int64_t blockFactor; //tailCoreBasicNumDimY // 对dim0分核，每个核处理多少行， 例如行数172，核数realCoreNum_=64，blockFactor_ = 172/ 64
    int64_t tailBlock; //frontCoreNum // 取余的结果，例如核数64， 行数是172，那么blockFactor = 172/ 64 =2， 前44行每个核处理3行，后面20个核每个核处理2行
    int64_t loopTimesBDim0;//frontCoreLoopTimes // 前面的核0维循环次数，也就是tailBlock_个核循环次数
    int64_t tailBDim0; //frontCoreLastLoopBasicNum // 前面的核0维循环尾块大小，也就是tailBlock_个核循环最后一次处理多少行
    int64_t loopTimesTDim0; //tailCoreLoopTimes // 后面的核0维循环次数，也就是大于tailBlock_的核循环次数
    int64_t tailTDim0; //tailCoreLastLoopBasicNum//后面的核0维循环尾块，也就是大于tailBlock_的核循环最后一次处理多少数
    int64_t loopTimesDim1; //ubLoopPerRow // 1维循环次数
    int64_t tailDim1; //ubTailPerRow // 1维最后一次循环的尾块大小，肯定小于256 注意这个也是swiglu后的一般的个数
    int64_t groupIndexNum; // groupIndex 的shape
    int64_t roundMode;  //roundMode // roundMode属性结果 roundMode 0== rint  1 == round  2 == floor
    float clampLimt; //clampLimit //swiglu 上限值
    float gluBias; //gluBias// 变体glu的bias
    float gluAlpha; //gluAlpha//变体glu的alpha
    float maxDtypeValue;
    */
};
#endif