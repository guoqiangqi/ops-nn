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
 * \file index_put_v2_simd.h
 * \brief
 */

#ifndef INDEX_PUT_V2_SIMD
#define INDEX_PUT_V2_SIMD

#include "kernel_operator.h"
#include "op_kernel/platform_util.h"
#include "op_kernel/math_util.h"
// #include "index_put_v2_struct.h"
#include "kernel_operator_list_tensor_intf.h"

namespace IndexPutV2 {
using namespace AscendC;

constexpr uint32_t DOUBLE_BUFFER = 2;
constexpr int64_t INVALID_INDEX = -1;

template<typename TX, typename TIDX>
class IndexPutV2Simd {
public:
    __aicore__ inline IndexPutV2Simd(){};
    __aicore__ inline void Init(
        GM_ADDR inputX, GM_ADDR value, GM_ADDR indexedSizes, GM_ADDR indexedStrides, GM_ADDR indices,
        IndexPutV2SimdTilingData tilingData_);
    __aicore__ inline void Process();
    __aicore__ inline void CopyOut(int64_t index, int64_t blockOffset);
    __aicore__ inline void CopyInIndices(LocalTensor<TIDX> xLocal, GlobalTensor<TIDX> xGm, int64_t offset, uint32_t copyCount, uint32_t copyLen);
    __aicore__ inline void HandleIndices();
    __aicore__ inline void CopyInValue(int64_t copyCount, int64_t copyLen, int64_t blockOffset);
    __aicore__ inline void GetIndices();

private:
    TPipe pipe_;
    GlobalTensor<TX> inputGM_;
    GlobalTensor<TIDX> indicesGM_;
    GlobalTensor<TX> valueGM_;

    TQueBind<TPosition::GM, TPosition::VECIN, DOUBLE_BUFFER> indicesQue_;    // 一次存储rowsFactor组索引
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> valueQue_;   // 一次存储rowsFactor * cowsFactor个元素
    TBuf<QuePosition::VECCALC> linearIndexBuf_;          // 将indicesQue通过HandleIndices转换为一维索引

    IndexPutV2SimdTilingData tilingData_;

    uint32_t needCoreNum_ = 0;  // tiling中按照value切分的实际核数
    uint32_t blockIdx_ = 0;     // 核号
    uint32_t rowCoreIdx_ = 0;   // 行核idx
    uint32_t colCoreIdx_ = 0;   // 列核idx

    uint64_t rowGmOffset_ = 0; // 当前核处理的数据块在GM行上的偏移
    uint64_t colGmOffset_ = 0; // 当前核处理的数据块在GM列上的偏移
    uint64_t blockOffset_ = 0; // 该核对应在GM上的偏移
    uint64_t rowsUbLoop = 0;   // 处理一个block的行上循环次数
    uint64_t colsUbLoop = 0;   // 处理一个block的列上循环次数
    uint64_t indicesOffsetBase_ = 0; // indicesGM_上面的偏移
    uint64_t rowsFactor_ = 0;
    uint64_t colsFactor_ = 0;
    int64_t invalidIndex = -1;
    ListTensorDesc indicesList_;

};

template<typename TX, typename TIDX>
__aicore__ inline void IndexPutV2Simd<TX, TIDX>::Init(
    GM_ADDR inputX, GM_ADDR value, GM_ADDR indexedSizes, GM_ADDR indexedStrides, GM_ADDR indices,
    IndexPutV2SimdTilingData tilingData)
{
    tilingData_ = tilingData;
    blockIdx_ = GetBlockIdx();
    needCoreNum_ = tilingData_.coreNum;
    indicesList_ = ListTensorDesc(reinterpret_cast<__gm__ void*>(indices));

    if (blockIdx_ > needCoreNum_) {
        return;
    }

    rowCoreIdx_ = blockIdx_ / tilingData_.blockNumInCol;  // 核数对应的二维坐标
    colCoreIdx_ = blockIdx_ % tilingData_.blockNumInCol;

    // 判断当前核是否为尾核，确定实际处理的行/列数
    bool isLastRowCore = (rowCoreIdx_ == tilingData_->blockNumInRow - 1);
    bool isLastColCore = (colCoreIdx_ == tilingData_->blockNumInCol - 1);
    coreRowsNum_ = isLastRowCore ? tilingData_->tailCoreRowsNum : tilingData_->normalCoreRowsNum;
    coreColsNum_ = isLastColCore ? tilingData_->tailCoreColsNum : tilingData_->normalCoreColsNum;
    
    colGmOffset_ = colCoreIdx_ * tilingData_.colsFactor;    // 列方向偏移
    rowGmOffset_ = rowCoreIdx_ * tilingData_.rowsFactor;    // 行方向偏移
    blockOffset_ = rowGmOffset_ * tilingData_.colsFactor * tilingData_.blockNumInCol + colGmOffset_; // 每块起始的偏移地址
    rowsFactor_ = tilingData_.rowsFactor;  // ub一次最多能够处理的行数
    colsFactor_ = tilingData_.colsFactor;  // ub一次最多能够处理的列数

    rowsUbLoop = Ops::Base::CeilAlign(tilingData_.normalCoreRowsNum, tilingData_.rowsFactor); // ub行循环次数
    colsUbLoop = Ops::Base::CeilAlign(tilingData_.normalCoreColsNum, tilingData_.colsFactor); // ub列循环次数

    inputGM_.SetGlobalBuffer((__gm__ TX*)inputX);
    indicesGM_.SetGlobalBuffer((__gm__ TIDX*)indices);
    valueGM_.SetGlobalBuffer((__gm__ TX*)value);

    pipe_.InitBuffer(indicesQue_, DOUBLE_BUFFER, tilingData_.indexedSizesNum * tilingData_.rowsFactor * sizeof(TIDX));    // indexedSizesNum组，每组rowsFactor个索引
    pipe_.InitBuffer(valueQue_, DOUBLE_BUFFER, tilingData_.colsFactor * tilingData_.rowsFactor * sizeof(TX));             // 最多每次处理的value个数
    pipe_.InitBuffer(linearIndexBuf_, tilingData_.rowsFactor * sizeof(TIDX));                                             // 转换后的线性索引
    
}

// 索引搬入(函数应该存在参数)
template <typename TX, typename TIDX>
__aicore__ inline void IndexPutV2Simd<TX, TIDX>::GetIndices()
{
    for (uint32_t i = 0; i < tilingData_.indexedDimNum; ++i) {
        indicesGM_.SetGlobalBuffer(indicesList_.GetDataPtr<TIDX>(i));
        LocalTensor<TIDX> tmpLocal = indicesQue_.AllocTensor<TIDX>();
        CopyInIndices(tmpLocal, indicesGM_, indicesOffsetBase_, 1, tilingData_.rowsFactor); // 每次搬入rowsFactor组索引
    }
    indicesOffsetBase_ += tilingData_.rowsFactor;   // 更新GM读取位置（应该得区分正常轴和尾轴）
    event_t eventIdMTE2toS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
    SetFlag<HardEvent::MTE2_S>(eventIdMTE2toS);
    WaitFlag<HardEvent::MTE2_S>(eventIdMTE2toS);
}

// 单行搬出value值，放到xGm上去累加
template<typename TX, typename TIDX>
__aicore__ inline void IndexPutV2Simd<TX, TIDX>::CopyOut(int64_t index, int64_t blockOffset)
{
    LocalTensor<TX> valueLocal = valueQue_.DeQue<TX>();
    DataCopyExtParams dataCoptExtParams;
    dataCoptExtParams.blockCount = 1;
    dataCoptExtParams.blockLen = (tilingData_.rowsFactor) * sizeof(TX); // 多行搬入，单行搬出
    dataCoptExtParams.srcStride = 0;
    dataCoptExtParams.dstStride = 0;

    if (tilingData_.accumulateMode) {
        // SetAtomicAdd<TX>();
        DataCopyPad(valueGM_[blockOffset], valueLocal, dataCoptExtParams); // 这个offset是和indices以及input有关的，是由indices直接计算的
        // SetAtomicNone();
    } else {
        DataCopyPad(valueGM_[blockOffset], valueLocal, dataCoptExtParams);
    }
    
    valueQue_.FreeTensor(valueLocal);
}

// 这里需要用for循环遍历搬入
template<typename TX, typename TIDX>
__aicore__ inline void IndexPutV2Simd<TX, TIDX>::CopyInIndices(LocalTensor<TIDX> xLocal, GlobalTensor<TIDX> xGm, int64_t offset, uint32_t copyCount, uint32_t copyLen)
{
    // LocalTensor<TIDX> xLocal = xQue_.AllocTensor<TIDX>();
    DataCopyPadExtParams<TIDX> dataCopyPadExtParams;
    dataCopyPadExtParams.isPad = false;
    dataCopyPadExtParams.leftPadding = 0;
    dataCopyPadExtParams.rightPadding = 0;
    dataCopyPadExtParams.paddingValue = 0;

    DataCopyExtParams dataCoptExtParams;
    dataCoptExtParams.blockCount = copyCount;
    dataCoptExtParams.blockLen = copyLen * sizeof(TIDX);
    dataCoptExtParams.srcStride = 0 ;
    dataCoptExtParams.dstStride = 0;
    DataCopyPad(xLocal, xGm[offset], dataCoptExtParams, dataCopyPadExtParams);
    // xQue_.EnQue(xLocal);
}

template<typename TX, typename TIDX>
__aicore__ inline void IndexPutV2Simd<TX, TIDX>::CopyInValue(int64_t copyCount, int64_t copyLen, int64_t blockOffset)
{
    int64_t gmStride = tilingData_.n - tilingData_.colsFactor;    // 无论处理哪块，步长都是固定的
    LocalTensor<TX> valueLocal = valueQue_.AllocTensor<TX>();
    DataCopyPadExtParams<TX> dataCopyPadExtParams;
    dataCopyPadExtParams.isPad = false;
    dataCopyPadExtParams.leftPadding = 0;
    dataCopyPadExtParams.rightPadding = 0;
    dataCopyPadExtParams.paddingValue = 0;

    DataCopyExtParams dataCoptExtParams;
    dataCoptExtParams.blockCount = copyCount;
    dataCoptExtParams.blockLen = copyLen * sizeof(TX);
    dataCoptExtParams.srcStride = gmStride * sizeof(TX);
    dataCoptExtParams.dstStride = 0;
    DataCopyPad(valueLocal, valueGM_[blockOffset], dataCoptExtParams, dataCopyPadExtParams);
    valueQue_.EnQue(valueLocal);
}

template<typename TX, typename TIDX>
__aicore__ inline void IndexPutV2Simd<TX, TIDX>::Process()
{
    if (blockIdx_ >= tilingData_.coreNum) {
        return;
    }
    // 这个循环里面好像没有对尾块进行处理
    for (uint16_t rowId = 0; rowId < rowsUbLoop; rowId++) {
        GetIndices();
        HandleIndices();
        LocalTensor<TIDX> tmpLocal = linearIndexBuf_.Get<TIDX>();
        event_t eventIDVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(eventIDVToS);
        WaitFlag<HardEvent::V_S>(eventIDVToS);
        
        for (uint16_t colId = 0; colId < colsUbLoop; colId++) {
            CopyInValue(tilingData_.rowsFactor, tilingData_.colsFactor, blockOffset_);   // 搬值
            for (int64_t i = 0; i < rowsFactor_; i++) {   
                // int64_t index = static_cast<int64_t>(tmpLocal[i]);
                int64_t index = 0;
                if (index == invalidIndex) {
                    continue;   // 为什么遇到索引越界的情况不直接return呢，其他索引还能接着处理吗
                }
                CopyOut(index, blockOffset_);      // 根据accumulate判断累加还是替换
            }
        }
    }


}

// 多维合一、负索引以及越界问题（逻辑还需要再盘一下,也需要传入参数）
template<typename TX, typename TIDX>
__aicore__ inline void IndexPutV2Simd<TX, TIDX>::HandleIndices()
{
    // // 单算子不支持索引广播，所以应给tensor_list中每个tensor的dimSize和dimNum是相同的
    // int64_t dimSize = dimSzie_; 
    // int64_t dimNum = dimNum_;
    // int64_t oneRepeatNum = GetVecLen() / sizeof(TIDX);
    // int64_t repeatTimes = Ops::Base::CeilAlign(dimSize, oneRepeatNum);  // 循环次数（这里非索引轴也需要处理吗）

    //  LocalTensor<TIDX> indicesLocal = indicesQue.DeQue<TIDX>();
    //  indicesAddr = indicesLocal.GetPhyAddr();
    //  LinearIndexAddr = linearIndexBuf.Get<TIDX>;

    //  __VEC_SCOPE__
    //  {
    //     MicroAPI::RegTensor<TIDX> idxReg;
    //     MicroAPI::RegTensor<TIDX> idxFusionReg;
    //     for (uint16_t i = 0; i < repeatTimes; i++) {
    //         MicroAPI::MaskReg maskReg = MicroAPI::UpdateMask<TIDX>(oneRepeatNum);
    //         MicroAPI::Duplicate(idxFusionReg, 0, maskReg);
    //         MicroAPI::MaskReg cmpCrossFusionMaskReg = MicroAPI::CreateMask<TIDX, MicroAPI::MaskPattern::ALLF>();
    //         for (uint16_t k = 0; k < dimNum; k++) {
    //             MicroAPI::DataCopy(idxReg, indicesAddr + k * dimSize + i * oneRepeatNum, maskReg);  // 这里的偏移可能算的有问题
    //             // 寻找负索引
    //             MicroAPI::MaskReg cmpNegMaskReg;
    //             MicroAPI::MaskReg zeroReg;
    //             MicroAPI::Duplicate(zeroReg, 0, maskReg);
    //             MicroAPI::Compare<T, CMPMODE::LT>(cmpNegMaskReg, idxReg, zeroReg, maskReg); // CMPMODE::LT是小于，idxReg中小于0的cmpNegMaskReg中置为1
    //             // 转正为正索引
    //             MicroAPI::Adds(idxReg, idxReg, dimSize, cmpNegMaskReg);

    //             // 识别索引越界
    //             MicroAPI::MaskReg cmpCrossMaskReg;
    //             MicroAPI::Compare<T, CMPMODE::GT>(cmpCrossMaskReg, idxReg, dimSize, maskReg);   // 这里判断索引越界的逻辑可能有些问题，因为是超过input对应维度才算越界吧
    //             MicroAPI::MaskAnd(cmpCrossFusionMaskReg, cmpCrossFusionMaskReg, cmpCrossMaskReg, maskReg);
                
    //             // 索引合一
    //             MicroAPI::Muls(idxReg, idxReg, stride[k], maskReg); // stride[k]为步长，针对1在前面的连续场景，其步长就是索引维度的乘积，这里的步长应该是输入步长
    //             MicroAPI::Add(idxFusionReg, idxFusionReg, idxReg, maskReg);

    //             MicroAPI::Duplicate(idxFusionReg, -1, cmpCrossMaskReg);
    //             MicroAPI::DataCopy(LinearIndexAddr + i * oneRepeatNum, idxFusionReg, maskReg);
    //         }
    //     }
    //  }
}

} // namespace IndexPutV2Simd

#endif // INDEX_PUT_V2_SIMD
