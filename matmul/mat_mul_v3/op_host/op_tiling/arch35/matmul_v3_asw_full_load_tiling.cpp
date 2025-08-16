/* *
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */


/* !
 * \file matmul_v3_asw_full_load_tiling.cc
 * \brief
 */
#include "matmul_v3_asw_full_load_tiling.h"
#include "matmul_v3_tiling_strategy.h"
#include "./matmul_tiling_registry.h"
#include "matmul/common/op_host/math_util.h"

using Ops::NN::MathUtil;
namespace {
using namespace optiling;
using namespace optiling::matmul_v3_advanced;

// ------------------------------ ABL1FullLoadExtraCond -------------------------------------------//
bool ABL1FullLoadExtraCondDefault(uint64_t /* al1SingleCoreSize */, uint64_t /* bl1SingleCoreSize */)
{
    return true;
}

bool ABL1FullLoadExtraCond91095(uint64_t al1SingleCoreSize, uint64_t bl1SingleCoreSize)
{
    // 单边矩阵小于64K，MMAD启动较快，AB全载更有优势
    constexpr uint64_t AB_L1_SINGLE_LOAD_THRE = 64 * 1024UL;
    // 泛化经验值
    constexpr uint64_t AB_L1_BOTH_LOAD_THRE = 272 * 1024UL;
    return (al1SingleCoreSize <= AB_L1_SINGLE_LOAD_THRE || bl1SingleCoreSize <= AB_L1_SINGLE_LOAD_THRE) &&
           (al1SingleCoreSize + bl1SingleCoreSize) <= AB_L1_BOTH_LOAD_THRE;
}

using ABL1FullLoadExtraCondFunc = bool (*)(uint64_t, uint64_t);

const static std::map<platform_ascendc::SocVersion, ABL1FullLoadExtraCondFunc> ABL1FullLoadExtraCondFuncMap = {
    {platform_ascendc::SocVersion::ASCEND910_95, ABL1FullLoadExtraCond91095},
};

// ------------------------------ GetStepSmallK -------------------------------------------//
uint64_t GetStepSmallKDefault(const MatMulV3Args & /* args */, const MatMulV3RunInfo &runInfo, bool isBL1FullLoad)
{
    return isBL1FullLoad ? runInfo.stepKa : runInfo.stepKb;
}

uint64_t GetStepSmallK91095(const MatMulV3Args &args, const MatMulV3RunInfo &runInfo, bool isBL1FullLoad)
{
    uint64_t stepBigK = runInfo.stepKa;
    uint64_t stepSmallK = runInfo.stepKb;
    uint64_t dtypeSize = args.aDtypeSize;
    ge::DataType inputType = args.aType;
    ge::Format inputFormat = args.bFormat;
    bool isTrans = args.isBTrans;
    if (isBL1FullLoad) {
        stepBigK = runInfo.stepKb;
        stepSmallK = runInfo.stepKa;
        dtypeSize = args.bDtypeSize;
        inputType = args.bType;
        inputFormat = args.aFormat;
        isTrans = args.isATrans;
    }

    static const double SMALL_TAIL = 0.25;
    bool isSmallTail = static_cast<double>(stepBigK % stepSmallK) / stepSmallK <= SMALL_TAIL;
    isSmallTail = (isSmallTail && !isTrans) || runInfo.baseK * dtypeSize >= BASIC_BLOCK_SIZE_256;
    // A/B全载场景，要求单核K除以basek大于8，使stepKb/stepKa增大，搬运量变为64K，减少mte2耗时。
    if ((inputType == ge::DT_FLOAT && !args.isHf32) ||
        (inputFormat == ge::FORMAT_ND && (runInfo.singleCoreK / runInfo.baseK) < (BASIC_BLOCK_SIZE_16 / NUM_TWO))) {
        stepSmallK = 1UL;
    } else if (isSmallTail) {
        stepSmallK = 2UL;
    }
    return stepSmallK;
}

using GetStepSmallKFunc = uint64_t (*)(const MatMulV3Args &, const MatMulV3RunInfo &, bool);

const static std::map<platform_ascendc::SocVersion, GetStepSmallKFunc> GetStepSmallKFuncMap = {
    {platform_ascendc::SocVersion::ASCEND910_95, GetStepSmallK91095},
};
}  // namespace

namespace optiling {
namespace matmul_v3_advanced {
using namespace strategy;

MM_REGISTER_TILING_TEMPLATE(MatMulV3, MatMulV3AswFullLoadTiling, ASCEND910_95, FULL_LOAD_BASE);

void MatMulV3AswFullLoadTiling::FullLoadPre()
{
    uint64_t mCnt = MathUtil::CeilDivision(args_.mValue, runInfo_.singleCoreM);
    uint64_t nCnt = MathUtil::CeilDivision(args_.nValue, runInfo_.singleCoreN);
    isSingleRound_ = mCnt * nCnt <= compileInfo_.aicNum;
    biasSize_ = args_.hasBias ? runInfo_.baseN * runInfo_.stepN * GetSizeByDataType(args_.biasType) : 0;
    return;
}

bool MatMulV3AswFullLoadTiling::ABL1FullLoadExtraCond(uint64_t al1SingleCoreSize, uint64_t bl1SingleCoreSize) const
{
    auto iter = (ABL1FullLoadExtraCondFuncMap.find(compileInfo_.socVersion) == ABL1FullLoadExtraCondFuncMap.end())
                    ? ABL1FullLoadExtraCondDefault
                    : ABL1FullLoadExtraCondFuncMap.at(compileInfo_.socVersion);
    return iter(al1SingleCoreSize, bl1SingleCoreSize);
}

bool MatMulV3AswFullLoadTiling::CheckABL1FullLoad() const
{
    uint64_t aBlockSize = BLOCK_BYTE_SIZE / args_.aDtypeSize;
    uint64_t bBlockSize = BLOCK_BYTE_SIZE / args_.bDtypeSize;
    uint64_t singleCoreMAlignedValue = args_.isATrans ? ops::CeilAlign(runInfo_.singleCoreM, aBlockSize)
                                                      : ops::CeilAlign(runInfo_.singleCoreM, BASIC_BLOCK_SIZE_16);
    uint64_t singleCoreKaAlignedValue = args_.isATrans ? ops::CeilAlign(runInfo_.singleCoreK, BASIC_BLOCK_SIZE_16)
                                                       : ops::CeilAlign(runInfo_.singleCoreK, aBlockSize);
    uint64_t singleCoreNAlignedValue = args_.isBTrans ? ops::CeilAlign(runInfo_.singleCoreN, BASIC_BLOCK_SIZE_16)
                                                      : ops::CeilAlign(runInfo_.singleCoreN, bBlockSize);
    uint64_t singleCoreKbAlignedValue = args_.isBTrans ? ops::CeilAlign(runInfo_.singleCoreK, bBlockSize)
                                                       : ops::CeilAlign(runInfo_.singleCoreK, BASIC_BLOCK_SIZE_16);
    uint64_t al1SingleCoreSize = singleCoreMAlignedValue * singleCoreKaAlignedValue * args_.aDtypeSize;
    uint64_t bl1SingleCoreSize = singleCoreKbAlignedValue * singleCoreNAlignedValue * args_.bDtypeSize;

    bool generalCond = isSingleRound_ && (al1SingleCoreSize + bl1SingleCoreSize + biasSize_) <= compileInfo_.l1Size;
    bool extraCond = ABL1FullLoadExtraCond(al1SingleCoreSize, bl1SingleCoreSize);
    return generalCond && extraCond;
}

void MatMulV3AswFullLoadTiling::DoABL1FullLoad()
{
    OP_LOGI(args_.opName, "MatMulV3 tiling enable state is DoABL1FullLoad.");
    runInfo_.singleCoreM = std::min(runInfo_.singleCoreM, args_.mValue);
    runInfo_.singleCoreN = std::min(runInfo_.singleCoreN, args_.nValue);
    // 负载均衡屏蔽全载模板
    runInfo_.tailInfo.mBaseTailCnt = 1UL;
    runInfo_.tailInfo.nBaseTailCnt = 1UL;
    return;
}

uint64_t MatMulV3AswFullLoadTiling::GetStepSmallK(bool isBL1FullLoad) const
{
    auto iter = (GetStepSmallKFuncMap.find(compileInfo_.socVersion) == GetStepSmallKFuncMap.end())
                    ? GetStepSmallKDefault
                    : GetStepSmallKFuncMap.at(compileInfo_.socVersion);
    return iter(args_, runInfo_, isBL1FullLoad);
}

bool MatMulV3AswFullLoadTiling::CheckAL1FullLoad(bool &isKFullLoad) const
{
    if (args_.nValue < CACHELINE) {
        return false;
    }

    uint64_t mAlignedValue = ops::CeilAlign(args_.mValue, BASIC_BLOCK_SIZE_16);
    uint64_t kAlignedValue = ops::CeilAlign(args_.kValue, BLOCK_BYTE_SIZE / args_.aDtypeSize);
    if (args_.isATrans) {
        // m为内轴时强制16对齐
        mAlignedValue = ops::CeilAlign(args_.mValue, BASIC_BLOCK_SIZE_16);
        kAlignedValue = ops::CeilAlign(args_.kValue, BASIC_BLOCK_SIZE_16);
    }
    uint64_t al1Size = mAlignedValue * kAlignedValue * args_.aDtypeSize;
    if (al1Size > (compileInfo_.l1Size - biasSize_) / NUM_TWO) {
        return false;
    }
    bool isKaFullLoad = isSingleRound_ && args_.mValue < args_.nValue &&
                        runInfo_.baseM < args_.mValue;
    if (!isKaFullLoad && args_.mValue > BASIC_BLOCK_SIZE_256) {
        return false;
    }
    isKFullLoad = isKaFullLoad;
    return true;
}

void MatMulV3AswFullLoadTiling::DoAL1FullLoad(bool isKFullLoad, uint64_t bBatchDimAll, uint64_t biasBatchDimAll)
{
    // 负载均衡屏蔽全载模板
    runInfo_.tailInfo.mBaseTailCnt = 1UL;
    runInfo_.tailInfo.nBaseTailCnt = 1UL;
    if (isKFullLoad) {
        OP_LOGD(args_.opName, "AL1 is full loaded with m splited in multi cores");
        runInfo_.singleCoreM = std::min(runInfo_.singleCoreM, args_.mValue);
        return;
    }
    uint64_t mAlignedValue = ops::CeilAlign(args_.mValue, BASIC_BLOCK_SIZE_16);
    uint64_t al0Size = mAlignedValue * runInfo_.baseK * args_.aDtypeSize * DB_SIZE;
    runInfo_.baseM = al0Size <= compileInfo_.l0ASize ? mAlignedValue : std::min(mAlignedValue, runInfo_.baseM);
    runInfo_.stepM = MathUtil::CeilDivision(args_.mValue, runInfo_.baseM);
    runInfo_.stepKa = MathUtil::CeilDivision(args_.kValue, runInfo_.baseK);
    runInfo_.stepKb = GetStepSmallK(false);
    // take full use of cores
    if (bBatchDimAll * MathUtil::CeilDivision(args_.nValue, runInfo_.baseN) < compileInfo_.aicNum) {
        runInfo_.baseN = ops::CeilAlign(MathUtil::CeilDivision(bBatchDimAll * args_.nValue, compileInfo_.aicNum),
                                        BASIC_BLOCK_SIZE_16);
    }
    runInfo_.depthB1 = DB_SIZE * runInfo_.stepKb;
    runInfo_.depthA1 = runInfo_.stepM * runInfo_.stepKa;
    uint64_t loadSize = static_cast<uint64_t>(runInfo_.baseK) *
        (runInfo_.depthA1 * runInfo_.baseM + runInfo_.depthB1 * runInfo_.baseN) * args_.aDtypeSize;
    uint64_t baseBiasSize = args_.hasBias ? runInfo_.baseN * GetSizeByDataType(args_.biasType) * biasBatchDimAll : 0;
    loadSize += baseBiasSize;
    // Check L1 load size
    while (loadSize > compileInfo_.l1Size) {
        loadSize -= runInfo_.depthB1 * runInfo_.baseN * runInfo_.baseK * args_.aDtypeSize;
        loadSize -= baseBiasSize;
        runInfo_.baseN = ops::CeilAlign(runInfo_.baseN >> 1, BASIC_BLOCK_SIZE_16);
        loadSize += runInfo_.depthB1 * runInfo_.baseN * runInfo_.baseK * args_.aDtypeSize;
        loadSize += baseBiasSize;
    }
    runInfo_.singleCoreN = runInfo_.baseN;
    runInfo_.singleCoreM = args_.mValue;
    uint64_t dtypeSize = GetSizeByDataType(ge::DT_FLOAT);
    runInfo_.dbL0C = runInfo_.baseM * runInfo_.baseN * dtypeSize * DB_SIZE <= compileInfo_.l0CSize ? DB_SIZE : 1UL;
    runInfo_.tailInfo.nCnt *= runInfo_.tailInfo.mCnt;
    runInfo_.tailInfo.mCnt = 1UL;
    return;
}

bool MatMulV3AswFullLoadTiling::CheckBL1FullLoad(bool &isKFullLoad) const
{
    if ( args_.mValue < CACHELINE) {
        return false;
    }
    uint64_t kAlignedValue = ops::CeilAlign(args_.kValue, BASIC_BLOCK_SIZE_16);
    uint64_t nAlignedValue = ops::CeilAlign(args_.nValue, BASIC_BLOCK_SIZE_16);
    if (args_.isBTrans) {
        kAlignedValue = ops::CeilAlign(args_.kValue, BLOCK_BYTE_SIZE / args_.bDtypeSize);
        nAlignedValue = ops::CeilAlign(args_.nValue, BASIC_BLOCK_SIZE_16);
    }
    uint64_t bl1Size = kAlignedValue * nAlignedValue * args_.bDtypeSize;
    bool isKbFullLoad = isSingleRound_ && args_.nValue < args_.mValue && runInfo_.baseN < args_.nValue;
    if (bl1Size > (compileInfo_.l1Size - biasSize_) / NUM_TWO ||
        (!isKbFullLoad && args_.nValue > BASIC_BLOCK_SIZE_256)) {
        return false;
    }
    isKFullLoad = isKbFullLoad;
    return true;
}

void MatMulV3AswFullLoadTiling::DoBL1FullLoad(bool isKFullLoad, uint64_t aBatchDimAll, uint64_t biasBatchDimAll)
{
    // 负载均衡屏蔽全载模板
    runInfo_.tailInfo.mBaseTailCnt = 1UL;
    runInfo_.tailInfo.nBaseTailCnt = 1UL;
    OP_LOGI(args_.opName, "MatMulV3 tiling enable state is DoBL1FullLoad.");
    if (isKFullLoad) {
        OP_LOGD(args_.opName, "BL1 is full loaded with n splited in multi cores.");
        runInfo_.singleCoreN = std::min(runInfo_.singleCoreN, args_.nValue);
        return;
    }
    // fine tune tiling basen
    uint64_t nAlignedValue = ops::CeilAlign(args_.nValue, BASIC_BLOCK_SIZE_16);
    uint64_t bl0Size = nAlignedValue * runInfo_.baseK * args_.bDtypeSize * DB_SIZE;
    runInfo_.baseN = bl0Size <= compileInfo_.l0BSize ? nAlignedValue : std::min(nAlignedValue, runInfo_.baseN);
    runInfo_.stepN = MathUtil::CeilDivision(args_.nValue, runInfo_.baseN);
    runInfo_.stepKb = MathUtil::CeilDivision(args_.kValue, runInfo_.baseK);
    runInfo_.stepKa = GetStepSmallK(true);
    // take full use of cores
    if (aBatchDimAll * MathUtil::CeilDivision(args_.mValue, runInfo_.baseM) < compileInfo_.aicNum) {
        runInfo_.baseM = ops::CeilAlign(MathUtil::CeilDivision(aBatchDimAll * args_.mValue, compileInfo_.aicNum),
                                        BASIC_BLOCK_SIZE_16);
    }
    runInfo_.depthA1 = DB_SIZE * runInfo_.stepKa;
    runInfo_.depthB1 = runInfo_.stepN * runInfo_.stepKb;
    uint64_t loadSize = static_cast<uint64_t>(runInfo_.baseK) *
        (runInfo_.depthA1 * runInfo_.baseM + runInfo_.depthB1 * runInfo_.baseN) * args_.aDtypeSize;
    uint64_t baseBiasSize = args_.hasBias ? runInfo_.baseN * GetSizeByDataType(args_.biasType) * biasBatchDimAll : 0;
    loadSize += baseBiasSize;
    // Check L1 load size
    while (loadSize > compileInfo_.l1Size) {
        runInfo_.baseM = runInfo_.baseM >> 1;
        runInfo_.baseM = ops::CeilAlign(runInfo_.baseM, BASIC_BLOCK_SIZE_16);
        loadSize -= runInfo_.depthA1 * runInfo_.baseM * runInfo_.baseK * args_.aDtypeSize;
    }
    runInfo_.singleCoreN = args_.nValue;
    runInfo_.singleCoreM = runInfo_.baseM;
    uint64_t dtypeSize = GetSizeByDataType(ge::DT_FLOAT);
    runInfo_.dbL0C = runInfo_.baseM * runInfo_.baseN * dtypeSize * DB_SIZE <= compileInfo_.l0CSize ? DB_SIZE : 1UL;
    runInfo_.tailInfo.mCnt *= runInfo_.tailInfo.nCnt;
    runInfo_.tailInfo.nCnt = 1UL;

    return;
}

ge::graphStatus MatMulV3AswFullLoadTiling::DoOpTiling()
{
    MatMulV3AswTiling::DoOpTiling();
    l0C2Out_ = MatMulV3TilingHelper::GetL0C2Out(compileInfo_, args_, runInfo_);
    if (l0C2Out_ != MatMulV3L0C2Out::ON_THE_FLY) {
        return ge::GRAPH_SUCCESS;
    }
    FullLoadPre();
    bool isKFullLoad = false;
    if (CheckABL1FullLoad()) {
        DoABL1FullLoad();
        fullLoad_ = MatMulV3FullLoad::AB_FULL_LOAD;
        aswtModel_ = MatMulV3Model::BASIC;
    } else if (CheckAL1FullLoad(isKFullLoad)) {
        DoAL1FullLoad(isKFullLoad);
        fullLoad_ = MatMulV3FullLoad::A_FULL_LOAD;
    } else if (CheckBL1FullLoad(isKFullLoad)) {
        DoBL1FullLoad(isKFullLoad);
        fullLoad_ = MatMulV3FullLoad::B_FULL_LOAD;
    }
    return ge::GRAPH_SUCCESS;
}

uint64_t MatMulV3AswFullLoadTiling::GetTilingKey() const
{
    return MatMulV3TilingKey()
        .SetTrans(args_.isATrans, args_.isBTrans)
        .SetModel(aswtModel_)
        .SetFullLoad(fullLoad_)
        .SetL0C2Out(l0C2Out_)
        .GetTilingKey();
}

} // namespace matmul_v3
} // namespace optiling
