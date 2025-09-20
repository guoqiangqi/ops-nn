/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023-2025. All rights reserved.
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

/*!
 * \file conv3d_backprop_filter_v2_base_tiling.h
 * \brief
 */

#ifndef CONV3D_BACKPROP_FILTER_V2_BASE_TILING_H
#define CONV3D_BACKPROP_FILTER_V2_BASE_TILING_H
#include "../common/conv_backprop_filter_context_utils.h"
#include <log/log.h>
#include "common/op_host/op_tiling/tiling_base.h"
#include "common/op_host/op_tiling/tbe_tiling_api.h"
#include "../../../op_kernel/arch32/conv3d_backprop_filter_v2_tiling_data.h"
#include "common/op_host/op_tiling/math_util.h"
using namespace AscendC;
using namespace optiling;
using namespace Ops::NN::Conv;
namespace optiling {

struct TilingValueDw
{
    uint64_t batchDim;
    uint32_t groupDim;
    uint32_t dkDim;
    uint32_t mDim;
    uint32_t kDim;
    uint32_t nDim;
    uint32_t singleCoreBatch;
    uint32_t singleCoreGroup;
    uint32_t singleCoreDk;
    uint32_t singleCoreCout;
    uint64_t singleCoreCin;
    uint32_t singleCoreHo;
    uint32_t al0Pbuffer;
    uint32_t bl0Pbuffer;
    uint32_t cl0Pbuffer;
    uint32_t al1Pbuffer;
    uint32_t bl1Pbuffer;
    uint32_t baseM;
    uint32_t baseK;
    uint32_t baseN;
    uint32_t stepM;
    uint32_t stepN;
    uint32_t stepKa;
    uint32_t stepKb;
    uint32_t iterateOrder;
    uint32_t bl1Bound;
};

struct CoreDimDw
{
    int32_t batchDim = 1;
    int32_t dDim = 1;
    int32_t mDim = 1;
    int32_t kDim = 1;
    int32_t nDim = 1;
};

class Conv3DBackpropFilterV2Tiling : public TilingBaseClass {
public:
    explicit Conv3DBackpropFilterV2Tiling(gert::TilingContext *context) : TilingBaseClass(context)  { Reset(); }
    ~Conv3DBackpropFilterV2Tiling() override = default;

    void Reset(gert::TilingContext *context) override
    {
        TilingBaseClass::Reset(context);
        Reset();
    }

protected:
    bool IsCapable() override;
    // 1、获取平台信息比如CoreNum、UB/L1/L0C资源大小
    ge::graphStatus GetPlatformInfo() override;
    // 2、获取INPUT/OUTPUT/ATTR信息
    ge::graphStatus GetShapeAttrsInfo() override;
    // 3、计算数据切分TilingData
    ge::graphStatus DoOpTiling() override;
    // 4、计算高阶API的TilingData
    ge::graphStatus DoLibApiTiling() override;
    // 5、计算TilingKey
    uint64_t GetTilingKey() const override;
    // 6、计算Workspace 大小
    ge::graphStatus GetWorkspaceSize() override;
    // 7、保存Tiling数据
    ge::graphStatus PostTiling() override;

    bool IsSocVersion91095();
    void Reset();
    void SetShapeTiling(TConv3DDwTiling &dwt);
    void SetAttrTiling(TConv3DDwTiling &dwt);
    void GetBatchDim(CoreDimDw& coreDim, int32_t dMaxFactor, int32_t batchDepthMaxFactor);
    void GetCoreDim(CoreDimDw& coreDim, uint32_t curCoreNum);
    void SetTilingParamByDimInfo(TilingValueDw& tilingParams, CoreDimDw& coreDim);
    bool CheckL0Size(uint32_t baseM, uint32_t baseN, uint32_t baseK, uint32_t byteSize);
    int32_t GetDimFactor(const int64_t& value, const std::vector<int32_t>& factorLists);
    void CalCoreDimTiling(TilingValueDw& tilingParams, bool& enableTbeBlock);
    uint32_t CalCin(const uint32_t& nL1Size);
    int64_t CalBL1Bound(TilingValueDw &tilingParams);
    void UpdateBaseBlock(uint32_t& baseM, uint32_t& baseK, uint32_t& baseN, TilingValueDw& tilingParams);
    void UpdateBaseStep(uint32_t &stepKa, uint32_t &stepKb, TilingValueDw &tilingParams);
    bool CalBaseBlockTiling(TilingValueDw& tilingParams);
    void InitTilingValue(TilingValueDw& tilingParams);
    void InitSinglecoreParam(TilingValueDw& tilingParams);
    void InitCalTilingValue(TilingValueDw& tilingParams);
    void SetTilingValue(TConv3DDwTiling& dwt, const TilingValueDw& tilingParams);
    void SetDwTilingFromTbeTiling();
    void PrintTilingData();

    bool enableDeterministic_ = false;
    uint32_t libApiWorkSpaceSize_ = 0;
    uint32_t coreNum_ = 1;
    ge::DataType aDtype_ = ge::DT_FLOAT16;
    const char *opName_ = "";
    int32_t dtypeByte_ = 2;
    Conv3DBackpropFilterV2TilingData tilingData_;
    Conv3dBpFilterV2RunInfo runInfo_;
    Conv3dBackpropV2TBETilingData tbeTiling_;
};

}  // namespace optiling

#endif  // CONV3D_BACKPROP_FILTER_V2_BASE_TILING_H
