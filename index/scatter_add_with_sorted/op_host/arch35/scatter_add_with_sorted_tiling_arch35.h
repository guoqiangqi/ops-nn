/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file scatter_add_with_sorted_tiling_arch35.h
 * \brief
 */
#ifndef SCATTER_ADD_WITH_SORTED_TILING_ARCH35_H
#define SCATTER_ADD_WITH_SORTED_TILING_ARCH35_H
#include <cstdint>	 
#include "kernel_tiling/kernel_tiling.h"
#include "register/op_impl_registry.h"
#include "util/math_util.h"
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"
#include "tiling_base/tiling_base.h"
#include "exe_graph/runtime/shape.h"
#include "tiling_base/tiling_templates_registry.h"
#include "log/log.h"
#include "error_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "op_common/atvoss/broadcast/broadcast_tiling.h"
#include "register/op_def_registry.h"
#include "index/scatter_add_with_sorted/op_kernel/arch35/scatter_add_with_sorted_struct.h"
#include "op_util.h"
#include "tiling_base/tiling_templates_registry.h"
#include <set>
#include <vector>

namespace optiling
{

class ScatterAddWithSortedTiling : public Ops::NN::Optiling::TilingBaseClass
{
public:
    explicit ScatterAddWithSortedTiling(gert::TilingContext* context) : Ops::NN::Optiling::TilingBaseClass(context)
    {
    }

protected:
    bool IsCapable() override
    {
        return true;
    }

    ge::graphStatus ScatterAddWithSortedTilingForAscendC(gert::TilingContext* context);
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus GetPlatformInfo() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;

    ge::graphStatus CheckInputDtype();
    ge::graphStatus CheckUpdatesShape(const gert::Shape& varShape, const gert::Shape& indicesShape,
                                                    const gert::Shape& updatesShape);
    std::set<uint64_t> FindUniqueCut(uint64_t usedCoreNum);
    void AutoSimdTiling(int64_t& rowTileNum, int64_t& colTileNum, int64_t usedCoreNum, int64_t rowTotalNum, int64_t colTotalNum);
    void DoBlockTiling();
    void DoUBTiling();
    void SetTilingData();
    void DumpTilingInfo();


private:
    uint64_t totalCoreNum_ = 1;
    uint64_t ubSize_ = 0;
    uint64_t varSize_ = 0;
    uint64_t indicesNum_ = 0;
    uint64_t varShape_[2] = {1, 1};
    uint64_t updatesSize_ = 0;
    uint32_t isUpdateScalar_ = 0;
    uint64_t isDeterminTemplate_ = 0;
    uint64_t indicesDtypeSize_ = 0;
    uint64_t varTypeSize_ = 0;
    uint64_t updatesDtypeSize_ = 0;
    int64_t normalCoreColNum_ = 0;
    int64_t coreNumInCol_ = 0;
    int64_t tailCoreColNum_ = 0;
    int64_t coreNumInRow_ = 0;
    int64_t normalCoreRowNum_ = 0;
    int64_t tailCoreRowNum_ = 0;
    int64_t needCoreNum_ = 0;
    uint64_t availableUbsize = 0;
    int64_t updatesBufferSize_ = 0;
    int64_t indicesBufferSize_ = 0;
    int64_t posBufferSize_ = 0;
    int64_t outBufferSize_ = 0;
    int64_t normalCoreRowUbLoop_ = 0;
    int64_t normalCoreNormalLoopRows_ = 0;
    int64_t normalCoreTailLoopRows_ = 0;
    int64_t tailCoreRowUbLoop_ = 0;
    int64_t tailCoreNormalLoopRows_ = 0;
    int64_t tailCoreTailLoopRows_ = 0;
    int64_t normalCoreColUbLoop_ = 0;
    int64_t normalCoreNormalLoopCols_ = 0;
    int64_t tailCoreColUbLoop_ = 0;
    int64_t tailCoreNormalLoopCols_ = 0;
    int64_t tailCoreTailLoopCols_ = 0;

    bool isSplitCol_ = false;
    bool hasPos = true;

    ge::DataType indicesDtype_ = ge::DT_UNDEFINED;
    ge::DataType varDtype_ = ge::DT_UNDEFINED;

    const char* opName = "ScatterAddWithSorted";

    ScatterAddWithSortedRegBaseTilingData* tilingData_;
    




};

}// namespace optiling
#endif  //AIR_CXX_RUNTIME_V2_OP_IMPL_SCATTER_ADD_WITH_SORTED_H

