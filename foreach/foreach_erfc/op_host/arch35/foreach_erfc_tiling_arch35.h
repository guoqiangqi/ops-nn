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
 * \file foreach_erfc_tiling_arch35.h
 * \brief arch35(DAV_3510) tiling for foreach_erfc：复用 foreach_utils 的 RegBase 体系，
 *        只把“分核粒度”改成元素级，使 tiny tensor list 也能摊到多核。
 */

#ifndef OPS_NN_FOREACH_ERFC_TILING_ARCH35_H_
#define OPS_NN_FOREACH_ERFC_TILING_ARCH35_H_

#include <cstdint>
#include "platform/platform_info.h"
#include "foreach_regbase_tiling.h"

constexpr int32_t MAX_TENSOR_NUM_FOREACH_ERFC = 256;

/*!
 * \brief foreach_erfc 的 arch35 编译期信息（与框架注册的 TilingParse 类型一致）。
 */
struct ForeachErfcCompileInfo {};

namespace optiling {

/*!
 * \brief erfc 私有 RegBase tiling：继承 ForeachRegbaseTiling（无 scalar 的 unary 形态），
 *        仅重写 DoOpTiling 以落地元素级自适应分核；GetShapeAttrsInfo / CheckOutput /
 *        PostTiling / GetTilingKey 全部沿用基类，不改公共 foreach_utils 算法。
 */
class ForeachErfcRegbaseTiling : public ForeachRegbaseTiling {
public:
    explicit ForeachErfcRegbaseTiling(gert::TilingContext* context) : ForeachRegbaseTiling(context) {}
    ~ForeachErfcRegbaseTiling() override = default;

    void Reset(gert::TilingContext* context) override { ForeachRegbaseTiling::Reset(context); }

protected:
    // 1、解析并校验 TensorList 输入（沿用 arch35 既有校验口径）
    ge::graphStatus GetShapeAttrsInfo() override;
    // 3、计算数据切分 TilingData
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus PostTiling() override;

private:
    // 把扁平元素区间 [0, totalDataCount_) 按 elementsPerBlock 粒度切给 numBlocks_ 个核。
    void AssignFlatRangeToEachCore(int64_t needCoreNum, int64_t elementsPerBlock);
};

} // namespace optiling

#endif // OPS_NN_FOREACH_ERFC_TILING_ARCH35_H_
