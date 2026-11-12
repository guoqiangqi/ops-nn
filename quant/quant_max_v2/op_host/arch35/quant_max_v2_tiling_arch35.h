/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_BUILT_IN_OP_TILING_RUNTIME_QUANT_MAX_V2_REGBASE_TILING_H
#define OPS_BUILT_IN_OP_TILING_RUNTIME_QUANT_MAX_V2_REGBASE_TILING_H

#include "register/tilingdata_base.h"
#include "op_host/tiling_base.h"

namespace optiling {

using namespace Ops::NN::Optiling;

// 不缓存平台参数，每次 tiling 都从 TilingContext 获取。
struct QuantMaxV2CompileInfo {};

enum class RoundMode {
    MODE_RINT = 0,
    MODE_ROUND = 1,
    MODE_HYBRID = 2,
    MODE_UNDEFINED = -1,
};

class QuantMaxV2Regbase {
public:
    explicit QuantMaxV2Regbase(gert::TilingContext* context) : context_(context) {};
    // tiling 主入口：平台参数 → 读取输入/输出/属性 → 合法性校验（dtype/attr/shape）→ 计算切分 → 写出 TilingData 与 TilingKey。
    ge::graphStatus DoTiling();

protected:
    // 获取平台参数：AIV 核数与 UB 大小（经 PlatformAscendC）。
    ge::graphStatus GetPlatform();
    // 读取算子输入/输出/属性：dtype、shape、roundMode/dstType/dstTypeMax，并标记 hasScale/hasGroupList 场景。
    ge::graphStatus GetOpParam();
    // 校验 dtype：x/amax 取值与匹配关系、y 与 dstType 一致、scale 为 FP32、groupList 为 INT64。
    ge::graphStatus CheckDtype();
    // 校验属性：dstType 取值 {34,35,36}、roundMode 与 dstType 匹配（HiF8=round/hybrid，FP8=rint）、dstTypeMax 为 [0,32768] 内有限值。
    ge::graphStatus CheckAttrs();
    // 校验 shape：x 为 2~8 维；scale/groupList 为 1 维且元素数=numGroups（1~384）；y 与 x 同形；amax/yScale 形状正确；两模式输入契约（动态缺 scale 合法、静态 scale 必给）。
    ge::graphStatus CheckShape(const gert::Shape& xShape, const gert::Shape* scaleShape,
                               const gert::Shape* groupListShape, const gert::Shape& yShape,
                               const gert::Shape& amaxShape, const gert::Shape* yScaleShape) const;
    // 把字符串 roundMode 映射为枚举（rint/round/hybrid），非法值报错。
    RoundMode GetRoundMode(const std::string& roundMode);
    // 记录参与 tiling 的输入 shape（合并到 xInputShape_ 供切分使用）。
    void MergeInputShape(const gert::Shape& input);
    // 切分计算：核间按元素均分（blockFactor/blockTailCoreNum/actualCoreNum），核内按 ubFactor 切 tile，并派生 per-tensor 调度 8 字段。
    ge::graphStatus CalcTiling();
    // 生成 TilingKey：roundMode(2bit)×quantMode(1bit)×hasGroup(1bit)，选择编译期 kernel 变体。
    void CalcTilingKey();
    // 计算核内 tile 大小 ubFactor：可用 UB 扣除输出/组矩阵/scale/暂存等缓冲后按每元素字节数取整对齐；分组场景同时求归并矩阵行数与分层门控。
    ge::graphStatus CalcUbFactor();
    // 把全部切分参数写入 TilingData 结构下发 device 侧。
    ge::graphStatus WriteTilingData();

private:
    gert::TilingContext* context_ = nullptr;

    int64_t coreNum_{0};
    uint64_t ubSize_{0};
    int64_t reserveUb_{2048};

    gert::Shape xInputShape_;
    ge::DataType xDtype_{ge::DT_UNDEFINED};
    ge::DataType scaleDtype_{ge::DT_UNDEFINED};
    ge::DataType groupListDtype_{ge::DT_UNDEFINED};
    ge::DataType yDtype_{ge::DT_UNDEFINED};
    ge::DataType amaxDtype_{ge::DT_UNDEFINED};
    RoundMode roundMode_ = RoundMode::MODE_UNDEFINED;
    int64_t dstType_ = 0;
    int64_t actualCoreNum_{0};
    int64_t blockTailCoreNum_{0};
    int64_t blockFactor_{-1};
    int64_t blockTailFactor_{-1};
    int64_t ubFactor_{-1};
    int64_t dim1_{0};
    int64_t numGroups_{0};
    uint32_t sysWorkspaceSize_{0};
    bool hasScale_{false};
    bool hasGroupList_{false};
    float dstTypeMax_{15.0f};
    uint64_t tilingKey_{0};
    std::string errorMsg_ = "";
    int64_t dtypeSizeX_{0};
    int64_t dtypeSizeY_{0};
    int64_t bf16TileMaxBufferSize_{0};
};

} // namespace optiling
#endif
