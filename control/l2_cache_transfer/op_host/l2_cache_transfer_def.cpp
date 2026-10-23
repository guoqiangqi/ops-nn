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
 * \file l2_cache_transfer_def.cpp
 * \brief L2CacheTransfer 算子原型定义
 *
 * 输入 addr/len 均为 uint64 张量，无输出（副作用型算子）：
 *   addr[i] - 第 i 个条目待搬运数据所在的 GM 地址
 *   len[i]  - 第 i 个条目待搬运的 uint64 元素个数
 * 属性：
 *   action - 0: 常驻（读 GM，L2 cache hint PERSISTENT）
 *            1: 解除常驻（同样读 GM，L2 cache hint LAST；★不是写回，理由见
 *               op_kernel/l2_cache_transfer.h 的 TransferOneEntry 说明）
 *   max    - 单条目搬运长度上限（len > max 时截断为 max）
 *
 * ★ 平台支持差异（务必阅读，否则会在不支持的平台上得到"编译通过但无任何效果"）
 *
 *   SetL2CacheHint() 内部调用 L2CacheAlter()，后者在
 *   asc/impl/basic_api/utils/kernel_utils_macros.h 里有两条实现：
 *     - 主实现（:226 起）门控为 __NPU_ARCH__ == 3510 || 5102 || 5162 || 3113 ||
 *       5101 || 5161 || 5165 || 5163，通过改写 GM 地址 bit60 打上 cache hint；
 *     - #else 兜底实现（:275 起）对不在上述列表的 arch 直接 return addr，
 *       即静默 no-op（arch 2002/2201 且定义了 L2_CACHE_HINT 宏时，仅
 *       CACHE_MODE_DISABLE 有效，PERSISTENT 仍是 no-op；ops-nn 构建不传该宏）。
 *
 *   按 cmake/soc_arch_variables.cmake 的 socVersion→npuArch 映射：
 *     ascend950 / ascend350   -> dav_3510   PERSISTENT 真实生效
 *     ascend910_93 / 910b     -> dav_2201   PERSISTENT 静默 no-op
 *     ascend910 (910A)        -> dav_1001   PERSISTENT 静默 no-op
 *
 *   之所以仍注册 2201/1001 这两类：本算子除了 cache hint 之外还承担"把 args 表
 *   搬进/搬出"的数据通路，在 no-op 平台上可用于验证 GE 侧插入、tiling、args 表
 *   地址补写、task 链定序这整条链路是否正确，只是验不出常驻效果本身。
 *   要验效果必须在 ascend950 / ascend350 上测。
 */

#include "register/op_def_registry.h"

namespace ops {

class L2CacheTransfer : public OpDef {
public:
    explicit L2CacheTransfer(const char* name) : OpDef(name)
    {
        this->Input("addr")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("len")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        this->Attr("action").AttrType(REQUIRED).Int();
        this->Attr("max").AttrType(REQUIRED).Int();

        OpAICoreConfig aiCoreConfig;
        aiCoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false);
        // arch 3510：CACHE_MODE_PERSISTENT 真实生效
        this->AICore().AddConfig("ascend950", aiCoreConfig);
        this->AICore().AddConfig("ascend350", aiCoreConfig);
        // arch 2201 / 1001：cache hint 为静默 no-op，注册仅为打通链路验证，见文件头说明
        this->AICore().AddConfig("ascend910_93", aiCoreConfig);
        this->AICore().AddConfig("ascend910", aiCoreConfig);
    }
};

OP_ADD(L2CacheTransfer);
} // namespace ops
