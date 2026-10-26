/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file sync_resize_bilinear_v2_grad_def.cpp
 * \brief SyncResizeBilinearV2Grad算子的定义
 *
 * SyncResizeBilinearV2Grad是ResizeBilinearV2（华为TF适配Sync变体）的反向传播算子，
 * 将缩放后特征的梯度grads按前向双线性插值权重的转置scatter-add回缩放前特征y。
 * 相对TF原生ResizeBilinearGrad的扩展：size/ori_image_size属性化（动态shape运行期同步），
 * src_start_w/dst_start_w支持大图按宽切分并行resize后的坐标还原。
 * kernel为PyPTO-Pro确定性实现（per-output gather，无原子加），见op_kernel/sync_resize_bilinear_v2_grad.py。
 */
#include "register/op_def_registry.h"

namespace ops {
// dtype组合：与canndev内置原型(ops_proto_legacy.h)对齐，仅实现DT_FLOAT
// （grads/y为DT_FLOAT，original_image为浮点类型且本实现仅支持DT_FLOAT），
// NCHW/NHWC两个变体。
static const std::vector<ge::DataType> gradsDataType = {ge::DT_FLOAT, ge::DT_FLOAT};

static const std::vector<ge::DataType> imageDataType = {ge::DT_FLOAT, ge::DT_FLOAT};

static const std::vector<ge::Format> format = {ge::FORMAT_NCHW, ge::FORMAT_NHWC};

class SyncResizeBilinearV2Grad : public OpDef {
public:
    explicit SyncResizeBilinearV2Grad(const char* name) : OpDef(name)
    {
        this->Input("grads").ParamType(REQUIRED).DataType(gradsDataType).Format(format);
        this->Input("original_image").ParamType(REQUIRED).DataType(imageDataType).Format(format);
        this->Output("y").ParamType(REQUIRED).DataType(imageDataType).Format(format);

        this->Attr("size").AttrType(OPTIONAL).ListInt({});
        this->Attr("ori_image_size").AttrType(OPTIONAL).ListInt({});
        this->Attr("src_start_w").AttrType(OPTIONAL).Int(0);
        this->Attr("dst_start_w").AttrType(OPTIONAL).Int(0);
        this->Attr("align_corners").AttrType(OPTIONAL).Bool(false);
        this->Attr("half_pixel_centers").AttrType(OPTIONAL).Bool(false);

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicRankSupportFlag(false)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(false)
            // opFile.value必须与PyPTO kernel文件名(op_kernel/sync_resize_bilinear_v2_grad.py)以及
            // enable_pypto_kernel(sync_resize_bilinear_v2_grad)保持一致
            .ExtendCfgInfo("opFile.value", "sync_resize_bilinear_v2_grad")
            .ExtendCfgInfo("jitCompile.flag", "static_false,dynamic_false");
        // 仅注册ascend950：PyPTO按平台自动推导arch（本toolkit下为a5/dav-c310），与ascend950匹配
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};

OP_ADD(SyncResizeBilinearV2Grad);
} // namespace ops
