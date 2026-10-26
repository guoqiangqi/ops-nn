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
 * \file sync_resize_bilinear_v2_grad_tiling.cpp
 * \brief SyncResizeBilinearV2Grad算子的tiling实现（AscendC方式）
 *
 * kernel为PyPTO-Pro确定性实现（per-output gather，无原子加，逐位可复现），tiling侧：
 *  - 校验输入shape/dtype/格式/属性（对齐ops-cv ResizeBilinearV2Grad与canndev Sync变体约束）
 *  - 按golden公式计算scale/inverseScale（含S_out<2防除零特例与Sync裁剪偏移）
 *  - 输出元素按核连续切分，blockDim=min(coreNum, yTotal)，kernel内按get_block_num()再分配
 *
 * 本文件显式include PyPTO生成的两个头文件。enable_pypto_kernel(sync_resize_bilinear_v2_grad)
 * 在configure阶段把它们生成到 ${CMAKE_BINARY_DIR}/binary/<soc>/sync_resize_bilinear_v2_grad_pypto_gen/，
 * 该目录由本算子CMakeLists.txt挂到tiling target的include路径上。
 * SyncResizeBilinearV2GradTiling 就是 op_kernel/sync_resize_bilinear_v2_grad.py 中的同名dataclass，
 * host与kernel共享同一份tiling布局，无需手写副本。
 *
 * 曾经依赖cmake的 -include 强制包含（pypto_force_include_tiling），但该实现依赖
 * set_source_files_properties(TARGET_DIRECTORY ...)，此参数要求CMake >= 3.18；在更低版本上它会
 * 静默跳过注入，使本文件看不到 SyncResizeBilinearV2GradTiling 而编译失败。显式include与CMake版本
 * 无关，故改为显式（接入方式参考 ops-cv PR #1614 GridAssignPositive）。
 *
 * 包含顺序与唯一性约束：
 *   - SyncResizeBilinearV2GradTilingKey_tilingkey.h 展开 ASCENDC_TPL_ARGS_DECL，会定义 static
 *     g_tilingDeclareParams，重复包含将触发redefinition，故全工程只能由本文件包含一次；
 *   - SyncResizeBilinearV2GradTiling_tiling.h 直接使用 int64_t 但自身不include <cstdint>，
 *     故先包含 <cstdint>。
 */

#include <cstdint>

#include "SyncResizeBilinearV2GradTilingKey_tilingkey.h"
#include "SyncResizeBilinearV2GradTiling_tiling.h"

#include "exe_graph/runtime/tiling_context.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "log/log.h"
#include "util/math_util.h"

namespace optiling {

// 输入输出索引
constexpr size_t INPUT_GRADS_IDX = 0;
constexpr size_t INPUT_ORIGINAL_IMAGE_IDX = 1;
constexpr size_t OUTPUT_Y_IDX = 0;
// 属性索引（与def.cpp声明顺序一致）
constexpr size_t ATTR_SIZE_IDX = 0;
constexpr size_t ATTR_ORI_IMAGE_SIZE_IDX = 1;
constexpr size_t ATTR_SRC_START_W_IDX = 2;
constexpr size_t ATTR_DST_START_W_IDX = 3;
constexpr size_t ATTR_ALIGN_CORNERS_IDX = 4;
constexpr size_t ATTR_HALF_PIXEL_CENTERS_IDX = 5;
constexpr size_t SIZE_LIST_NUM = 2;
// 维度
constexpr size_t DIM_LEN_4D = 4;
constexpr size_t N_DIM_IDX = 0;
constexpr size_t C_DIM_IDX_NCHW = 1;
constexpr size_t H_DIM_IDX_NCHW = 2;
constexpr size_t W_DIM_IDX_NCHW = 3;
constexpr size_t H_DIM_IDX_NHWC = 1;
constexpr size_t W_DIM_IDX_NHWC = 2;
constexpr size_t C_DIM_IDX_NHWC = 3;
// PyPTO kernel按tiling key唯一确定性路径编译：Deterministic=1为values=[1]中的第0个下标，
// 按TilingKeySchema.pack规则（值下标左移位偏移），packed tiling key恒为0。
constexpr uint64_t TILING_KEY_DETERMINE = 0;
constexpr int64_t MIN_DIM_SIZE = 1;

// 向框架登记tiling data的布局与大小。字段与op_kernel/sync_resize_bilinear_v2_grad.py
// 中dataclass的真实字段一一对应，顺序不可调整（kernel从设备tiling块起始处按该序
// 反序列化；opParaSize = 96 + 8 为框架尾部附加，不影响结构体偏移）。
BEGIN_TILING_DATA_DEF(SyncResizeBilinearV2GradTilingData)
TILING_DATA_FIELD_DEF(int64_t, lenN)
TILING_DATA_FIELD_DEF(int64_t, lenC)
TILING_DATA_FIELD_DEF(int64_t, lenSrcH)
TILING_DATA_FIELD_DEF(int64_t, lenSrcW)
TILING_DATA_FIELD_DEF(int64_t, lenDesH)
TILING_DATA_FIELD_DEF(int64_t, lenDesW)
TILING_DATA_FIELD_DEF(float, scaleH)
TILING_DATA_FIELD_DEF(float, scaleW)
TILING_DATA_FIELD_DEF(float, inverseScaleH)
TILING_DATA_FIELD_DEF(float, inverseScaleW)
TILING_DATA_FIELD_DEF(int64_t, srcStartW)
TILING_DATA_FIELD_DEF(int64_t, dstStartW)
TILING_DATA_FIELD_DEF(int64_t, isNHWC)
TILING_DATA_FIELD_DEF(int64_t, halfPixel)
TILING_DATA_FIELD_DEF(int64_t, numBaseH)
TILING_DATA_FIELD_DEF(int64_t, numStepH)
TILING_DATA_FIELD_DEF(int64_t, denH)
TILING_DATA_FIELD_DEF(int64_t, numBaseW)
TILING_DATA_FIELD_DEF(int64_t, numStepW)
TILING_DATA_FIELD_DEF(int64_t, denW)
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(SyncResizeBilinearV2Grad, SyncResizeBilinearV2GradTilingData)

// 编译信息结构体
struct SyncResizeBilinearV2GradCompileInfo {
    int32_t coreNum = 0;
};

/*!
 * \brief 读取并校验属性，计算scale（golden公式：S_out<2防除零特例）
 */
static bool GetScale(int64_t srcSize, int64_t desSize, bool alignCorners, float& scale, float& inverseScale)
{
    // 防除零特例（formula.md / canndev _get_scale）：S_out < 2时scale直接置0，
    // 该轴所有目标像素映射到源0；inverseScale同步置0，kernel的gather区间退化为[0, S_out)。
    if (desSize < MIN_DIM_SIZE * 2) {
        scale = 0.0f;
        inverseScale = 0.0f;
        return true;
    }
    if (alignCorners) {
        scale = static_cast<float>(srcSize - 1) / static_cast<float>(desSize - 1);
    } else {
        scale = static_cast<float>(srcSize) / static_cast<float>(desSize);
    }
    inverseScale = 1.0f / scale;
    return true;
}

/*!
 * \brief 精确有理映射参数：srcPos(i) = (numBase + i*numStep) / den（int64精确运算）。
 *
 * 与golden公式逐模式对齐（shift/off为Sync裁剪偏移，H轴均为0）：
 * - default      : num = (i+off)*S_in - shift*S_out;                den = S_out
 * - alignCorners : num = (i+off)*(S_in-1) - shift*(S_out-1);        den = S_out-1
 * - halfPixel    : num = (2*(i+off)+1)*S_in - (1+2*shift)*S_out;    den = 2*S_out
 * - S_out < 2    : num = 0（该轴恒映射到源0）;                      den = 1
 * 整数形式使零权重判定按位精确（den | num <=> 采样恰落整点 <=> 远端tent恰为0），
 * 消除fp32 scale在整点边界的舍入漂移（NaN/Inf梯度污染与snap损失）。
 */
static void GetRational(int64_t srcSize, int64_t desSize, bool alignCorners, bool halfPixel, int64_t shift, int64_t off,
                        int64_t& numBase, int64_t& numStep, int64_t& den)
{
    if (desSize < MIN_DIM_SIZE * 2) {
        numBase = 0;
        numStep = 0;
        den = 1;
        return;
    }
    if (halfPixel) {
        numBase = (2 * off + 1) * srcSize - (1 + 2 * shift) * desSize;
        numStep = 2 * srcSize;
        den = 2 * desSize;
    } else if (alignCorners) {
        numBase = off * (srcSize - 1) - shift * (desSize - 1);
        numStep = srcSize - 1;
        den = desSize - 1;
    } else {
        numBase = off * srcSize - shift * desSize;
        numStep = srcSize;
        den = desSize;
    }
}

/*!
 * \brief SyncResizeBilinearV2Grad算子的tiling入口
 */
static ge::graphStatus SyncResizeBilinearV2GradTilingFunc(gert::TilingContext* context)
{
    // 1、获取平台信息，确定可用的AI Core数量
    auto platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    int64_t coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "get aiv core num failed, coreNum is %ld", coreNum),
                return ge::GRAPH_FAILED);

    // 2、获取并校验shape/dtype/format
    auto gradsShapePtr = context->GetInputShape(INPUT_GRADS_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradsShapePtr);
    auto gradsDescPtr = context->GetInputDesc(INPUT_GRADS_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradsDescPtr);
    const auto& gradsShape = gradsShapePtr->GetStorageShape();
    auto gradsDtype = gradsDescPtr->GetDataType();
    auto gradsFormat = gradsDescPtr->GetFormat().GetStorageFormat();

    auto originalImageShapePtr = context->GetInputShape(INPUT_ORIGINAL_IMAGE_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, originalImageShapePtr);
    auto originalImageDescPtr = context->GetInputDesc(INPUT_ORIGINAL_IMAGE_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, originalImageDescPtr);
    const auto& originalImageShape = originalImageShapePtr->GetStorageShape();
    auto imageDtype = originalImageDescPtr->GetDataType();
    auto imageFormat = originalImageDescPtr->GetFormat().GetStorageFormat();

    auto yShapePtr = context->GetOutputShape(OUTPUT_Y_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShapePtr);
    auto yDescPtr = context->GetOutputDesc(OUTPUT_Y_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, yDescPtr);
    const auto& yShape = yShapePtr->GetStorageShape();
    auto yDtype = yDescPtr->GetDataType();
    auto yFormat = yDescPtr->GetFormat().GetStorageFormat();

    // dtype约束（与canndev内置原型对齐，仅实现DT_FLOAT）：grads/original_image/y
    // 均限FLOAT。
    OP_CHECK_IF(
        gradsDtype != ge::DT_FLOAT,
        OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "grads", Ops::Base::ToString(gradsDtype).c_str(), "FLOAT"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(imageDtype != ge::DT_FLOAT,
                OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "original_image",
                                          Ops::Base::ToString(imageDtype).c_str(), "FLOAT"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(yDtype != ge::DT_FLOAT,
                OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "y", Ops::Base::ToString(yDtype).c_str(), "FLOAT"),
                return ge::GRAPH_FAILED);

    // format约束：三者一致，且仅支持NCHW/NHWC
    OP_CHECK_IF(gradsFormat != imageFormat || gradsFormat != yFormat,
                OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON(
                    context->GetNodeName(), "grads, original_image and y",
                    (Ops::Base::ToString(gradsFormat) + ", " + Ops::Base::ToString(imageFormat) + " and " +
                     Ops::Base::ToString(yFormat))
                        .c_str(),
                    "The formats of inputs grads, original_image and output y must be the same"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        yFormat != ge::FORMAT_NCHW && yFormat != ge::FORMAT_NHWC,
        OP_LOGE_FOR_INVALID_FORMAT(context->GetNodeName(), "y", Ops::Base::ToString(yFormat).c_str(), "NCHW or NHWC"),
        return ge::GRAPH_FAILED);
    const bool isNHWC = (yFormat == ge::FORMAT_NHWC);
    const size_t cIdx = isNHWC ? C_DIM_IDX_NHWC : C_DIM_IDX_NCHW;

    // shape约束：4D；y与original_image同形（autograd语义）；grads与y的N/C维一致
    OP_CHECK_IF(gradsShape.GetDimNum() != DIM_LEN_4D || yShape.GetDimNum() != DIM_LEN_4D,
                OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
                    context->GetNodeName(), "grads and y",
                    (std::to_string(gradsShape.GetDimNum()) + " and " + std::to_string(yShape.GetDimNum())).c_str(),
                    "The shapes of input grads and output y must be 4D"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(originalImageShape != yShape,
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    context->GetNodeName(), "original_image and y",
                    (Ops::Base::ToString(originalImageShape) + " and " + Ops::Base::ToString(yShape)).c_str(),
                    "The shapes of original_image and y must be the same"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(gradsShape.GetDim(N_DIM_IDX) != yShape.GetDim(N_DIM_IDX),
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    context->GetNodeName(), "grads and y",
                    (Ops::Base::ToString(gradsShape) + " and " + Ops::Base::ToString(yShape)).c_str(),
                    "The N-dimension of input grads and output y must be the same"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(gradsShape.GetDim(cIdx) != yShape.GetDim(cIdx),
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    context->GetNodeName(), "grads and y",
                    (Ops::Base::ToString(gradsShape) + " and " + Ops::Base::ToString(yShape)).c_str(),
                    "The C-dimension of input grads and output y must be the same"),
                return ge::GRAPH_FAILED);

    const int64_t lenN = yShape.GetDim(N_DIM_IDX);
    int64_t lenC = 0;
    int64_t lenSrcH = 0;
    int64_t lenSrcW = 0;
    int64_t lenDesH = 0;
    int64_t lenDesW = 0;
    if (isNHWC) {
        lenC = yShape.GetDim(C_DIM_IDX_NHWC);
        lenSrcH = yShape.GetDim(H_DIM_IDX_NHWC);
        lenSrcW = yShape.GetDim(W_DIM_IDX_NHWC);
        lenDesH = gradsShape.GetDim(H_DIM_IDX_NHWC);
        lenDesW = gradsShape.GetDim(W_DIM_IDX_NHWC);
    } else {
        lenC = yShape.GetDim(C_DIM_IDX_NCHW);
        lenSrcH = yShape.GetDim(H_DIM_IDX_NCHW);
        lenSrcW = yShape.GetDim(W_DIM_IDX_NCHW);
        lenDesH = gradsShape.GetDim(H_DIM_IDX_NCHW);
        lenDesW = gradsShape.GetDim(W_DIM_IDX_NCHW);
    }
    OP_CHECK_IF(lenN < MIN_DIM_SIZE || lenC < MIN_DIM_SIZE || lenSrcH < MIN_DIM_SIZE || lenSrcW < MIN_DIM_SIZE ||
                    lenDesH < MIN_DIM_SIZE || lenDesW < MIN_DIM_SIZE,
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    context->GetNodeName(), "grads and y",
                    (Ops::Base::ToString(gradsShape) + " and " + Ops::Base::ToString(yShape)).c_str(),
                    "The N, C, H, W dimensions of grads and y must be greater than or equal to 1"),
                return ge::GRAPH_FAILED);

    // 3、读取并校验属性
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    bool alignCorners = false;
    bool halfPixelCenters = false;
    int64_t srcStartW = 0;
    int64_t dstStartW = 0;
    if (attrs->GetAttrNum() > ATTR_ALIGN_CORNERS_IDX) {
        alignCorners = *(attrs->GetAttrPointer<bool>(ATTR_ALIGN_CORNERS_IDX));
    }
    if (attrs->GetAttrNum() > ATTR_HALF_PIXEL_CENTERS_IDX) {
        halfPixelCenters = *(attrs->GetAttrPointer<bool>(ATTR_HALF_PIXEL_CENTERS_IDX));
    }
    OP_CHECK_IF(alignCorners && halfPixelCenters,
                OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                    context->GetNodeName(), "align_corners and half_pixel_centers", "true and true",
                    "The values of attributes align_corners and half_pixel_centers cannot be true at the same time"),
                return ge::GRAPH_FAILED);
    if (attrs->GetAttrNum() > ATTR_SRC_START_W_IDX) {
        srcStartW = *(attrs->GetAttrPointer<int64_t>(ATTR_SRC_START_W_IDX));
    }
    if (attrs->GetAttrNum() > ATTR_DST_START_W_IDX) {
        dstStartW = *(attrs->GetAttrPointer<int64_t>(ATTR_DST_START_W_IDX));
    }
    // size描述grads空间维、ori_image_size描述original_image空间维（动态shape运行期同步），
    // 长度必须为2；与实际shape不一致时以实际shape为准并告警。
    if (attrs->GetAttrNum() > ATTR_ORI_IMAGE_SIZE_IDX) {
        auto oriImageSize = attrs->GetAttrPointer<gert::ContinuousVector>(ATTR_ORI_IMAGE_SIZE_IDX);
        OP_CHECK_NULL_WITH_CONTEXT(context, oriImageSize);
        OP_CHECK_IF(oriImageSize->GetSize() != SIZE_LIST_NUM,
                    OP_LOGE_FOR_INVALID_LISTSIZE(context->GetNodeName(), "ori_image_size",
                                                 std::to_string(oriImageSize->GetSize()).c_str(), "2"),
                    return ge::GRAPH_FAILED);
        const int64_t* oriSizeData = reinterpret_cast<const int64_t*>(oriImageSize->GetData());
        OP_CHECK_NULL_WITH_CONTEXT(context, oriSizeData);
        OP_CHECK_IF(oriSizeData[0] != lenSrcH || oriSizeData[1] != lenSrcW,
                    OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                        context->GetNodeName(), "ori_image_size",
                        (std::to_string(oriSizeData[0]) + ", " + std::to_string(oriSizeData[1])).c_str(),
                        "The values of attribute ori_image_size must be the same as the spatial dims (H, W) of "
                        "original_image"),
                    return ge::GRAPH_FAILED);
    }
    if (attrs->GetAttrNum() > ATTR_SIZE_IDX) {
        auto size = attrs->GetAttrPointer<gert::ContinuousVector>(ATTR_SIZE_IDX);
        OP_CHECK_NULL_WITH_CONTEXT(context, size);
        OP_CHECK_IF(
            size->GetSize() != SIZE_LIST_NUM,
            OP_LOGE_FOR_INVALID_LISTSIZE(context->GetNodeName(), "size", std::to_string(size->GetSize()).c_str(), "2"),
            return ge::GRAPH_FAILED);
        const int64_t* sizeData = reinterpret_cast<const int64_t*>(size->GetData());
        OP_CHECK_NULL_WITH_CONTEXT(context, sizeData);
        OP_CHECK_IF(sizeData[0] != lenDesH || sizeData[1] != lenDesW,
                    OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                        context->GetNodeName(), "size",
                        (std::to_string(sizeData[0]) + ", " + std::to_string(sizeData[1])).c_str(),
                        "The values of attribute size must be the same as the spatial dims (H, W) of grads"),
                    return ge::GRAPH_FAILED);
    }

    // 4、计算scale（golden公式），填充tiling data。
    // host侧使用14字段TilingData视图经SaveToBuffer写入（不含kernel dataclass中吸收OPC
    // 8字节tilingKey前缀的dummy首字段）；设备侧tiling块为[key(8B)][本结构96B]
    float scaleH = 0.0f;
    float scaleW = 0.0f;
    float inverseScaleH = 0.0f;
    float inverseScaleW = 0.0f;
    GetScale(lenSrcH, lenDesH, alignCorners, scaleH, inverseScaleH);
    GetScale(lenSrcW, lenDesW, alignCorners, scaleW, inverseScaleW);
    int64_t numBaseH = 0;
    int64_t numStepH = 0;
    int64_t denH = 1;
    int64_t numBaseW = 0;
    int64_t numStepW = 0;
    int64_t denW = 1;
    // H轴无Sync偏移（shift=off=0）；W轴off=dstStartW、shift=srcStartW
    GetRational(lenSrcH, lenDesH, alignCorners, halfPixelCenters, 0, 0, numBaseH, numStepH, denH);
    GetRational(lenSrcW, lenDesW, alignCorners, halfPixelCenters, srcStartW, dstStartW, numBaseW, numStepW, denW);

    SyncResizeBilinearV2GradTilingData tilingData;
    tilingData.set_lenN(lenN);
    tilingData.set_lenC(lenC);
    tilingData.set_lenSrcH(lenSrcH);
    tilingData.set_lenSrcW(lenSrcW);
    tilingData.set_lenDesH(lenDesH);
    tilingData.set_lenDesW(lenDesW);
    tilingData.set_scaleH(scaleH);
    tilingData.set_scaleW(scaleW);
    tilingData.set_inverseScaleH(inverseScaleH);
    tilingData.set_inverseScaleW(inverseScaleW);
    tilingData.set_srcStartW(srcStartW);
    tilingData.set_dstStartW(dstStartW);
    tilingData.set_isNHWC(isNHWC ? 1 : 0);
    // halfPixel以int64标志传递（0/1），kernel内换算offset=0.5*halfPixel，
    // 使tiling结构体float字段成组（4个），不产生对齐padding
    tilingData.set_halfPixel(halfPixelCenters ? 1 : 0);
    tilingData.set_numBaseH(numBaseH);
    tilingData.set_numStepH(numStepH);
    tilingData.set_denH(denH);
    tilingData.set_numBaseW(numBaseW);
    tilingData.set_numStepW(numStepW);
    tilingData.set_denW(denW);

    auto rawTilingData = context->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context, rawTilingData);
    OP_CHECK_IF(rawTilingData->GetCapacity() < tilingData.GetDataSize(),
                OP_LOGE(context, "tiling capacity %zu is less than tiling data size %zu", rawTilingData->GetCapacity(),
                        tilingData.GetDataSize()),
                return ge::GRAPH_FAILED);
    tilingData.SaveToBuffer(rawTilingData->GetData(), rawTilingData->GetCapacity());
    rawTilingData->SetDataSize(tilingData.GetDataSize());

    // 5、设置block dim、tiling key与workspace
    // 输出元素按核连续切分：blockDim = min(coreNum, yTotal)，
    // kernel内以get_block_num()为stride再做核内线程分配，流核数限制不会漏元素
    const int64_t yTotal = lenN * lenC * lenSrcH * lenSrcW;
    const int64_t realCoreNum = std::min(yTotal, coreNum);
    OP_CHECK_IF(realCoreNum <= 0, OP_LOGE(context, "realCoreNum is %ld", realCoreNum), return ge::GRAPH_FAILED);
    context->SetBlockDim(realCoreNum);
    // TilingKey: Deterministic=1为唯一编译路径（packed值0），与op_kernel/sync_resize_bilinear_v2_grad.py中
    // SyncResizeBilinearV2GradTilingKey对应
    context->SetTilingKey(TILING_KEY_DETERMINE);
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = 0U; // 确定性gather全程无workspace

    OP_LOGI(context,
            "SyncResizeBilinearV2Grad tiling: coreNum %ld, realCoreNum %ld, shape [N%ld C%ld H%ld W%ld]"
            "->[H%ld W%ld], scaleH %f, scaleW %f, halfPixel %ld, srcStartW %ld, dstStartW %ld, isNHWC %ld",
            coreNum, realCoreNum, lenN, lenC, lenSrcH, lenSrcW, lenDesH, lenDesW, scaleH, scaleW,
            tilingData.get_halfPixel(), srcStartW, dstStartW, tilingData.get_isNHWC());
    return ge::GRAPH_SUCCESS;
}

/*!
 * \brief 解析SyncResizeBilinearV2Grad算子的编译信息（AIV核数）
 */
static ge::graphStatus TilingParseForSyncResizeBilinearV2Grad(gert::TilingParseContext* context)
{
    auto compileInfo = context->GetCompiledInfo<SyncResizeBilinearV2GradCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(compileInfo->coreNum <= 0, OP_LOGE(context, "get aiv core num failed."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口
IMPL_OP_OPTILING(SyncResizeBilinearV2Grad)
    .Tiling(SyncResizeBilinearV2GradTilingFunc)
    .TilingParse<SyncResizeBilinearV2GradCompileInfo>(TilingParseForSyncResizeBilinearV2Grad);
} // namespace optiling
