/* ada_layer_norm_v3.cpp — Kernel 入口注册（apt entry，Phase 5 developer 产物）
 *
 * 复合算子 ada_layer_norm_v3（OP_TYPE=AdaLayerNormV3）｜ class=broadcast+reduce（reduce-first）
 * 平台：Ascend 950PR / arch35（DAV_3510）。
 *
 * ⚠️ 硬约束：
 *   - 文件名 == ada_layer_norm_v3.cpp（op_kernel/CMakeLists KERNEL_FILE）。
 *   - __global__ 入口函数名 == snake(AdaLayerNormV3) = ada_layer_norm_v3（opc 据 OP_TYPE 定位入口）。
 *   - REGISTER_NONE_TILING + KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)（纯 Vector 算子；
 *     多 RANK/RSTATE 分档下多次 GET_TILING_DATA_WITH_STRUCT 须 NONE_TILING 防 EB0500，trap-013/H8/H12）。
 *
 * 模板参数（与 arch35/ada_layer_norm_v3_struct.h ASCENDC_TPL_ARGS_DECL 同名同序）：
 *   - templateType / isEmptyTensor / isTailR：TilingKey 三 TPL_BOOL（RSTATE 复合 5 态承载）。
 *   - DTYPE_X：输入 dtype（框架按 fp32/fp16/bf16 自动实例化）。
 *   - RANK 维：C++ 模板 kRank（TilingData<4>/<8> 分档；host 据 rankKey 选 binary）。
 *   BINARY = RANK(2) × DTYPE(3) × RSTATE(5) = 30（design/04-tiling.md）。
 */
#include "kernel_operator.h"
#include "arch35/ada_layer_norm_v3_tiling_struct.h"
#include "arch35/ada_layer_norm_v3_kernel.h"
#include "arch35/ada_layer_norm_v3_struct.h"

// RANK 模板别名（H8/H12：模板宏调用必有 using 别名；TilingData<4>/<8> 两份独立类型）。
using AdaTilingData4 = AdaLayerNormV3TilingData<4>;   // RANK = 4 档（≈120 int64）
using AdaTilingData8 = AdaLayerNormV3TilingData<8>;   // RANK = 8 档（≈228 int64）

template <bool templateType, bool isEmptyTensor, bool isTailR>
__global__ __aicore__ void ada_layer_norm_v3(
    GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR scale, GM_ADDR shift,
    GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_NONE_TILING;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    // RANK 分档：host 据归一化后 rank(x) 选 kRank=4/8 binary。此处用 RANK=8 实例化（覆盖 rank≤8 上界，
    //   <4> 档由 host 在 rankKey==4 时选编译产物；两份均由框架按 binary.json 生成）。
    GET_TILING_DATA_WITH_STRUCT(AdaTilingData8, td, tiling);

    if constexpr (isEmptyTensor) {
        // 空 tensor：out = ((0-0)/sqrt(eps)*w+b)*(1+scale)+shift 退化；host 已 InferShape 拦空，
        //   kernel 走 normal 路径的 empty 分支（usedCoreNum=0 → 全核早退，零操作）。
        NsAdaLayerNormV3::AdaLayerNormV3Kernel<DTYPE_X, false, 8> op;
        op.Init(x, weight, bias, scale, shift, y, &td);
        op.Process();
        (void)workspace;
    } else if constexpr (templateType) {
        // group 模板：A×R 2D 分核 Phase1 写 workspace + SyncAll + Phase2 二次 reduce。
        NsAdaLayerNormV3::AdaLayerNormV3Kernel<DTYPE_X, isTailR, 8> op;
        op.InitGroup(x, weight, bias, scale, shift, y, workspace, &td);
        op.ProcessGroup();
    } else {
        // normal 主路径：只切 A，fused-A 线性分核（Pattern=AR，isTailR 恒 true）。
        NsAdaLayerNormV3::AdaLayerNormV3Kernel<DTYPE_X, isTailR, 8> op;
        op.Init(x, weight, bias, scale, shift, y, &td);
        op.Process();
        (void)workspace;
    }
}
