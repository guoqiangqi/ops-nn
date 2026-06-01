/*
 * gemma_rms_norm_cust.cpp
 *
 * Phase 5 deliverable — Kernel 入口（__global__ __aicore__）。
 *
 * H8 / trap-013：REGISTER_NONE_TILING + KERNEL_TASK_TYPE_DEFAULT
 * （broadcast 类 reduce 类双合约必选；REGISTER_TILING_DEFAULT 每 cpp 仅一次会冲突）。
 *
 * H12 / H2：TilingKey 通过 isTailR (1=AR / 0=ARA) 单 bool；RANK={4,8} 模板分档
 *           走 if constexpr 双 binary（不进 TilingKey）。
 *
 * trap-019：DTYPE 别名 = DTYPE_<TO_UPPER(OpDef Input(0) 名)>。
 *           OpDef Input(0).name = "x" → 使用 DTYPE_X（框架注入）。
 */
#include "kernel_operator.h"

#include "arch35/gemma_rms_norm_cust_tiling_struct.h"
#include "arch35/gemma_rms_norm_cust_struct.h"
#include "arch35/gemma_rms_norm_cust_kernel.h"

using TilingData4 = GemmaRmsNormCustTilingData<4>;
using TilingData8 = GemmaRmsNormCustTilingData<8>;

// Phase 5 v4：双维度模板入口 RANK × IS_TAIL_R
//   - RANK ∈ {4, 8}：由 host op_kernel/arch35/gemma_rms_norm_cust_struct.h 中
//                    ASCENDC_TPL_UINT_DECL(RANK, ...) 第一维注入
//   - IS_TAIL_R ∈ {0, 1}：由 ASCENDC_TPL_BOOL_DECL(isTailR, ...) 第二维注入
//   opc 据 TPL_SEL 表生成 4 份 binary：{RANK, IS_TAIL_R}
//                                       × {(4,0),(4,1),(8,0),(8,1)}
template <int64_t RANK, bool IS_TAIL_R>
__global__ __aicore__ void gemma_rms_norm_cust(
    GM_ADDR x, GM_ADDR gamma,
    GM_ADDR y, GM_ADDR rstd,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_NONE_TILING;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    GM_ADDR ins[gemma_rms_norm_cust_kn::kMaxInputSlots]   = {x, gamma};
    GM_ADDR outs[gemma_rms_norm_cust_kn::kMaxOutputSlots] = {y, rstd};

    if constexpr (RANK == gemma_rms_norm_cust_kn::kRankTemplateSmall) {
        GET_TILING_DATA_WITH_STRUCT(TilingData4, td, tiling);
        // EMPTY_A 入口 fast-return（无 UB 分配后副作用：Init 仍执行 InitBuffer，
        // 但 Process 内 isEmptyA != 0 立即 return）
        gemma_rms_norm_cust_kn::GemmaRmsNormCustKernel<DTYPE_X, 4, IS_TAIL_R> kn;
        kn.Init(ins, outs, &td);
        kn.Process();
    } else {
        GET_TILING_DATA_WITH_STRUCT(TilingData8, td, tiling);
        gemma_rms_norm_cust_kn::GemmaRmsNormCustKernel<DTYPE_X, 8, IS_TAIL_R> kn;
        kn.Init(ins, outs, &td);
        kn.Process();
    }
}

// =====================================================================
// Fix-D：删除显式实例化语句
// 原写法 `template __global__ __aicore__ void gemma_rms_norm_cust<4>(...);`
// 与 opc 工具的 `#define __global__ inline` 注入冲突，触发
// "explicit instantiation cannot be 'inline'" 编译错误。
// 改用 opc 通过 ASCENDC_TPL_SEL 表自动生成各档 binary（参 adam_cust apt.cpp）。
// =====================================================================
