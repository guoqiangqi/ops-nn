/**
 * =============================================================================
 * ops-nn/optim/lstm_block_cell_grad/op_kernel/arch35/lstm_block_cell_grad_struct.h
 * =============================================================================
 * Role: Ascend C template parameter (TPL) declarations for LSTMBlockCellGrad
 *        on arch35 — the tilingKey template-parameter entry dispatch
 *        declaration (proto.md §3 / TilingKey.md「TPL_SEL 组合表」).
 *
 *        Two TPL parameters drive the inner (tilingKey) enumeration:
 *          - DTYPE (UINT, 2 bit, bit[0..1]): OpDef-registered dtype combo
 *            index (值=下标): 0 = float32 (组合 1), 1 = float16 (组合 2);
 *            enum values 2/3 are outside the table → INVALID_TILING_KEY
 *            (reserved encodings).
 *          - USE_PEEPHOLE (BOOL, 1 bit, bit[2]): the use_peephole attr.
 *
 *        ASCENDC_TPL_SEL enumerates all 4 legal combinations; the encoded
 *        tilingKey of each row is the sub-kernel suffix `_N`:
 *          (FP32, false) → 0    (FP32, true) → 4
 *          (FP16, false) → 1    (FP16, true) → 5
 *        i.e. the four instances {0, 1, 4, 5} (no design gaps: every combo is
 *        a legal spec combination, TilingKey.md).
 *
 *        Outer dtype enumeration (one .o per OpDef dtype) × inner 4 TPL rows
 *        ⇒ 2 .o × 4 sub-kernels (DevView.md「编译二重枚举与完成判据」).
 *
 * Operator name variants:
 *   - PascalCase:   LSTMBlockCellGrad  (ASCENDC_TPL_ARGS_DECL first argument)
 *   - snake_case:   lstm_block_cell_grad
 *   - UPPER_SNAKE:  LSTM_BLOCK_CELL_GRAD
 *   - camelCase:    lstmBlockCellGrad
 * =============================================================================
 */

#ifndef LSTM_BLOCK_CELL_GRAD_STRUCT_H_
#define LSTM_BLOCK_CELL_GRAD_STRUCT_H_

// template_argument.h: provides ASCENDC_TPL_ARGS_DECL / ASCENDC_TPL_UINT_DECL /
// ASCENDC_TPL_BOOL_DECL / ASCENDC_TPL_SEL / GET_TPL_TILING_KEY.
#include "ascendc/host_api/tiling/template_argument.h"

// DTYPE 枚举表逐值取自 OpDef 注册的 dtype 组合（.DataType({DT_FLOAT, DT_FLOAT16})，
// 即 spec.yaml dtype_policy.supported_combinations 组合 1/2；无 BF16）；枚举值与表内
// 下标一致（值=下标，TilingKey.md「位编码」）。
#define LSTM_BLOCK_CELL_GRAD_DTYPE_FP32 0   // ge::DT_FLOAT    —— 组合 1：float32（全 21 张量 float32）
#define LSTM_BLOCK_CELL_GRAD_DTYPE_FP16 1   // ge::DT_FLOAT16  —— 组合 2：float16（全 21 张量 float16）

// 参数 1 DTYPE：UINT 枚举（2 值，位宽 2 bit 占 bit[0..1]，def 驱动 dtype 位段；
//               枚举值 2/3 在表外 → INVALID_TILING_KEY，即编码空间保留值）
// 参数 2 USE_PEEPHOLE：BOOL（1 bit，占 bit[2]），窥孔模式（spec.yaml attributes.use_peephole）
// —— 入口模板参数与 tilingKey 位段一一对应且顺序一致（proto.md §3）。
ASCENDC_TPL_ARGS_DECL(LSTMBlockCellGrad,
    ASCENDC_TPL_UINT_DECL(DTYPE, 2, ASCENDC_TPL_UI_LIST,
        LSTM_BLOCK_CELL_GRAD_DTYPE_FP32, LSTM_BLOCK_CELL_GRAD_DTYPE_FP16),
    ASCENDC_TPL_BOOL_DECL(USE_PEEPHOLE, 0, 1));

// 4 个组合全部实例化（2 dtype × 2 peephole，均为 spec 合法组合，无设计性空位）；
// 每行编码出的 tilingKey：_0 / _4 / _1 / _5（sub-kernel 后缀）。
ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(DTYPE, ASCENDC_TPL_UI_LIST, LSTM_BLOCK_CELL_GRAD_DTYPE_FP32),
                         ASCENDC_TPL_BOOL_SEL(USE_PEEPHOLE, 0)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(DTYPE, ASCENDC_TPL_UI_LIST, LSTM_BLOCK_CELL_GRAD_DTYPE_FP32),
                         ASCENDC_TPL_BOOL_SEL(USE_PEEPHOLE, 1)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(DTYPE, ASCENDC_TPL_UI_LIST, LSTM_BLOCK_CELL_GRAD_DTYPE_FP16),
                         ASCENDC_TPL_BOOL_SEL(USE_PEEPHOLE, 0)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(DTYPE, ASCENDC_TPL_UI_LIST, LSTM_BLOCK_CELL_GRAD_DTYPE_FP16),
                         ASCENDC_TPL_BOOL_SEL(USE_PEEPHOLE, 1)));

#endif // LSTM_BLOCK_CELL_GRAD_STRUCT_H_
