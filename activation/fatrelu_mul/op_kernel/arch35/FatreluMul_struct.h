// =============================================================================
// fatrelu_mul_package/op_kernel/arch35/FatreluMul_struct.h
// =============================================================================
//
// ROLE: FatreluMul TilingKey 模板参数（ASCENDC_TPL_*）声明与实例化选择。
//   本文件与 docs/fatrelu_mul/design/TilingKey.md「TilingKey C++ 结构定义」
//   逐字一致（DevView.md「工程目录结构」：FatreluMul_struct.h = TilingKey.md，
//   逐字一致），是 tilingKey 位编码的唯一事实源：
//     - host 侧（fatrelu_mul_tiling_arch35.cpp TilingFunc）经
//       GET_TPL_TILING_KEY(FATRELUMUL_PATH_SMALL_TAIL / FATRELUMUL_PATH_BIG_TAIL)
//       设置 tilingKey（BranchRoute.md 判定顺序：空 Tensor 短路 → 判界
//       halfDim vs tileElems）；
//     - kernel 侧（fatrelu_mul_apt.cpp）按 ASCENDC_TPL_SEL 每行一个 ARGS_SEL
//       实例化 sub-kernel（后缀 _0 / _1 = tilingKey 位编码值），dtype 由构建
//       系统按 OpDef DataType 外层枚举（3 个 .o），不占 tilingKey 位。
//
// CONTENTS:
//   - FATRELUMUL_PATH_SMALL_TAIL = 0（行打包路径：空 Tensor 短路 或 0 < d ≤ tileElems）
//   - FATRELUMUL_PATH_BIG_TAIL   = 1（行分段路径：d > tileElems）
//   - ASCENDC_TPL_ARGS_DECL(FatreluMul, ASCENDC_TPL_UINT_DECL(PATH, ...))
//   - ASCENDC_TPL_SEL(...)  — 每行一个 ARGS_SEL，两组合均实例化（无空位）
//
// OPERATOR NAME VARIANTS:
//   PascalCase   : FatreluMul   — ASCENDC_TPL_ARGS_DECL 第一参数（生成代码前缀）
//   文件名前缀    : FatreluMul_  — DevView.md「命名规范」
//   UPPER        : FATRELUMUL   — 宏名 / 头文件守卫 / TPL 路径常量前缀
//
// =============================================================================

// FatreluMul TilingKey 模板参数 —— 行模型双路径（small-tail 行打包 / big-tail 行分段）
// 落位：op_kernel/arch35/FatreluMul_struct.h（与 DevView.md 工程结构一致）
#ifndef FATRELUMUL_STRUCT_H_
#define FATRELUMUL_STRUCT_H_
#include "ascendc/host_api/tiling/template_argument.h"

// 路径常量：取值仅作 TPL 枚举标识。
// tilingKey 位编码取「值在 DECL 枚举列表中的下标」，非常量值本身
// （GET_TPL_TILING_KEY 位编码规则：UINT 参数按下标编码占 bitWidth 位，见 ascendc-build-system skill
//   references/tiling-key-encoding.md）：
//   GET_TPL_TILING_KEY(FATRELUMUL_PATH_SMALL_TAIL) → 下标 0 → tilingKey = 0 → sub-kernel 后缀 _0
//   GET_TPL_TILING_KEY(FATRELUMUL_PATH_BIG_TAIL)   → 下标 1 → tilingKey = 1 → sub-kernel 后缀 _1
#define FATRELUMUL_PATH_SMALL_TAIL 0   // 行打包路径：空 Tensor 短路 或 0 < d ≤ tileElems
#define FATRELUMUL_PATH_BIG_TAIL   1   // 行分段路径：d > tileElems

// 模板参数声明：单 UINT 参数 PATH，位宽 1 bit（2^1 ≥ 2 个枚举值），可选 {0, 1}
// （bitWidth 须 ≥ 1：asc_op_compile_base template_tiling.py check_bit_width_valid 拒绝 0；
//   下标编码下 1 bit 即覆盖两枚举值，tilingKey 仍为 0 / 1）
ASCENDC_TPL_ARGS_DECL(FatreluMul,
    ASCENDC_TPL_UINT_DECL(PATH, 1, ASCENDC_TPL_UI_LIST,
        FATRELUMUL_PATH_SMALL_TAIL, FATRELUMUL_PATH_BIG_TAIL)
);

// 实例化选择：每行一个 ARGS_SEL → 各生成一个 sub-kernel（无空位，两组合均有意义）
ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(PATH, ASCENDC_TPL_UI_LIST, FATRELUMUL_PATH_SMALL_TAIL)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(PATH, ASCENDC_TPL_UI_LIST, FATRELUMUL_PATH_BIG_TAIL))
);
#endif
