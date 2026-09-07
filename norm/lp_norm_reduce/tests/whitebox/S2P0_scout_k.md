=== KERNEL SCOUT REPORT ===

目标平台: DAV_3510 (__NPU_ARCH__=3510) (ASCEND950)

## 扫描基准线

  全量总计: 1 个文件
  有效（目标平台可达）: 1 个文件
  排除（目标平台不可达）: 0 个文件

## Kernel 入口信息

  [lp_norm_reduce_apt.cpp]
  入口函数: lp_norm_reduce@行54
  入口机制: if constexpr 模板分派，7 个分支
  dispatch 类型: C_constexpr

  - op_kernel/lp_norm_reduce_apt.cpp（atvoss ReduceSch 模板入口, :53-54）
    - key 0 (TEMPLATE_P0)     p==0            → ReduceSch<..., LpNormReduceP0Dag<DTYPE_X, float, DTYPE_Y>::OpDag>     (:63)
    - key 1 (TEMPLATE_P1)     p==1            → ReduceSch<..., LpNormReduceP1Dag<DTYPE_X, float, DTYPE_Y>::OpDag>     (:68)
    - key 2 (TEMPLATE_P2)     p==2（默认）    → ReduceSch<..., LpNormReduceP2Dag<DTYPE_X, float, DTYPE_Y>::OpDag>     (:73)
    - key 3 (TEMPLATE_P3)     p==3            → ReduceSch<..., LpNormReduceP3Dag<DTYPE_X, float, DTYPE_Y>::OpDag>     (:78)
    - key 4 (TEMPLATE_P_NINF) p==INT_MIN      → ReduceSch<..., LpNormReducePNInfDag<DTYPE_X, promoteDtype, DTYPE_Y>>  (:83)
    - key 5 (TEMPLATE_P_INF)  p==INT_MAX      → ReduceSch<..., LpNormReducePInfDag<DTYPE_X, promoteDtype, DTYPE_Y>>   (:90)
    - key 6 (TEMPLATE_P_OTHER) p==其他整数    → ReduceSch<..., LpNormReducePOtherDag<DTYPE_X, float, DTYPE_Y>::OpDag> (:97)

  TilingKey 编码: 框架 pattern 低 26 位（IsContiguous/BatchInvariant/PatternID/LoopARCount/LoopInnerARCount）
  | TemplateNum<<26（4bit，0..6，lp_norm_reduce_dag.h:35-41）；dtype 不进 TilingKey（per-dtype binary 分派）。

## 修正记录（Phase 1 Task A，2026-09-06）

  scout_k.py 的 .cpp 启发式扫描（TILING_KEY_IS / TILING_KEY_VAR / REGISTER_TILING 模式）不覆盖
  atvoss ReduceSch 框架的 ASCENDC_TPL 模板参数 if constexpr 分派形态，原输出 0 key
  （entries[0].keys=[]、active_key_count=0、entry_functions.is_template=false）。
  依据以下源码证据修正（详见 S2P0_scout_k.json "correction" 节与 S2P0_source_scope.md 修正记录）：
  1. op_kernel/lp_norm_reduce_apt.cpp:53-54 `template <REDUCE_TPL_PARAM, uint32_t TemplateNum>
     __global__ __aicore__ void lp_norm_reduce(...)` —— ASCENDC_TPL 模板分发入口；
  2. op_kernel/lp_norm_reduce_apt.cpp:63-103 `if constexpr (TemplateNum == TEMPLATE_*)` 7 分支；
  3. op_kernel/arch35/lp_norm_reduce_dag.h:35-41 TEMPLATE_P0=0 … TEMPLATE_P_NINF=4 / TEMPLATE_P_INF=5 /
     TEMPLATE_P_OTHER=6；
  4. 运行时实测（tests/reports/ttk_kernel_iter3_result.csv bin_tiling_key）：p=0→0x1、p=1→0x4000001、
     p=2→0x800282d、p=3→0xc002991、p=INT_MIN→0x10002991、p=INT_MAX→0x14002991、p=4/-1/-2→0x1800xxxx，
     TemplateNum 恒占 bit[26:30)；同 p 同 shape 跨 dtype key 一致（dtype 不进 key）。
  key 值语义：TemplateNum 分量（op 侧 tiling 唯一控制的 TilingKey 选择子）。

## 交叉验证

  提取 key 条目数: 7
  Grep 计数: 7
  结果: 一致 ✓
