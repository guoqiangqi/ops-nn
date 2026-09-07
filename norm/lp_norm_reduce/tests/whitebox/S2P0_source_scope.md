# 源码读取范围

> 严格遵守，禁止自行添加其他文件

## tiling

- P0: op_host/arch35/lp_norm_reduce_tiling_arch35.cpp
- P1（P0 直接 include，key 组装 / 分支编码所需，Phase 1 Task A 修正补充）:
  - op_kernel/arch35/lp_norm_reduce_tiling_key.h
  - op_kernel/arch35/lp_norm_reduce_dag.h

## kernel

- P0: op_kernel/lp_norm_reduce_apt.cpp — dispatch 块（0 条 key, pattern=C_constexpr）
- 总计 0 条 key

## 排除（禁止读取）

（无）

## 修正记录（Phase 1 Task A，2026-09-06）

1. **P1 补充（tiling）**：scout 未跟踪 P0 的 include 链。`lp_norm_reduce_tiling_key.h`（TilingKey
   组成注释 L16-21、ASCENDC_TPL_ARGS_DECL L31-32）与 `lp_norm_reduce_dag.h`（TEMPLATE_P0..P_OTHER
   常量 L35-41、7 分支 DAG 结构）均为两个 P0 文件直接 include 的**算子自有头文件**，属 A 类深读
   第一优先级「Tiling key 组装点」所需，补充为 P1（先例：L2Normalize source_scope 将
   tiling_key.h 列为 P1「key 组装/TilingData 结构所需」）。
2. **kernel 0-key 判定修正**：scout_k 原判 0 条 key。实际 dispatch 形态为 atvoss ReduceSch 的
   ASCENDC_TPL 模板参数 if constexpr（lp_norm_reduce_apt.cpp:53-103），key 选择子为 TemplateNum
   （0..6），scout 的 .cpp 启发式扫描不覆盖该形态。已按源码证据将 7 个模板分派分支补录进
   S2P0_scout_k.json/md（附修正记录），详见 S2P0_scout_k.md「修正记录」。
3. **框架头按需溯源（仅 key 组装宏语义，无路径逻辑驻留）**：为确认 `GEN_REDUCE_TILING_KEY`
   （tiling L76）宏展开与 TilingKey 位编码，读取了框架头
   `atvoss/reduce/reduce_tiling.h`（GEN_REDUCE_TILING_KEY 宏定义 L503：
   GET_TPL_TILING_KEY(isContiguous, batchInvariant, patternID, loopARCount, loopInnerARCount, ...)）
   与 `atvoss/reduce/reduce_tiling_key_decl_batch_invariant.h`（REDUCE_TPL_KEY_DECL_BATCH_INVARIANT
   五分量声明）。运行时 key 位布局另经 tests/reports/ttk_kernel_iter3_result.csv 的 bin_tiling_key
   实测交叉验证（TemplateNum 占 bit[26:30)）。
