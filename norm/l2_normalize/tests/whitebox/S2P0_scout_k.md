=== KERNEL SCOUT REPORT ===

目标平台: DAV_3510 (__NPU_ARCH__=3510) (ASCEND950)

## 扫描基准线

  全量总计: 1 个文件
  有效（目标平台可达）: 1 个文件
  排除（目标平台不可达）: 0 个文件

## Kernel 入口信息

  - op_kernel/l2_normalize.cpp（ASCENDC_TPL 模板单入口, :38-39）
    - key 256   ELEWISE     → L2Normalize::ElewiseNorm<DTYPE_X>   (:45)
    - key 1     EMPTY       → L2Normalize::L2NormalizeEmpty        (:53)
    - key 513   AR_FULLLOAD → L2Normalize::ArFullLoad<DTYPE_X>     (:57)
    - key 769   AR_SPLIT_D  → L2Normalize::ArSplitD<DTYPE_X>      (:61)
    - key 1025  ARA_STRIDED → L2Normalize::AraStrided<DTYPE_X>    (:65)
    - key 1281  MULTI_SEG   → L2Normalize::MultiSeg<DTYPE_X>      (:69)

  TilingKey 编码: partition_idx | (mode_idx << 8)（ASCENDC_TPL UINT 索引编码）。

## 修正记录（Phase 1 Task A，2026-09-03）

  scout_k.py 原输出将 l2_normalize.cpp 判为「Ascend910B 实现（非 arch35）」排除（valid=0, entries=0）。
  该判定与源码证据矛盾，已修正（详见 S2P0_scout_k.json "correction" 节与 S2P0_source_scope.md）：
  1. op_kernel/CMakeLists.txt:17 `add_kernel_sources(COMPUTE_UNITS ascend950 ...)`；
  2. l2_normalize.cpp:28-36 include 全部 arch35 kernel 头（regbase_*.h / empty.h）；
  3. l2_normalize.cpp:38-39 模板入口无任何 910B arch 守卫。
  本算子 dispatch 形态为 ASCENDC_TPL 模板参数 if constexpr（legacy TILING_KEY_IS 被禁用），
  scout_k 的 .cpp 启发式扫描未覆盖该形态。

## 交叉验证

  提取 key 条目数: 6
  Grep 计数: 6
  结果: 一致 ✓
