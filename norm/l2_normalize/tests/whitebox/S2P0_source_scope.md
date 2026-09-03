# 源码读取范围

> 严格遵守，禁止自行添加其他文件

## tiling

- P0: op_host/arch35/l2_normalize_tiling.cpp
- P1（P0 直接 include，key 组装/TilingData 结构所需）:
  - op_host/arch35/l2_normalize_tiling.h
  - op_kernel/arch35/l2_normalize_tiling_data.h
  - op_kernel/arch35/l2_normalize_tiling_key.h

## kernel

- P0: op_kernel/l2_normalize.cpp（ASCENDC_TPL 模板单入口，if constexpr (partition, mode) 分发 6 个 kernel 类）
- P1（P0 直接 include 的 kernel 类实现）:
  - op_kernel/arch35/l2_normalize_regbase_common.h
  - op_kernel/arch35/l2_normalize_regbase_elewise.h
  - op_kernel/arch35/l2_normalize_regbase_ar_full_load.h
  - op_kernel/arch35/l2_normalize_regbase_ar_split_d.h
  - op_kernel/arch35/l2_normalize_regbase_ara_strided.h
  - op_kernel/arch35/l2_normalize_regbase_multi_seg.h
  - op_kernel/arch35/l2_normalize_empty.h
- 构建证据: op_kernel/CMakeLists.txt

## 排除（禁止读取）

（无）

## 修正记录（Phase 1 Task A，2026-09-03）

- scout_k.py 将 op_kernel/l2_normalize.cpp 判为「Ascend910B 实现（非 arch35）」并排除。该判定与以下源码证据矛盾，予以修正：
  1. op_kernel/CMakeLists.txt:17 `add_kernel_sources(COMPUTE_UNITS ascend950 ...)` —— 该文件按 ascend950 编译；
  2. op_kernel/l2_normalize.cpp:28-36 include 全部 arch35 kernel 头（regbase_*.h / empty.h / tiling_key.h / tiling_data.h）；
  3. op_kernel/l2_normalize.cpp:38-39 `template <uint32_t partition, uint32_t mode> __global__ __aicore__ void l2_normalize(...)` —— ASCENDC_TPL 模板分发单入口，无任何 910B arch 守卫（grep 无 #if 分支）。
- S2P0_scout_k.json / S2P0_scout_k.md 保留原样（Phase 0 脚本产物），其 entries=0 / excluded 结论不采信；kernel 侧事实以本文件修正后的范围与 S2P1_path_config.json 的源码证据为准。
