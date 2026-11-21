=== KERNEL SCOUT REPORT ===

目标平台: DAV_3510 (__NPU_ARCH__=3510) (ASCEND950)

## 扫描基准线

  全量总计: 6 个文件
  有效（目标平台可达）: 1 个文件
  排除（目标平台不可达）: 5 个文件

## op.Init 可达 kernel 模板

  - flceg::FlcegGemmStage @ arch35/fused_linear_cross_entropy_loss_grad.cpp:122 (var=gemmStage) 条件: if constexpr (MODE == FLCEG_MODE_HIGH_PERF) {
  - flceg::FlcegVectorStage @ arch35/fused_linear_cross_entropy_loss_grad.cpp:129 (var=vecStage)
  - flceg::FlcegGemmStage @ arch35/fused_linear_cross_entropy_loss_grad.cpp:146 (var=gemmStage)
  - flceg::FlcegVectorStage @ arch35/fused_linear_cross_entropy_loss_grad.cpp:152 (var=vecStage)

## Kernel 入口信息

  [arch35/fused_linear_cross_entropy_loss_grad.cpp]
  优先级: P0 (kernel_entry)
  入口函数: fused_linear_cross_entropy_loss_grad@行94
  入口机制: if constexpr 模板分派，2 个分支
  dispatch 类型: C_constexpr

## 排除文件（目标平台不可达）

  - fused_linear_cross_entropy_loss_grad.cpp
    优先级: P2
    排除原因: Ascend910B 实现（非 arch35），目标 Ascend950 不可达
    key 数量: 2

  - arch35/flceg_stage_gemm.h
    优先级: P2
    排除原因: included but no reachable kernel template match
    key 数量: 0
    include 来源: arch35/fused_linear_cross_entropy_loss_grad.cpp

  - arch35/flceg_stage_vector.h
    优先级: P2
    排除原因: included but no reachable kernel template match
    key 数量: 0
    include 来源: arch35/fused_linear_cross_entropy_loss_grad.cpp

  - arch35/flceg_tiling_data.h
    优先级: P2
    排除原因: included but no reachable kernel template match
    key 数量: 0
    include 来源: arch35/fused_linear_cross_entropy_loss_grad.cpp

  - arch35/flceg_tiling_key.h
    优先级: P2
    排除原因: included but no reachable kernel template match
    key 数量: 0
    include 来源: arch35/fused_linear_cross_entropy_loss_grad.cpp

## 交叉验证

  提取 key 条目数: 0
  Grep 计数: 0
  结果: 一致 ✓
