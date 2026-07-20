=== KERNEL SCOUT REPORT ===

目标平台: DAV_3510 (__NPU_ARCH__=3510) (ASCEND950)

## 扫描基准线

  全量总计: 2 个文件
  有效（目标平台可达）: 1 个文件
  排除（目标平台不可达）: 1 个文件

## Kernel 入口信息

  [arch35/dynamic_quant_update_scatter.cpp]
  入口函数: dynamic_quant_update_scatter@行23
  入口机制: 单 kernel 入口，无 dispatch 分支
  dispatch 类型: C

## 排除文件（目标平台不可达）

  - dynamic_quant_update_scatter.cpp
    排除原因: Ascend910B 实现（非 arch35），目标 Ascend950 不可达
    key 数量: 7

## 交叉验证

  提取 key 条目数: 0
  Grep 计数: 0
  结果: 一致 ✓
