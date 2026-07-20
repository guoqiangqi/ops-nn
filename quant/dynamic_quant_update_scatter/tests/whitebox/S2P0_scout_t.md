=== TILING SCOUT REPORT ===

目标平台: DAV_3510 (ASCEND950)

## 扫描基准线

  全量总计: 2 个文件
  有效（目标平台可达）: 2 个文件
  排除（目标平台不可达）: 0 个文件

## P0 (入口文件)

  P0: op_host/dynamic_quant_update_scatter_tiling.cpp

  注册宏: IMPL_OP_OPTILING (DynamicQuantUpdateScatter)
  入口函数: TilingForDynamicQuantUpdateScatter
  定义位置: op_host/dynamic_quant_update_scatter_tiling.cpp:752（P0 同文件）
  key 设置: SetTilingKey
  平台分支: 有（IsRegbaseSocVersion@行789）

## P1 (候选文件)

  P1: op_host/dynamic_quant_update_scatter_tiling.h
  P1: op_host/dynamic_quant_update_scatter_tiling_arch35.cpp
  P1: op_host/dynamic_quant_update_scatter_tiling_arch35.h

## P2 (排除文件)

  （无）
