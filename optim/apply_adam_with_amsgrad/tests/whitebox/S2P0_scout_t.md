=== TILING SCOUT REPORT ===

目标平台: DAV_3510 (ASCEND950)

## 扫描基准线

  全量总计: 1 个文件
  有效（目标平台可达）: 1 个文件
  排除（目标平台不可达）: 0 个文件

## P0 (入口文件)

  P0: op_host/arch35/apply_adam_with_amsgrad_tiling_arch35.cpp

  注册宏: IMPL_OP_OPTILING (ApplyAdamWithAmsgrad)
  入口函数: ApplyAdamWithAmsgradTilingFunc
  定义位置: op_host/arch35/apply_adam_with_amsgrad_tiling_arch35.cpp:217（P0 同文件）
  平台分支: 有（ASCENDC_TPL_SEL_PARAM@行246）

## P1 (候选文件)

  P1: op_kernel/arch35/apply_adam_with_amsgrad_tiling_data.h
  P1: op_kernel/arch35/apply_adam_with_amsgrad_tiling_key.h

## P2 (排除文件)

  （无）
