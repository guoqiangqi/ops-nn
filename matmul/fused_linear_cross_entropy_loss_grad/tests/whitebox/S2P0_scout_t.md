=== TILING SCOUT REPORT ===

目标平台: DAV_3510 (ASCEND950)

## 扫描基准线

  全量总计: 2 个文件
  有效（目标平台可达）: 2 个文件
  排除（目标平台不可达）: 0 个文件

## P0 (入口文件)

  P0: op_host/fused_linear_cross_entropy_loss_grad_tiling.cpp

  注册宏: IMPL_OP_OPTILING (FusedLinearCrossEntropyLossGrad)
  入口函数: FusedLinearCrossEntropyLossGradTilingFunc
  定义位置: op_host/fused_linear_cross_entropy_loss_grad_tiling.cpp:585（P0 同文件）
  key 设置: SetTilingKey
  平台分支: 无

## P1 (候选文件)

  P1: op_host/arch35/fused_linear_cross_entropy_loss_grad_tiling_arch35.cpp

## P2 (排除文件)

  （无）
