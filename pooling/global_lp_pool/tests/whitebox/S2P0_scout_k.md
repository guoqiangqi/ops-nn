=== KERNEL SCOUT REPORT ===

目标平台: DAV_3510 (Ascend950PR)

扫描基准线 (Step 1):
  op_kernel/global_lp_pool_apt.cpp: 0 个 TILING_KEY_IS
  op_kernel/arch35/global_lp_pool_kernel.h: 0 个 TILING_KEY_IS
  op_kernel/arch35/global_lp_pool_tiling_data.h: 0 个 TILING_KEY_IS
  op_kernel/arch35/global_lp_pool_tiling_key.h: 0 个 TILING_KEY_IS
  op_kernel/arch35/global_lp_pool_empty.h: 0 个 TILING_KEY_IS
  全量总计: 0 个
  有效（目标平台可达）: 0 个
  排除（目标平台不可达）: 0 个

Dispatch 模式: F
dispatch_mode: none
key_count: 0

Pattern F（无 TILING_KEY_IS dispatch 的算子）:
  - op_kernel/global_lp_pool_apt.cpp
    dispatch_mode: none
    key_count: 0
    说明:
      无 TILING_KEY_IS 显式 dispatch 链。kernel 入口为单模板函数
      `global_lp_pool<bool isEmptyTensor, bool isTailR>`，框架通过
      ASCENDC_TPL_SEL 机制完成模板参数选择。
    入口位置:
      - __global__ __aicore__ void global_lp_pool(..., ); 行 14
      - ASCENDC_TPL_SEL 定义: op_kernel/arch35/global_lp_pool_tiling_key.h:13
    模板参数:
      - isEmptyTensor (bool): 0=normal AR pattern, 1=empty tensor
      - isTailR (bool): 0, 1
      - DTYPE_X: 由框架自动按输入 dtype 注入
    注册方式:
      ASCENDC_TPL_ARGS_DECL / ASCENDC_TPL_SEL / ASCENDC_TPL_ARGS_SEL
      (AscendC 框架层 TPL 调度，非 TILING_KEY_IS 手写 dispatch)

P0（目标平台可达）:
  - 无（无 TILING_KEY_IS 条目）

排除（目标平台不可达）:
  - 无

P1（语义常量定义）:
  - 无（无 TILING_KEY_IS，无语义常量 key）
