=== TILING SCOUT REPORT ===

入口追踪路径:
  GlobalLpPoolTilingFunc::ComputeTiling (op_host/arch35/global_lp_pool_tiling_arch35.cpp)
    ├── 顺序调用: GetPlatformInfoFromCtx → GetShapeAttrsInfo → FusedAxis（设置 isEmptyA/isEmptyR 标志）
    ├── if (tc.isEmptyA || tc.isEmptyR): [空张量路径]
    │   ├── FillEmptyTilingData(ctx, tc, tc.isEmptyA)
    │   │   ├── if (isEmptyA): EMPTY_A — usedCoreNum=0，不启动 kernel
    │   │   └── else: EMPTY_R — 计算 identity 输出参数
    │   ├── SetTilingKey(1)  [isEmptyTensor=1, isTailR=0]
    │   └── SetBlockDim(usedCoreNum)
    └── else: [正常路径]
        ├── CalcAUbFactor → CalcRFromBudget → TryExpandA → CalcBufferSizes → CalcMultiCoreSplit
        ├── CheckCacheBufConstraint
        │   ├── if (rLoopCntTotal <= 1): 跳过（cacheCount=1 始终满足）
        │   └── else: 检查 cache 预算，超限时缩小 aUbFactor
        ├── SetAndPrintTilingData(ctx, tc)
        ├── SetTilingKey(2)  [isEmptyTensor=0, isTailR=1]
        └── SetBlockDim(usedCoreNum)
    外部函数: 无（所有分支判断均在 P0 内部完成）
    外部常量: 无（所有常量均为 P0 内部的 static constexpr）

P0（tiling 入口文件）:
  - op_host/arch35/global_lp_pool_tiling_arch35.cpp
    入口函数: GlobalLpPoolTilingFunc::ComputeTiling
    注册宏: IMPL_OP_OPTILING(GlobalLpPool).Tiling(...)
    文件行数: 591
    分支条件概要:
      - 空张量判断: if (tc.isEmptyA || tc.isEmptyR) — 由 FusedAxis() 根据 shape 设置标志
      - Cache 约束检查: CheckCacheBufConstraint() 内 if (cacheCount * perLayerBytes > cacheBudget) 触发缩小
      - 无 dtype 分支: 仅通过 GetDtypeSize() 获取类型大小用于计算，不参与分支
      - 无平台判断: 不涉及 IsRegbaseSocVersion 等平台判断函数
      - 无计算阈值分支: 不涉及 CeilDiv(...) > 阈值常量的外部比较
    调用的外部函数: Ops::Base::GetUbSize, Ops::Base::GetAivCoreNum, Ops::Base::GetUbBlockSize（框架内置 API，不追踪）
    引用的外部常量: 无（所有常量均为文件内 static constexpr）

P1（P0 引用的外部定义）:
  - op_host/arch35/global_lp_pool_tiling_arch35.h
    定义的符号: GlobalLpPoolTilingFunc 类声明
    参与分支判断: 否（仅类声明，无分支逻辑）
  - op_kernel/arch35/global_lp_pool_tiling_data.h
    定义的符号: GlobalLpPoolTilingData 结构体
    参与分支判断: 否（纯数据结构，无分支逻辑）
  - op_kernel/arch35/global_lp_pool_tiling_key.h
    定义的符号: ASCENDC_TPL_ARGS_DECL / ASCENDC_TPL_SEL（模板参数声明与选择）
    参与分支判断: 否（模板参数分派，反映分支结果，不参与分支判断）

P2（已排除）:
  - op_host/global_lp_pool_def.cpp
    排除原因: 算子注册/定义文件，不包含 tiling 逻辑
  - op_host/global_lp_pool_infershape.cpp
    排除原因: shape 推导文件，不包含 tiling 逻辑
  - op_kernel/global_lp_pool_apt.cpp
    排除原因: kernel 侧入口文件（含 REGISTER_TILING_DEFAULT），不包含 host 侧 tiling 分支逻辑
  - op_host/config/ascend950/global_lp_pool.json
    排除原因: 编译配置，不包含 tiling 逻辑
  - op_host/config/ascend950/global_lp_pool_binary.json
    排除原因: 编译配置，不包含 tiling 逻辑

平台过滤结论:
  目标平台: DAV_3510 (arch35)
  平台判断函数求值:
    - 无平台判断函数，无需求值
  分支可达性:
    - [可达] isEmptyA || isEmptyR 分支 → 当 A==0 或 R==0 时触发
    - [可达] 正常路径（else） → 当 A>0 且 R>0 时触发
    - [可达] CheckCacheBufConstraint 内分支 → 当 rLoopCntTotal>1 时检查 cache 预算
    - [不可达] 无不可达分支
  被排除的文件:
    - 无 platform_inactive 排除（arch35 匹配目标平台 arch_dir）
    - 无 apt/regbase 能力排除（目标平台无需此类能力检查）

间接引用（需 Scout-Verify 确认）:
  - 无（不使用 REGISTER_OPS_TILING_TEMPLATE / TilingRegistry 模式）
