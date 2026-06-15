=== TILING SCOUT REPORT ===

算子: apply_ftrl (OpType: ApplyFtrl)
范式: Elementwise
目标平台: Ascend910B(DAV_2201) / Ascend910B3，npu_arch_macro=dav-2201，
          arch_dir=无（910b 走 flat/legacy 路径），capabilities=非Regbase，
          core_count=40（GetCoreNumAiv），ub_size=196608B(192KB)

入口追踪路径:
  ApplyFtrlTilingFunc (op_host/apply_ftrl_tiling.cpp)  ← 注册宏 IMPL_OP_OPTILING(ApplyFtrl)
    │
    ├── GetPlatformInfo(context, ubSize, coreNum)        → 仅错误检查分支(!=GRAPH_SUCCESS)
    │     └─ 取 coreNum=GetCoreNumAiv()，ubSize=GetCoreMemSize(UB)；二者参与后续算术，不引入平台分支
    ├── GetShapeInfo(context, totalElements, dataType)   → 仅错误检查分支
    │     ├─ ShapeEqual(var/accum/linear/grad) 一致性校验 → 失败即 GRAPH_FAILED（防御性，非 dispatch 分支）
    │     ├─ totalElements = EnsureNotScalar(varShape).GetShapeSize()
    │     └─ dataType ∈ {BF16,FP16,FP32} 校验 → 否则 GRAPH_FAILED
    ├── GetWorkspaceSize(context)                        → 仅错误检查分支（WS_SYS_SIZE=0）
    │
    ├── [分支A] if (totalElements == 0)  空张量路径
    │     └─ blockFactor=0, ubFactor=0, SetBlockDim(1)
    │        ASCENDC_TPL_SEL_PARAM(context, dTypeVar, padTail=0, hasL1=1)  → 发射 TilingKey
    │
    └── [分支B] else (totalElements != 0)  主 Elementwise 路径
          ├─ ubBlockSize = GetUbBlockSize(context)（恒=32）→ 检查 <=0（错误分支）
          ├─ blockFactor = CeilAlign(CeilDiv(totalElements, coreNum), ubBlockSize)
          ├─ usedCoreNum = CeilDiv(totalElements, blockFactor)
          ├─ usableUb = ubSize - SELECT_TMP_BYTES(8192) → 检查 <=0（错误分支）
          ├─ ubCapacityElem = FloorAlign(FloorDiv(usableUb/4, UB_FP32_SLOTS=24), kCmpAlignElem=64)
          ├─ [值选择] ubFactor = (TILE_ELEM_NUM_TARGET=2048 < ubCapacityElem) ? 2048 : ubCapacityElem
          ├─ [分支] if (ubFactor > blockFactor) ubFactor = blockFactor    （小 shape 上限收紧）
          ├─ ubFactor = FloorAlign(ubFactor, kCmpAlignElem=64)
          ├─ [分支] if (ubFactor < kCmpAlignElem=64) ubFactor = 64         （极小 shape 下限保护）
          ├─ SetBlockDim(usedCoreNum)
          └─ [dispatch] dTypeVar = dataType
                        padTail  = ((totalElements % ubBlockSize) != 0) ? 1U : 0U
                        hasL1    = 1U   （强制为 1，host 无法读 Device GM 标量 l1）
             ASCENDC_TPL_SEL_PARAM(context, dTypeVar, padTail, hasL1)  → 发射 TilingKey

  外部函数:
    GetCoreNumAiv / GetCoreMemSize / SetBlockDim (platform_ascendc::PlatformAscendC) → 框架 API，停止追踪
    GetUbBlockSize() → 返回常量 32U（platform_util.h），叶子，无平台分支
    CeilDiv / CeilAlign / FloorAlign / FloorDiv (Ops::Base, math_util.h) → 纯整型算术模板，叶子
  外部宏:
    ASCENDC_TPL_SEL_PARAM / ASCENDC_TPL_ARGS_DECL / ASCENDC_TPL_SEL → AscendC 框架模板参数宏
    （ascendc/host_api/tiling/template_argument.h），不展开宏体；dispatch 形参 schema 见 P1 tiling_key.h


P0（tiling 入口文件）:
  - op_host/apply_ftrl_tiling.cpp
    入口函数: ApplyFtrlTilingFunc
    注册宏: IMPL_OP_OPTILING(ApplyFtrl) .Tiling(ApplyFtrlTilingFunc).TilingParse<ApplyFtrlCompileInfo>(...)
    文件行数: 241
    分支条件概要:
      - 空张量分支: if (totalElements == 0)（单分支，发射 PAD_TAIL=0/HAS_L1=1 的简单 binary）
      - dtype 校验: dataType ∈ {DT_BF16, DT_FLOAT16, DT_FLOAT}，否则 GRAPH_FAILED（3 dtype dispatch）
      - shape 一致性: ShapeEqual(var/accum/linear/grad)（防御性错误分支，非 dispatch）
      - UB 切分阈值: ternary (2048 < ubCapacityElem)、if (ubFactor > blockFactor)、if (ubFactor < 64)
        → 仅影响 TilingData.ubFactor 数值，不进入 TilingKey
      - PAD_TAIL 判定: (totalElements % 32 != 0) → 1/0（dispatch 形参）
      - HAS_L1: 恒为 1（dispatch 形参被固定）
      - 平台判断: 无（无 IsRegbaseSocVersion / IsSocVersionXxx / #if / archXX）
    调用的外部函数: GetCoreNumAiv, GetCoreMemSize, SetBlockDim, GetUbBlockSize,
                    CeilDiv, CeilAlign, FloorAlign, FloorDiv（均为框架/算术叶子）
    引用的外部常量/宏: ASCENDC_TPL_SEL_PARAM（key 发射宏）；本文件内 constexpr
      (WS_SYS_SIZE=0, TYPE_SIZE_FP32=4, kCmpAlignElem=64, TILE_ELEM_NUM_TARGET=2048,
       SELECT_TMP_BYTES=8192, UB_FP32_SLOTS=24, kIdxVar/Accum/Linear/Grad=0/1/2/3) 均为本地定义


P1（P0 引用的外部定义）:
  - op_kernel/apply_ftrl_tiling_key.h（host↔kernel 共享的 TilingKey schema）
    定义的符号: ASCENDC_TPL_ARGS_DECL(ApplyFtrl, ...) + ASCENDC_TPL_SEL(...)
    schema: D_T_VAR(C_DT_FLOAT16/C_DT_BF16/C_DT_FLOAT, 取 input0=var)
            × PAD_TAIL(0,1) × HAS_L1(0,1) = 3×2×2 = 12 个声明组合
    参与分支判断: 是（dispatch 形参全集；host 经 ASCENDC_TPL_SEL_PARAM 发射其中子集）
    注：TILING_KEY_IS 被禁用（设计 s3.1），全部走 ASCENDC_TPL_* 模板参数机制
  - third_party/opbase/include/op_common/op_host/util/platform_util.h
    定义的符号: GetUbBlockSize(context)
    函数逻辑概要: return 32U（固定 32 字节，无平台/架构条件分支）
    对目标平台的返回值: 32（参与 padTail = totalElements % 32 的判定）
    备注: tiling.cpp 注释称"32B/sizeof(T)"，与 opbase 实际实现(恒32B)不一致，但不影响分支可达性
  - third_party/opbase/include/op_common/op_host/util/math_util.h
    定义的符号: CeilDiv / CeilAlign / FloorAlign / FloorDiv（模板整型算术）
    参与分支判断: 间接（返回值进入 blockFactor/ubFactor 算术，再参与 ubFactor>blockFactor 等比较）
    函数逻辑概要: 纯算术，无子分支，无平台门控 → 叶子


P2（已排除 / 不参与分支）:
  - op_kernel/apply_ftrl_tiling_data.h — 仅定义 struct ApplyFtrlTilingData，被 memset/赋值，不引入分支
  - register/op_def_registry.h、op_common/log/log.h（OP_LOGE/OP_CHECK_*）— 框架注册与日志宏，不参与 dispatch
  - ascendc/host_api/tiling/template_argument.h — AscendC 框架模板宏头，按规则不展开宏体
  - platform_ascendc::PlatformAscendC（GetCoreNumAiv/GetCoreMemSize/SetBlockDim）— CANN 工具链框架 API


平台过滤结论:
  目标平台: Ascend910B(DAV_2201) / Ascend910B3（非 Regbase，无 arch35，flat/legacy 路径）
  平台判断函数求值:
    - 无平台判断函数（tiling 内无 IsRegbaseSocVersion / IsSocVersionXxx / #if __NPU_ARCH__ / archXX）
    - 整个 tiling 为单一 Elementwise 策略，所有分支均为数据驱动（与平台无关）
  分支可达性（dispatch 维度，针对目标平台）:
    - [可达] 空张量分支 totalElements==0 → 发射 (dtype, PAD_TAIL=0, HAS_L1=1)
    - [可达] D_T_VAR dtype 分支 → 3 条路径（FLOAT16 / BF16 / FLOAT），均经 dtype 校验放行
    - [可达] PAD_TAIL 分支 → 2 条（totalElements%32==0 →0；非对齐 →1）
    - [可达] UB 切分数值分支（ubFactor>blockFactor、ubFactor<64、2048<ubCapacityElem）
             → 仅改变 TilingData.ubFactor 数值，不进入 TilingKey；小/极小 shape 时各分支可达
             备注: 本平台 ub=192KB 固定 → ubCapacityElem≈1920，恒 < 2048，故 ternary 恒取 ubCapacityElem 臂
                   （2048 上限值实际不被选中；属值选择 idiom，非 dispatch 死分支）
    - [部分不可达] HAS_L1 维度 → host 恒发射 HAS_L1=1；HAS_L1=0 binary 已声明/可编译，
             但正常 tiling 永不发射，仅可由 UT 直接驱动 kernel 命中（设计 s3.1 明示）
  有效可达 TilingKey 组合（经 tiling 发射）:
    3(dtype) × 2(PAD_TAIL) × 1(HAS_L1=1) = 6 个；schema 声明 12 个，余 6 个(HAS_L1=0)为编译/UT-直驱专用
  被排除的文件:
    无 archXX / _apt / regbase 专用文件（本算子无 arch35 目录、无 op_tiling/ 子目录、无平台条件文件）
    （排除仅体现在 HAS_L1=0 的分支层面，无对应独立文件）


间接引用（需 Scout-Verify 确认）:
  - 无（Step5: op_host/ 下无 REGISTER_OPS_TILING_TEMPLATE / TilingRegistry 注册表模式；单一 IMPL_OP_OPTILING 直注册）
