# ClippedSwiglu 白盒测试设计

## 1. 输入概览
| 输入类别 | 是否提供 | 说明 |
|----------|----------|------|
| torch 接口 | 否 | 暂无 torch 接口定义 |
| tiling 代码 | 是 | `op_host/clipped_swiglu_tiling_arch35.cpp` (442 lines) |
| kernel 代码 | 是 | `op_kernel/arch35/clipped_swiglu_kernel.h` (490 lines) |
| 资料描述 | 是 | `docs/DESIGN.md`, `README.md`, `interface_analysis.json` |

## 2. 事实摘要
| 项目 | 结论 | 来源类别 | 类型 |
|------|------|----------|------|
| 平台 | ascend950 (DAV_3510), 64 cores, 240KB UB | interface_analysis | 平台 |
| 支持 dtype | float16, float32, bfloat16 | arch35:237-240 | 分支拆分 |
| x 输入限制 | xDims>0, total elements>0, x[cutDim]%2==0 | arch35:197-233 | 分支拆分 |
| 拆分模式 | interleaved (交错) / front-back (前后半) | arch35:190-192 | 模板分支 |
| 组索引 | group_index 可选, 1D int64 | arch35:247-271 | 模板分支 |
| Tiling key | 4 键 (interleaved×group → 2×2) | arch35:383-389 | 模板专题 |
| 编译实例 | 4 键 × 3 dtype = 12 个模板实例 | apt.cpp:35-54 | 模板专题 |
| 核数切分 | interleaved: pair-based; frontback: B+H 2D | arch35:356-381 | 分支拆分 |
| UB 切分 | hUbFactor=floor(available/(7*sizeof)/oneBlock)*oneBlock | arch35:327-354 | 边界拆分 |
| 短 H 路径 | dimH<hUbFactor && !interleaved → bUbFactor>1 | arch35:347-352 | 分支拆分 |
| VF 对齐 | onceHNum % 32 == 0 → 无尾; != 0 → 有尾 | kernel.h:334-339 | 分支拆分 |
| dim/cutDim | 默认 -1，负数回绕 | arch35:178-179,202-204 | 分支拆分 |
| limit 约束 | 必须 > 0 | arch35:185-187 | 错误边界 |
| alpha 默认值 | 1.702 | arch35:181 | 属性默认值 |
| bias 默认值 | 1.0 | arch35:189 | 属性默认值 |
| limit 默认值 | 7.0 | arch35:183 | 属性默认值 |
| interleaved 默认值 | true | arch35:191 | 属性默认值 |

## 3. 代码路径全景

从 tiling 入口到 kernel 叶子节点的完整分支树:

```
ClippedSwiglu (ascend950 路径)
├── TilingForClippedSwiglu → Tiling4ClippedSwigluArch35
│   ├── GetPlatformInfo: 平台参数获取
│   ├── CheckAndGetXAndAttrs: 参数验证与默认值设置
│   │   ├── dim: default(-1) vs explicit
│   │   ├── alpha: default(1.702) vs explicit
│   │   ├── limit: default(7.0) vs explicit (>0 check)
│   │   ├── bias: default(1.0) vs explicit
│   │   ├── interleaved: default(true) vs explicit
│   │   ├── xDims==1 → simple merge; >1 → loop merge
│   │   ├── dtype: fp32(dSize=4) / fp16(dSize=2) / bf16(dSize=2)
│   │   └── dim negative → wrap; non-neg → direct
│   ├── CheckAndGetGroupIndex: group_index absent/present
│   ├── CheckY: y shape/dtype validation
│   ├── CountUbFactor
│   │   ├── isGroup → groupIndexBuf=BLOCK_SIZE; !isGroup → 0
│   │   ├── shortH (dimH<hUbFactor && !interleaved) → bUbFactor>1
│   │   └── !shortH OR interleaved → bUbFactor=1
│   ├── ComputeCoreSplit
│   │   ├── interleaved → pair-based split (P-T014a)
│   │   └── !interleaved → B+H split (P-T014b,c)
│   │       └── isGroup → realCoreNum = coreNumAll (P-T014d)
│   └── SetTilingKey → 4 tiling keys
│
└── Kernel: ClippedSwigluKernel<T, isInterleaved, isGroup>
    ├── Init: isGroup→buffer groupIndex+reduceSumBuf; !isGroup→skip
    ├── ComputeTiling
    │   ├── isGroup → ReduceAllVf (tail/no tail), dimB_=min(sum,dimBatchSize)
    │   └── !isGroup → dimB_=dimBatchSize
    ├── ComputeTiling 核切分
    │   ├── interleaved → pair-based (normal core/tail core)
    │   └── !interleaved → B+H (H-split/no-H-split, tail/normal)
    ├── Process
    │   ├── blockIdx>=realCoreNum → early return
    │   ├── interleaved → single loop (normal/tail UB pass)
    │   └── !interleaved → B×H double loop (4 tail combos)
    ├── CopyIn: interleaved(blockCount=1) / !interleaved(strided, 2 calls)
    ├── ComputeVfSwiglu
    │   ├── Load: interleaved+half→UNPACK+Cast+DeInterleave; float→DeInterleave
    │   │      !interleaved+half→UNPACK+Cast; float→direct
    │   ├── Output: half→Cast+PACK_B32; float→direct
    │   └── Tail: tail>0→tail loop; tail==0→skip
    ├── UbDataCopy: generic VReg loop
    └── CopyOut: interleaved(blockCount=1) / !interleaved(strided)

APT Dispatch: 4 tiling keys → 12 template instances (×3 dtypes)
```

共 69 条路径，分为 4 个 group。

## 4. 关键派生变量
| 变量 | 公式 | 依赖项 | 是否参与分支 | 来源 |
|------|------|--------|--------------|------|
| dimBatchSize | 1 (if ndim==1) else prod(x[0:cutDim]) | x_shape, cutDim | 核数切分、UB切分 | arch35:217-227 |
| dim2H | x[0] (if ndim==1) else prod(x[cutDim:ndim]) | x_shape, cutDim | 核数切分、UB切分 | arch35:217-227 |
| dimH | dim2H / 2 | dim2H | 核数切分、shortH分支 | kernel.h:99 |
| pairTotal | dimH * dimB_ | dimH, dimB_ | interleaved核切分 | kernel.h:180 |
| dtypeSize | 4 (fp32) / 2 (fp16/bf16) | dtype | UB因子计算 | arch35:241-243 |
| oneBlockNum | BLOCK_SIZE / dtypeSize | dtype | UB因子对齐 | arch35:334 |
| hUbFactor | floor((ubSize - groupBuf) / (7*dtypeSize) / oneBlockNum) * oneBlockNum | dtype, isGroup | UB循环次数 | arch35:337-339 |
| bUbFactor | 1 OR (shortH && !interleaved→ubFactor/hUbFactor) | hUbFactor, dimH, interleaved | UB批处理 | arch35:347-352 |
| realCoreNum | pair-based / B+H-based | dimB_, dimH, interleaved, coreNumAll | 核退出、循环次数 | arch35:356-381 |
| hBlockFactor_ | ceil(pairTotal/realCoreNum) for interleaved; ceil(dimH/hCore) for frontback | 多种 | 每核处理量 | kernel.h:181,193 |
| hLoopTimes_ | ceil(hPreBlockNum/hUbFactor) | hPreBlockNum, hUbFactor | UB循环次数 | kernel.h:185 |
| hTailNum_ | hPreBlockNum - hUbFactor*(hLoopTimes-1) | UB循环 | UB尾块长度 | kernel.h:186 |
| dim1VfTimes | onceHNum / VF_LEN_FP32 | onceHNum | VF循环次数 | kernel.h:334 |
| tail | onceHNum % VF_LEN_FP32 | onceHNum | VF尾块判断 | kernel.h:335 |
| reduceSum | group_index元素之和 | group_index数据 | dimB_值 (isGroup) | kernel.h:173 |
| dimB_ | isGroup?min(reduceSum,dimBatchSize):dimBatchSize | 多种 | 批量维度 | kernel.h:173-177 |

## 5. 测试关注点（groups）

### 5.1 interleaved_no_group
**路由条件**：isInterleaved=true, isGroup=false
**Tiling key**: TPL_INTERLEAVED_TRUE + TPL_NO_GROUP_INDEX
**约束**：interleaved 模式，无 group_index 输入，pair-based 核切分，bUbFactor 恒为 1

| 维度 | 值或边界 | 轴角色 | 来源 |
|------|---------|--------|------|
| dtype | float16, float32, bfloat16 | attr | arch35:241-243 |
| ndim | 1 (P-T009a: simple merge), 2-8 (P-T009b: loop merge) | attr | arch35:217-227 |
| dim | -1 (default, P-T003a/P-T008a wrap), 0 (explicit, P-T003b) | attr | arch35:178-179 |
| alpha | default(1.702, P-T004a), 2.0, 0.5 (P-T004b) | attr | arch35:180-181 |
| limit | default(7.0, P-T005a), 10.0, 0.5 (P-T005b) | attr | arch35:182-187 |
| bias | default(1.0, P-T006a), 0.0, -1.0 (P-T006b) | attr | arch35:188-189 |
| dim2H | 32~36864000 (控制 VF 对齐 P-K013a/b, UB 循环 P-K008a/b) | ub_tile + instruction_align | kernel.h:334-339 |
| dimBatchSize | 1~3200 (控制 pairTotal 和核数切分 P-K004a/b/c) | core_split | arch35:358-363 |
| data_range | normal, zero, extreme, negative, all_ones | data | 测试模板 |

**预估组合数**：~3 dtype × 6 ndim × 2 dim × 3 attr × 15 shapes × 5 data_range ≈ 8100 (实际按 smart-round-robin 采样约 30-50 用例)

### 5.2 interleaved_with_group
**路由条件**：isInterleaved=true, isGroup=true
**Tiling key**: TPL_INTERLEAVED_TRUE + TPL_GROUP_INDEX
**约束**：group_index 必选（1D int64），ReduceAllVf 参与，dimB_=min(sum,dimBatchSize)

| 维度 | 值或边界 | 轴角色 | 来源 |
|------|---------|--------|------|
| dtype | float16, float32, bfloat16 | attr | arch35:241-243 |
| ndim | 1, 2, 3, 8 | attr | arch35:197-201 |
| dim | -1, 0 | attr | arch35:178-179 |
| alpha | default, 0.5 | attr | arch35:180-181 |
| limit | default, 10.0 | attr | arch35:182-187 |
| bias | default, 0.0 | attr | arch35:188-189 |
| dim2H | 32~18432000 | ub_tile + instruction_align | kernel.h:334-339 |
| dimBatchSize | 1~128 | core_split | arch35:358-363 |
| groupNum | 1, 17 (P-K003a: tail present), 32 (P-K003b: no tail) | group | kernel.h:123-126 |
| group_index_sum | <dimBatchSize (P-K019a), >=dimBatchSize (P-K019b) | group | kernel.h:173-174 |
| data_range | normal, zero, extreme | data | 测试模板 |

**预估组合数**：~3 dtype × 4 ndim × 2 dim × 2 attr × 7 shapes × 3 groupNum × 2 sum_rel × 3 data ≈ 6048 (实际采样约 15-20 用例)

### 5.3 frontback_no_group
**路由条件**：isInterleaved=false, isGroup=false
**Tiling key**: TPL_INTERLEAVED_FALSE + TPL_NO_GROUP_INDEX
**约束**：front-back 拆分，B+H 二维核切分，shortH 路径可用，无 group

| 维度 | 值或边界 | 轴角色 | 来源 |
|------|---------|--------|------|
| dtype | float16, float32, bfloat16 | attr | arch35:241-243 |
| ndim | 1, 2, 3, 7 | attr | arch35:197-201 |
| dim | -1, 0 | attr | arch35:178-179 |
| alpha | default, 2.0 | attr | arch35:180-181 |
| limit | default, 10.0 | attr | arch35:182-187 |
| bias | default, 0.0 | attr | arch35:188-189 |
| dimH | 2 (shortH P-T013a), 128~32768 (不触发shortH P-T013b) | ub_tile + shortH | arch35:347-352 |
| dimBatchSize | 1~65536 (控制 core<=1, core>1: P-T014b/c) | core_split | arch35:365-375 |
| onceHNum | aligned (P-K013b) / unaligned (P-K013a) 相对 VF_LEN_FP32=32 | instruction_align | kernel.h:334-339 |
| B/H 尾核 | tail B core (P-K006c), tail H core (P-K006a) | core_split | kernel.h:200-208 |
| B×H 循环尾 | 4 种尾组合 (P-K009a/b/c/d) | ub_tile | kernel.h:244-248 |
| data_range | normal, zero, negative, extreme, all_ones | data | 测试模板 |

**预估组合数**：~3 dtype × 4 ndim × 2 dim × 2 attr × 12 shapes × 5 data ≈ 2880 (实际采样约 25-35 用例)

### 5.4 frontback_with_group
**路由条件**：isInterleaved=false, isGroup=true
**Tiling key**: TPL_INTERLEAVED_FALSE + TPL_GROUP_INDEX
**约束**：front-back + group，realCoreNum=coreNumAll_ (all cores participate)，ReduceAllVf 参与

| 维度 | 值或边界 | 轴角色 | 来源 |
|------|---------|--------|------|
| dtype | float16, float32, bfloat16 | attr | arch35:241-243 |
| ndim | 2, 7, 8 | attr | arch35:197-201 |
| dim | -1, 0, 2 | attr | arch35:178-179 |
| alpha | default, 0.5 | attr | arch35:180-181 |
| limit | default, 10.0 | attr | arch35:182-187 |
| bias | default, 0.0 | attr | arch35:188-189 |
| dimH | 16~184320000 (shortH/bUbFactor>1 边界 P-T013a/b) | ub_tile + shortH | arch35:347-352 |
| dimBatchSize | 1~16 | core_split | arch35:365-378 |
| groupNum | 1, 17 (P-K003a), 32 (P-K003b) | group | kernel.h:123-126 |
| realCoreNum | always=64 (P-T014d: all cores used) | core_split | arch35:376-378 |
| data_range | normal, zero, negative | data | 测试模板 |

**预估组合数**：~3 dtype × 3 ndim × 3 dim × 2 attr × 6 shapes × 3 groupNum × 2 sum_rel × 3 data ≈ 1944 (实际采样约 12-15 用例)

## 6. 执行模式分析

### 轴映射
| 执行层级 | 映射轴 | 控制变量 | 来源 |
|---------|--------|---------|------|
| 分核 (interleaved) | pairTotal = dimH * dimB_ | realCoreNum_ = ceil(pairTotal / blockFactor); blockFactor = ceil(pairTotal / 64) | arch35:358-363 |
| 分核 (!interleaved) | dimBatchSize (B) + dimH (H) | bCore_ = ceil(dimB_/bBlockFactor); hCore_ = ceil(dimH/hBlockFactor) if core>1 | arch35:365-375 |
| UB 切分 | hUbFactor_, bUbFactor_ | hUbFactor_ = floorDiv(ubAvailable / (7*dtypeSize), oneBlockNum) * oneBlockNum | arch35:337-339 |
| 指令对齐 | onceHNum (dim1OnceSize) | dim1VfTimes = onceHNum / 32; tail = onceHNum % 32 | kernel.h:334-339 |
| VF 对齐 (interleaved) | vfLen = VF_LEN_FP32 * 2 (interleaved 加载) | 加载时总长为 2 * onceNum | kernel.h:322 |
| VF 对齐 (!interleaved) | vfLen = VF_LEN_FP32 | 每次加载 onceHNum 个元素 | kernel.h:325 |

### 三层覆盖策略
| 层级 | 模式 | 触发条件 | 对应维度取值 |
|------|------|---------|-------------|
| 分核 | 未开满核 | pairTotal < 64 (interleaved) 或 dimB_*dimH小 | [1,2048] × 少量dimB_ |
| 分核 | 开满核无尾核 | pairTotal % 64 == 0 | pairTotal = 64*k |
| 分核 | 开满核有尾核 | pairTotal % 64 != 0 | [2,1056], pairTotal=1056 |
| 分核 (!inter) | B 无 H 拆分 | core <= 1 (bCore_ >= 64) | dimBatchSize = 65536 |
| 分核 (!inter) | B+H 拆分 + 尾 H | hCore_ > 1, dimH % hCore_ != 0 | dimH=65, hCore_=2 |
| 分核 (!inter) | B 尾核 | dimB_ % bCore_ != 0 | dimB_=3, bCore_=3 (bBlockFactor=1) |
| UB | 单 pass | 数据量 <= hUbFactor (same core) | dimH small (<4000 fp16) |
| UB | 多 pass + 尾块 | 数据量 > hUbFactor 且不整除 | dimH=2880, hUbFactor~2200 |
| UB (shortH) | bUbFactor > 1 | dimH < hUbFactor && !interleaved | dimH=128 with fp16 |
| 指令 | 对齐 | onceHNum % 32 == 0 | onceHNum=32, 64, 96, 128... |
| 指令 | 非对齐 | onceHNum % 32 != 0 | onceHNum=33, 65, 66 |

## 7. 未确认项

以下内容无法从当前输入中确认，**需要用户决定**：

| # | 问题 | 原因 | 建议处理 |
|---|------|------|---------|
| 1 | 无 torch 接口定义，如何构造测试输入和 golden 参考 | interface_analysis 无 torch binding 信息 | 需确认测试框架（纯 Ascend C 直调 vs torch_npu） |
| 2 | 无具体模型级 shape 信息，仅从 UT 测试文件提取 | LLaMA/Qwen/Phi 等模型的真实 shape 未涵盖 | 可先基于 low_configs 和参数枚举测试，后续补充真实网络 shape |
| 3 | VF_LEN_FP32 实际值取决于 VRegSize | 代码使用 `Ops::Base::GetVRegSize()/sizeof(float)`，ascend950 VRegSize 需确认 | 假设 VRegSize=128 (VF_LEN_FP32=32)，实际可能为 128 或 256 |
| 4 | BLOCK_SIZE 实际值取决于架构 | 代码使用 `GetUbBlockSize()`，ascend950 的值需要确认 | 假设 BLOCK_SIZE=32，与环境实际值对齐 |
| 5 | group_index 实际语义未完全明确 | 代码中对 group_index 的处理是求和在 batch 方向截断，但截断后如何使用未充分理解 | 需要用户澄清 group_index 的业务语义 |
| 6 | 无 ST/system test 文件作为高级别用例参考 | 白盒测试依赖现有用例质量 | 可先基于参数枚举生成，后续由 ST 级别用例校验 |

## 8. 设计估算
| 项目 | 值 | 说明 |
|------|----|------|
| 总代码路径数 | 69 | path_list.json 统计 |
| 分组数 | 4 | interleaved×isGroup 的全部组合 |
| 可达路径数 | 69 | 全部可达，无死路径 |
| 争议路径数 | 0 | 所有 kernel 路径的 dtype/shape 要求与接口兼容 |
| 预估白盒用例数 | ~80-120 | 按 group 采样 (30+18+30+14) * smart-round-robin |
| 底层配置用例数 | 12 | low_configs.json 中 11 个已知配置 + 1 个额外覆盖 |
| 覆盖 ratio (low configs vs 全部路径) | ~60% | 11 个现有测试 shape 覆盖约 40/69 路径，需白盒补充 |
| 单 group 最大组合空间 | ~8100 (interleaved_no_group) | 全组合枚举数，实际以采样方式覆盖 |

## 9. 验证结论
（Step 3 完成后由 verifier 填写）
