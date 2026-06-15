# ApplyFtrl 白盒测试设计

> 算子 OpType: `ApplyFtrl`；目录名 `apply_ftrl`；范式 Elementwise；目标平台 Ascend910B3（DAV_2201，40 AIV 核，UB 196608B）。
> 本算子无 aclnn / 无 torch_npu 等价（TF/GE 融合优化器）；白盒执行经 kernel 直调（`tests/st/npu_kernel_direct/`，真实 NPU 运行主线 `op_kernel/apply_ftrl.h`），CPU golden 用 numpy fp64 按 spec.yaml formula。

## 1. 输入概览
| 输入类别 | 是否提供 | 说明 |
|----------|----------|------|
| torch 接口 | 否 | torch_npu 无 `*ftrl*` 绑定（S2P1_operator_model torch_npu_api_exposure.status=not_found） |
| tiling 代码 | 是 | `op_host/apply_ftrl_tiling.cpp`（单一 IMPL_OP_OPTILING，无注册表/委托） |
| kernel 代码 | 是 | `op_kernel/apply_ftrl.{cpp,h}` + `apply_ftrl_tiling_key.h`（ASCENDC_TPL 模板机制，无 TILING_KEY_IS） |
| 资料描述 | 是 | `docs/spec.yaml`（L0 真值）、`docs/aclnnApplyFtrl.md`（计算公式）、DESIGN/REQUIREMENTS |

## 2. 事实摘要
| 项目 | 结论 | 来源类别 | 类型 |
|------|------|----------|------|
| 输入数量 | 8（var/accum/linear/grad 同 shape/dtype + lr/l1/l2/lr_power 标量） | def/spec | 接口 |
| 输出数量 | 声明端口 1（var）；accum/linear 经各自 input GM 原地写回（Ref） | def/kernel | 接口 |
| dtype 支持 | {bf16, fp16, fp32}，8 输入与输出同一 dtype，无混合/无提升 | def:45 / tiling:132-135 | 约束 |
| 内部计算 dtype | fp32（bf16/fp16 入口 Cast，末尾 Cast 回）；fp32 ReinterpretCast 直算 | kernel.h:103 / spec:151 | 实现 |
| TilingKey schema | D_T_VAR(3) × PAD_TAIL(2) × HAS_L1(2) = 12 组合 | tiling_key.h:45-67 | 路由 |
| 可达 TilingKey | host 固定 hasL1=1 → 仅 6 组（key 6-11）经 tiling 可达；HAS_L1=0 的 6 组（key 0-5）仅 kernel 直驱 | tiling.cpp:179,223 | 路由 |
| padTail 派生 | `(totalElements % ubBlockSize) != 0`；ubBlockSize=32B/sizeof(T)（fp32:8, fp16/bf16:16） | tiling.cpp:222 | 派生 |
| 空 Tensor | totalElements==0 → 单核空转 padTail=0,hasL1=1，kernel 直接返回 | tiling.cpp:172-181 | 边界 |
| 精度口径 | spec numerical_tolerance.per_dtype（fp16 2^-10 / bf16 2^-7 / fp32 2^-13），近零走绝对容差 | spec:196-203 / PROBE #5 | 精度 |

## 3. 代码路径全景

```
apply_ftrl (Ascend910B / DAV_2201 flat 路径)
├── var_totalElements == 0  → 空张量直通
│   └── [P1] empty_tensor_noop  → SetBlockDim(1); ASCENDC_TPL_SEL_PARAM(dtype, 0, 1); Process() 短路返回  (tiling.cpp:172-181)
└── var_totalElements != 0  → Elementwise 主路径（40 核分核 + UB 切分 + FTRL 全链）
    ├── dtype == fp16 (ubBlockSize=16)
    │   ├── total%32==0 (padTail=0)
    │   │   ├── [P2] l1==0   → kernel 运行期快路 var=-linear_t/quadratic  (kernel.h:421-424)
    │   │   └── [P3] l1!=0   → sign+软阈值+gate 全路径  (kernel.h:425-444)
    │   └── total%32!=0 (padTail=1, 两级尾块对齐)
    │       ├── [P4] l1==0   → 运行期快路 + 尾块 Duplicate 填充  (kernel.h:421-424 / CopyInTile)
    │       └── [P5] l1!=0   → 全路径 + 尾块
    ├── dtype == bf16 (ubBlockSize=16, 标量借道 Cast)
    │   ├── total%32==0 (padTail=0)
    │   │   ├── [P6] l1==0   → 运行期快路（bf16 标量 LoadScalar 借道）  (kernel.h:191-205)
    │   │   └── [P7] l1!=0   → 全路径
    │   └── total%32!=0 (padTail=1)
    │       ├── [P8] l1==0   → 运行期快路 + 尾块
    │       └── [P9] l1!=0   → 全路径 + 尾块
    └── dtype == fp32 (ubBlockSize=8, ReinterpretCast 直算)
        ├── total%32==0 (padTail=0)
        │   ├── [P10] l1==0  → 运行期快路（IS_FLOAT，无 Cast）  (kernel.h:358-371)
        │   └── [P11] l1!=0  → 全路径
        └── total%32!=0 (padTail=1)
            ├── [P12] l1==0  → 运行期快路 + 尾块
            └── [P13] l1!=0  → 全路径 + 尾块

（dead，host tiling 不发射，仅 kernel 直驱 UT 可命中 — HAS_L1=0 编译期静态裁剪 var=-linear_t/quadratic, kernel.h:446-449）
  [P_dead_1] fp16 HAS_L1=0 padTail0   [P_dead_2] fp16 HAS_L1=0 padTail1
  [P_dead_3] bf16 HAS_L1=0 padTail0   [P_dead_4] bf16 HAS_L1=0 padTail1
  [P_dead_5] fp32 HAS_L1=0 padTail0   [P_dead_6] fp32 HAS_L1=0 padTail1
```

共 13 条可达路径（P1-P13，对应 S2P1_path_list.json reachability=reachable）+ 6 条 dead 路径（P_dead_1..6），分为 2 个 group（empty_noop / elementwise_main，等于 S2P2_param_def.json groups 数组长度）。HAS_L1=0 的 6 个 dead 二进制可编译实例化，白盒经 kernel 直调（padTail/hasL1 为驱动参数）覆盖。

## 4. 关键派生变量
| 变量 | 公式 | 依赖项 | 是否参与分支 | 来源 |
|------|------|--------|--------------|------|
| coreNum | GetCoreNumAiv() = 40 | 平台 | 是（分核） | tiling.cpp:99 |
| ubBlockSize | 32 / sizeof(T) | dtype | 是（padTail 派生） | tiling.cpp:185 |
| blockFactor | CeilAlign(CeilDiv(total, coreNum), ubBlockSize) | total, coreNum, ubBlockSize | 是（分核） | tiling.cpp:190 |
| usedCoreNum | CeilDiv(total, blockFactor) | total, blockFactor | 是（满核/尾核） | tiling.cpp:191 |
| ubFactor | min(2048, FloorAlign(FloorDiv((UB-8192)/4, 24), 64))，再 cap 到 blockFactor，下限 64 | UB, blockFactor | 是（UB 单/多 pass） | tiling.cpp:199-213 |
| padTail | (total % ubBlockSize) != 0 ? 1 : 0 | total, ubBlockSize | 是（TilingKey 判别位） | tiling.cpp:222 |
| hasL1 | 恒 1（host 不可读 Device GM 标量 l1） | — | 否（host 固定）；kernel 运行期看 l1Scalar_==0 | tiling.cpp:223 / kernel.h:421 |
| TilingKey | dtype_idx + padTail*3 + hasL1*6 | dtype, padTail, hasL1 | 是 | tiling_key.h:45-67 |

## 5. 测试关注点（groups）

### 5.1 empty_noop
**路由条件**：var_totalElements == 0（var/accum/linear/grad 四张量元素数均为 0）。
**约束**：与 dtype 无关；host 固定单核空转、最简二进制（padTail=0, hasL1=1）；l1 不影响行为（kernel 用 l1 前已返回）。

| 维度 | 值或边界 | 轴角色 | 来源 |
|------|---------|--------|------|
| dtype | fp16 / bf16 / fp32 | attr（dtype） | tiling.cpp:131 |
| var_totalElements | 0 | core_split（空） | tiling.cpp:173 |
| data_range | normal（空张量数据值域无意义，high 档保留 one-hot 占位） | — | spec 边界 |

**预估组合数**：~3（3 dtype × 空点），含 data_range 扩展后 high 略增。

### 5.2 elementwise_main
**路由条件**：var_totalElements != 0。按 dtype（3）× padTail（total%32 是否为 0）× l1（==0 / !=0）路由进入 P2-P13（12 路径）。
**约束**：var/accum/linear/grad shape 必须一致（tiling.cpp:121-125）；accum>0、lr!=0 为调用方保证（算子不校验）；近零 golden 走绝对容差。

| 维度 | 值或边界 | 轴角色 | 来源 |
|------|---------|--------|------|
| dtype | fp16 / bf16 / fp32 | attr（dtype，含 ubBlockSize 派生） | tiling.cpp:185 |
| var_totalElements | 1 / 64 / 2048 / 4095 / 65536（S2P2 权威取值：1=未开满核，64/2048/65536=对齐 padTail0，4095=非对齐 padTail1，65536=多核多 pass） | core_split + ub_tile + instruction_align | tiling.cpp:190,222 |
| l1_value | 0.0（快路）/ {0.0001, 0.001, 0.01, 0.1}（gate 全路径） | mode_switch | kernel.h:421 |
| data_range | normal / zero / extreme / negative / with_nan / with_inf / near_zero / tiny_pos / all_ones | — | spec extreme_inputs |

**预估组合数**：~30（3 dtype × 10 (total,l1) 压缩组合），data_range one-hot 扩展见第 8 节。

## 6. 执行模式分析

### 轴映射
| 执行层级 | 映射轴 | 控制变量 | 来源 |
|---------|--------|---------|------|
| 分核 | var_totalElements | blockFactor=CeilAlign(CeilDiv(total,40), ubBlockSize) | tiling.cpp:190 |
| UB 切分 | var_totalElements | ubFactor=min(2048, ...) cap blockFactor，64 对齐 | tiling.cpp:199-213 |
| 指令对齐 | var_totalElements | CompareScalar/Select count 256B 对齐（fp32 64 elem）；DMA 32B（fp16/bf16 16, fp32 8） | kernel.h:56,112 |

### 三层覆盖策略
| 层级 | 模式 | 触发条件 | 对应维度取值 |
|------|------|---------|-------------|
| 分核 | 未开满核 | total < 40 | total=256（单核内）/ 小值 |
| 分核 | 开满核多核 | total >> 40 | total=12716, 网络大 shape |
| 分核 | 开满核有尾核 | total % 40 != 0 | total=4097 |
| UB | 单 pass | total/核 <= ubFactor(2048) | total=256/1024 |
| UB | 多 pass + 尾块 | total/核 > 2048 且不整除 | total=12716 |
| 指令 | 对齐 | total % 32 == 0 | total=256/1024（padTail=0） |
| 指令 | 非对齐 | total % 32 != 0 | total=257/4097/12716（padTail=1） |

## 7. 未确认项
| # | 问题 | 原因 | 建议处理 |
|---|------|------|---------|
| 1 | HAS_L1=0 的 6 个 dead key 是否需经框架 tiling 覆盖 | host 固定 hasL1=1，框架路径不可达；kernel 直调可覆盖 | 已处理：kernel 直调（padTail/hasL1 为参数）覆盖，white-box high 用例含 hasL1=0 |
| 2 | TilingKey 数值（6-11）是否与框架 plog 一致 | kernel 直调不走框架 tiling dispatch，plog 无 "Tiling Key:" 行 | 已处理：覆盖率为诊断指标；param_def.tiling_keys 按 schema 枚举 |

（无 disputed 路径需用户裁定；Task D disputed=[]。）

## 8. 设计估算
| 项目 | 值 | 说明 |
|------|----|------|
| 可达路径 | 13 | P1-P13 |
| dead 路径 | 6 | HAS_L1=0，kernel 直驱覆盖 |
| group | 2 | empty_noop / elementwise_main |
| 抽象 cases（S2P2_cases.json） | 33 | 3 空 + 30 主路 |
| low 档（全 normal） | 路径覆盖 + 网络用例 | 全输入 data_range=normal |
| high 档（data_range 扩展） | >= low，含非 normal | one-hot(zero/extreme/negative/with_nan/with_inf/near_zero/...) + 全统一 |

## 9. 验证结论

Step 3 交叉验证（独立 reviewer，S3_verification_report.json）：**status = pass_with_warnings，14 项检查 13 pass / 1 warn / 0 fail**。

- 13 pass：可达性/分组覆盖/维度取值/约束语义/值域(%32 对齐)/平台一致(40 核)/执行模式轴映射/路径维度覆盖/完整性/公共函数(GetUbBlockSize=32U)/路径可触发性/覆盖空洞/schema 合规，均逐项独立复核通过。
- 1 warn（cross_file_consistency，非阻断，已修正）：§5.2 叙述原引用示例 256/1024/257/4097/12716，与 S2P2 权威 per_dtype 取值 [1,64,2048,4095,65536] 数值不同（路由语义一致：均覆盖对齐+非对齐）。**处置：已将 §5.2 var_totalElements 行对齐到 S2P2 权威取值**，warn 消除。
- 「无 aclnn」非缺陷（kernel 直调 by design，spec reference_oracle.absent=true），verifier 已据上下文不计为 fail。

结论：测试设计可进入 Step 5（case mapper）。
