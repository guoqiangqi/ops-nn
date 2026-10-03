# migration —— grouped_matmul_situ_quant 落地全过程

任务（2026-10-03）：以 `ops-transformer/gmm/grouped_matmul_swiglu_quant_v2`（arch35）为结构骨架，
将其 SwiGLU 激活替换为 `vllm-ascend/csrc/moe/dequant_situ_quant` 的 BF16 场景（Situ 激活），
改造成基于 ops-tensor（Blaze tensor-api）的融合算子 `grouped_matmul_situ_quant`，落盘于
ops-nn 仓（ops-tensor 仓零改动），并针对业务 shape：

```
x (21504, 3584) INT8 ND | weight (14, 3584, 6144) INT4 FRACTAL_NZ（torch int32 5D (14,96,224,16,8) 载体）
deqScale (14, 1, 6144) UINT64 NCL（fp32 低 32 位，KGroupCount=1）| perTokenScale (21504,) FLOAT
groupList (14,) INT64（均匀 14×1536，length 型）
→ y (21504, 3072) INT8 + yScale (21504,) FLOAT（absmax/127, rint）
```

## 文档索引

| 文档 | 内容 |
| --- | --- |
| [01_方案总设计与框架选型.md](01_方案总设计与框架选型.md) | 套用了哪些框架、为什么这么套用（四层决策：结构骨架/段1/段2/接线），参考算子对照与取舍 |
| [02_段1_GMM_blaze实现过程.md](02_段1_GMM_blaze实现过程.md) | 段1 完整代码修改过程：S8S4 模板逐行改造、Blaze 组装参数映射、workspace 布局 |
| [03_段2_Situ激活量化实现过程.md](03_段2_Situ激活量化实现过程.md) | K3 kernel 移植全过程：激活公式逐算子序列、Tanh in-place 修复、UB 重排 |
| [04_接口与host接线实现过程.md](04_接口与host接线实现过程.md) | def/infershape/tiling/l0op/aclnn/CMake 的抄写来源与修改点 |
| [05_构建验证与遗留风险.md](05_构建验证与遗留风险.md) | 验证清单、已知风险（R1 编码/TPipe 复用）、输入改造说明（INT4 重解释契约） |

## 一页总览

```
┌─ ops-nn/matmul/grouped_matmul_situ_quant（新增 17 文件，ops-tensor 0 行改动）────────────┐
│                                                                                          │
│  单 launch（KERNEL_TYPE_MIX_AIC_1_2，SetScheduleMode(1) 全核常驻）                          │
│                                                                                          │
│  stage-0  AIV  Int4WeightToInt8Preprocess     ← 移植 ops 仓 S8S4（C0=64 KN-NZ 零开发）     │
│                INT4 NZ (E,⌈N/64⌉,⌈K/16⌉,16,64) → INT8 NZ workspace (…,16,32)              │
│              ── AscendC::SyncAll<false>() + pipe.Reset() ──                                │
│  stage-1  AIC+AIV  Blaze GemmUniversal        ← ops-tensor 现有组件（0 改动）              │
│                MatmulWithScaleFixpipeQuant + BlockMmad<int8, tuple<int8,uint64>, NZ>       │
│                + BlockEpiloguePerTokenScale<bfloat16_t, half> + SWAT 调度器                 │
│                AIC: mmad int32 → Fixpipe(×deqScale uint64) half → per-core tileWorkspace    │
│                AIV: half → ×perTokenScale(fp32) → bf16 → gmmOut (workspace)                │
│              ── AscendC::SyncAll() ──（swiglu_quant_v2 pertoken 两段式的同款栅栏）           │
│  stage-2  AIV  GmsqSituQuantKernel            ← 移植 vllm-ascend K3 BF16（swiglu→situ）    │
│                整行 BF16→FP32 → β·tanh(g/β)·σ(g)·βl·tanh(u/βl) → absmax/127 → 三跳 rint     │
│                → y INT8 + yScale FLOAT                                                      │
└──────────────────────────────────────────────────────────────────────────────────┘
```

**框架套用一览**（详见 01）：

| 层 | 套用来源 | 用了什么 |
| --- | --- | --- |
| 算子结构骨架 | ops-transformer `grouped_matmul_swiglu_quant_v2` arch35 pertoken | "GMM → 激活 → 中间矩阵落 GM → SyncAll → AIV 整行量化"两段式组织、MIX_AIC_1_2 核型、SetScheduleMode(1) |
| 段1 GMM | ops-tensor Blaze（`kernel_qgmm_mix_fixpipe_quant.h`） | fixpipe_quant 完整栈（DispatchPolicy/BlockMmad/BlockEpiloguePerTokenScale/SWAT 调度器/GemmUniversal），INT8×INT8+uint64 deqScale 原生支持 |
| 段1 前置预处理 | ops 仓 `gmm/grouped_matmul` arch35 | `Int4WeightToInt8Preprocess`（C0=64 KN-NZ 分支）+ `SyncAll<false>()+Reset()` 两阶段单 kernel 模式 + S8S4 tiling 常量（base 256/256/128） |
| 段2 激活+量化 | vllm-ascend `dequant_situ_quant` K3 BF16 | Situ 激活公式逐算子序列、三跳 cast 链、树形 absmax 归约、scale 打包输出、整行常驻 UB tiling 模型 |
| 仓内接线 | ops-nn `quant_matmul_activation_quant` | CMake（add_all_modules_sources/add_kernel_sources）、OpDef+OP_ADD、IMPL_OP_INFERSHAPE、IMPL_OP_OPTILING+TilingParse、l0op（OP_TYPE_REGISTER/INFER_SHAPE/ADD_TO_LAUNCHER_LIST_AICORE）、aclnn 两段式、TilingContextFaker UT |
