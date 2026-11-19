# 穿刺验证总结：切K模板 deterAddCoreNum_==2 去掉 vector 核间累加

- 日期：2026-10-22
- 算子：Conv3DBackpropFilterV2（arch35 / dav_3510）
- 性质：穿刺验证（最小代码修改量，仅验证方案可行性，不追求全场景覆盖）
- 目标场景：streamK 切K尾轮，`deterAddCoreNum_ == 2`（即 `coreStreamK == 2`，两个 cube 核分算同一输出 tile 的两部分 K），非分组卷积（group=1）

---

## 1. 背景与目标

切K（streamK）尾轮中，两个 cube 核各算同一输出 tile 的一半 K，当前需要经过
"cube L0C → fixpipe → GM workspace → vector 核间二叉树累加 → 重排写回 yGm" 的完整链路。

穿刺目标：去掉 vector 核间累加过程，两个 cube 核的 L0C 结果直接通过 fixpipe 搬出到 GM 上
随路（atomic）累加，验证机制可行性与性能收益。

## 2. 现状机制（改动前）

尾轮流程 `CalcStreamK → CalcIterate`（conv3d_dw_v2_basic_block_arch35.h）：

- **AIC**：每个 K 段 `Compute` 后调用
  `GetTensorC(workspaceGm_[offsetCubeWorkSpaceC_], 1, true)`
  → `MovOutL0cForDeterministicRefactor` 将 L0C 以顺序线性布局 fixpipe 到本核 workspace
  （核内多段 K 通过 atomic 累加）。
- **AIV**：`ClearWorkspace` 清零本核 workspace → `DeterministicReduceKInUb` 执行二叉树核间累加
  （`DeterministicAddFunc`：读本核 ws + 邻核 ws → UB Add → `UBRearrange2Gm` 重排到最终布局写 yGm）。
- 切K两核经 `tailBlockIdx` 映射到相同输出 tile（`offsetC_` 相同），仅 K 段不同。

## 3. 代码修改（仅 1 个文件，2 处，约 10 行）

**文件**：`op_kernel/arch35/conv3d_backprop_filter_v2/conv3d_dw_v2_basic_block_arch35.h`

**改动 1 — `CalcIterateCube`（AIC 侧直出 GM）**：

```cpp
if (isComputeInner) {
    this->dw_.Compute(out2L1Params);
    if (!groupEnlarge && deterAddCoreNum_ == 2) {
        this->dw_.GetTensorC(this->yGm_[this->offsetC_], 1);
    } else {
        // 1: enable atomic add; true: enable sequential write
        this->dw_.GetTensorC(this->workspaceGm_[this->offsetCubeWorkSpaceC_], 1, true);
    }
}
```

**改动 2 — `CalcIterate` AIV 分支（去掉清零与核间累加，同步骨架全保留）**：

```cpp
if ASCEND_IS_AIV {
    if (groupEnlarge || deterAddCoreNum_ != 2) {
        this->ClearWorkspace(this->workspaceGm_[this->offsetCubeWorkSpaceC_]);
    }
    VecNotifyCube();
    this->dw_.Iterate();
    VecWaitCube();
    if (isCurIter && (groupEnlarge || deterAddCoreNum_ != 2)) {
        this->dw_.DeterministicReduceKInUb(this->yGm_[this->offsetC_], this->workspaceGm_);
    }
    ...
}
```

**要点**：
- gate 条件为 `!groupEnlarge && deterAddCoreNum_ == 2`；其余场景（deterAddCoreNum_ != 2 或
  groupEnlarge）完全走原路径，行为不变。
- AIC/AIV 全部核间同步（`CubeWaitVector`/`VecNotifyCube`/`Iterate`/`VecWaitCube`）与
  `l0cPingPongFlag_` 翻转全部保留，保证握手与索引推进节奏不变，避免死锁。
- Host 侧零改动：workspace 保留分配、tiling 不动、`Conv3dDwInitOutput` 清零流程已就位。

## 4. 正确性分析

### 4.1 直出通路复用主轮已量产机制

`GetTensorC(yGm_[offsetC_], 1)`（enSequentialWrite=false）按格式分发到
`LoadL0c2GmDkhkwkEqOne` / `LoadL0c2GmNormal` / `LoadL0c2GmBaseNUndivided` 等直出 NZ2ND
fixpipe 通路（conv_bp_filter_sub_func_store_l0c_dispatch.h），与主轮
`IterateAll(yGm_[offsetC_], 1)` 完全同款；`enAtomic=1 → SetAtomicAdd` 包住 Fixpipe，
即 GM 随路累加。切K两核 tile 坐标（`offsetC_`）相同，GM 上 atomic 求和。

### 4.2 双核同 GM 地址写入冲突问题（重点澄清）

**结论：只要统一走 atomic，不会丢写/写坏，只会正确求和。**

- 硬件对每个地址的 read-modify-write 原子执行，两核并发 atomic 加同一地址在内存侧串行化；
  唯一危险形态是"一核 atomic、另一核普通写"，本方案两核统一 `enAtomic=1`，不成立。
- 主轮 `CalSingleBasicBlock` 本身就是多段 K 对同一 tile 反复 fixpipe atomic 累加，
  说明 fixpipe+atomic 累加 GM 是已量产验证通路。
- `LoadL0c2GmBaseNUndivided` 注释明确存在"多写的部分会跟下一个核出现同地址，不同核
  atomicAdd"先例（dk 分核 padding 重叠场景），当年问题只是垃圾 padding 值的精度污染，
  而非写冲突本身。
- 初值安全：`Conv3dDwInitOutput` 清零后经 `VEC_FALG_ID` 同步（AIC 等待）才开始计算，
  不存在清零与累加赛跑。

**真正的风险点不是写冲突，而是**：

| 风险点 | 说明 | 应对 |
|---|---|---|
| 精度/确定性 | 两核各自多段 K 搬出，段间加法交错顺序不定 → fp32 逐位不确定（若每核仅一整块搬出，0+a+b 满足交换律、bit 级一致） | 穿刺接受，对 golden 比对带容差 |
| padding 污染 | fixpipe 多写 padding 区则垃圾值会被 atomic 加进真实数据 | 直出通路 nSize/baseM 已取真实值，内置防护 |
| 性能争用 | 双核对同批 cache line 的 atomic 串行化，fixpipe 带宽收益打折 | 恰是穿刺要实测的量 |

### 4.3 直出通路状态机安全性

直出 fixpipe 的 `head_`/`cinRemainLen_` 状态机（`CalcL0cParams`）按 N block 保存/恢复：
尾轮"block 外层、K 段内层"的重复同 N 调用每次恢复到 block 起始状态再推进，
跨 block 链式演进与主轮单遍一致，不串态。

### 4.4 groupEnlarge 必须排除

分组扩维（groupEnlarge）输出走 L0C → UB → vector 重排 → GM，不存在直出 GM 的 fixpipe
布局；若误入直出分支会静默丢数据。知识库中存在 streamkType=2 的分组扩维 case，
故 gate 必须保留 `!groupEnlarge`。

## 5. 已知代价（穿刺接受）

1. `deterAddCoreNum_ == 2` 的 tile 丧失逐 bit 确定性（GM atomic 交错顺序不定），
   对 golden 比对需带容差。
2. 双核同 tile atomic 争用下的性能净收益/损耗待上卡实测——这是穿刺要回答的核心问题。
3. 3510 CV 1:2 场景下两个 AIV 子核均跳过 reduce，但同步骨架保留，存在少量残留同步开销。

## 6. 验证情况

### 编译级验证（本机非 A5 环境，已通过）

- 命令：`make ascendc_bin_ascend950_conv3d_backprop_filter_v2`
  （等价于 `bash build.sh --opkernel --soc=ascend950 --ops=conv3d_backprop_filter_v2`）
- 结果：**23/23 kernel 变体重编通过，0 error / 0 failed**，
  产物时间戳均晚于头文件修改时间（确认非旧产物）。
- 改动范围自检：`git diff` 仅含上述 1 文件 2 处。

### 上卡验证（待 A5 环境执行）

1. 使用已有的 `coreStreamK == 2` 触发 shape 跑单算子；
2. y 与 golden 带容差比对，并与改前基线输出比对（应在浮点容差内一致）；
3. 可选：profiler 对比改前/改后耗时，量化去掉 vector 累加的实际收益。

## 7. 涉及文件

| 类型 | 文件 | 说明 |
|---|---|---|
| 修改 | `op_kernel/arch35/conv3d_backprop_filter_v2/conv3d_dw_v2_basic_block_arch35.h` | `CalcIterate` / `CalcIterateCube` 两处 |
| 复用（未改） | `conv3d_backprop/impl/conv_bp_filter_sub_func_store_l0c_dispatch.h` | `LoadL0c2Gm` 直出分发 + `SetAtomicAdd` |
| 复用（未改） | `conv3d_backprop/conv_bp_func_arch35.h` | `GetTensorC` 入口 |
| 复用（未改） | `conv3d_backprop_filter_v2_arch35.h` | `Conv3dDwInitOutput` 清零前置 |

回退方式：恢复 `CalcIterate` / `CalcIterateCube` 两处调用即回到原逻辑，无其它耦合。
