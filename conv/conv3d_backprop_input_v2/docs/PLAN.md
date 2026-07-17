# Conv3DBackpropInputV2 arch35 蛇形走位 迭代执行计划

## 1. 概述

| 项目 | 内容 |
|-----|------|
| 特性名称 | 蛇形走位（Serpentine Traversal） |
| 目标算子 | Conv3DBackpropInputV2 |
| 目标架构 | arch35 (Ascend950, DAV_3510) |
| 关联文档 | [DESIGN_serpentine.md](./DESIGN_serpentine.md) |
| 涉及模板 | InnerProduct (优先级101)、KernelSplit (优先级98) |

### 1.1 TilingKey 矩阵

arch35 共 12 个合法 TilingKey 组合，蛇形走位影响以下关键模板：

| TilingKey 组合特征 | kernelSplitMode | loadB1Condition | 蛇形影响 |
|-------------------|----------------|-----------------|---------|
| InnerProduct + NCDHW | TPL_NO_SPLIT_KERNEL (0) | TPL_GM_TO_L1 (0) | ✅ 直接生效 |
| InnerProduct + C04 | TPL_NO_SPLIT_KERNEL (0) | TPL_VEC_TO_L1_C04 (1) | ✅ 直接生效 |
| InnerProduct + 切HkWk | TPL_NO_SPLIT_KERNEL (0) | TPL_GM_TO_L1_NO_HK (2) / NO_HK_WK (3) | ✅ 直接生效 |
| KernelSplit HW | TPL_SPLIT_KERNEL_HW (1) | TPL_GM_TO_L1 (0) | ✅ 直接生效 |
| KernelSplit H | TPL_SPLIT_KERNEL_H (2) | TPL_GM_TO_L1 (0) | ✅ 直接生效 |
| Group Conv (Enlarge) | TPL_NO_SPLIT_KERNEL (0) | TPL_GM_TO_L1 (0) | ✅ 直接生效 |

### 1.2 现有测试基线

| 测试类型 | 文件位置 | 用例数 | 蛇形影响 |
|---------|---------|-------|---------|
| UT (arch35 tiling) | `tests/ut/op_host/test_conv3d_backprop_input_v2_arch35_tiling.cpp` | 40+ | ⚠️ `TilingData2Str` 未解析 `enableSerpentine` 字段 |
| ST (arch35) | `tests/st/arch35/ttk_kernel_conv3d_backprop_input_v2.csv` | 16 | 精度用例，蛇形不改变计算结果 |

---

## 2. 迭代一：核心实现（已完成 ✅）

### 2.1 迭代目标

完成蛇形走位的 TilingData 结构、Host 侧准入判断、Kernel 侧遍历算法的实现，并通过编译验证。

### 2.2 任务清单

| 任务类型 | 任务内容 | 验证标准 | 状态 |
|---------|---------|---------|------|
| 代码开发 | TilingData 新增 `enableSerpentine` 字段 | 结构体 8 字节对齐 | ✅ 完成 |
| 代码开发 | Host 侧 `CheckSerpentineEnable` 准入判断 | mCnt≥2 且 nCnt≥2 时返回 true | ✅ 完成 |
| 代码开发 | `SetTilingCondition` 设置标志（inner_product + kernel_split） | 两个模板均设置 | ✅ 完成 |
| 代码开发 | `SetCommonTilingData` 写入 `dxt.enableSerpentine` | 字段正确写入 | ✅ 完成 |
| 代码开发 | Kernel 侧 `ApplySerpentineTraversal` 方法 | 三种 loopDirect 均正确翻转 | ✅ 完成 |
| 代码开发 | `CalBasicBlockIdx` 末尾调用蛇形翻转 | inner_product + kernel_split 均调用 | ✅ 完成 |
| 编译验证 | Host 侧编译 `ophost_nn_tiling_obj` | 100% 无错误 | ✅ 通过 |
| 编译验证 | Kernel 编译 `ascendc_bin_ascend950_conv3d_backprop_input_v2` | 100% 无错误 | ✅ 通过 |

### 2.3 交付件

| 文件 | 修改类型 | 行数变化 |
|------|---------|---------|
| `conv3d_backprop_input_v2_tiling_data.h` | 新增字段 | +1 |
| `conv3d_dx_rowc_block.h` | 新增方法+成员+调用 | +23 |
| `conv3d_dx_kernel_split_block.h` | 新增读取+调用 | +2 |
| `conv3d_backprop_input_v2_common.h` | 新增标志 | +1 |
| `conv3d_backprop_input_v2_inner_product_tiling.h` | 声明方法 | +1 |
| `conv3d_backprop_input_v2_inner_product_tiling.cpp` | 实现+设置+打印 | +14 |
| `conv3d_backprop_input_v2_kernel_split_tiling.cpp` | 设置+打印 | +4 |

---

## 3. 迭代二：UT 测试覆盖（待执行）

### 3.1 迭代目标

更新 UT 测试框架，使其能验证 `enableSerpentine` 字段，并补充蛇形走位专项测试用例。

### 3.2 穿刺列表

> 基于现有 UT 框架，选择能触发蛇形走位的关键场景

| 任务类型 | 测试场景 | TilingKey 特征 | 预期 enableSerpentine | 说明 |
|---------|---------|---------------|----------------------|------|
| 主线 | 更新 `TilingData2Str` 解析函数 | - | - | 扩展解析范围覆盖新增字段 |
| 穿刺1 | 大 M 大 N（mCnt≥2, nCnt≥2） | InnerProduct + NCDHW | 1 (启用) | 蛇形走位核心场景 |
| 穿刺2 | 小 M 或小 N（mCnt<2 或 nCnt<2） | InnerProduct + NCDHW | 0 (不启用) | 准入条件边界 |
| 穿刺3 | KernelSplit HW 大 shape | KernelSplit + HW | 1 (启用) | kernel_split 蛇形场景 |
| 穿刺4 | 知识库 Tiling | Repo hit | 0 (不启用) | 向后兼容验证 |

**并行要求**：主线 + 穿刺1 + 穿刺2 + 穿刺3 + 穿刺4 必须同一次响应发起

### 3.3 详细任务

#### 3.3.1 更新 TilingData2Str 解析函数

**文件**：`tests/ut/op_host/test_conv3d_backprop_input_v2_arch35_tiling.cpp`

**修改内容**：在现有解析逻辑末尾（`kwDilation` 之后），补充解析 `hoExpand`、`woExpand`、`dkHkWk`、`hkWk`、`enableSerpentine` 字段。

```cpp
// 现有解析到 2个u32 (khDilation, kwDilation) 结束
// 需补充:
// 2个u32 (hoExpand, woExpand)
// 2个u64 (dkHkWk, hkWk)
// 1个u8 (enableSerpentine) + 7字节padding
```

**影响**：所有现有测试用例的 `tiling_data` 预期字符串需追加新增字段的值。

#### 3.3.2 更新现有用例预期值

对现有 40+ 个用例，逐个计算追加字段的预期值：

| 字段 | 计算方式 |
|------|---------|
| `hoExpand` | `(dedy_h - 1) * stride_h + 1` |
| `woExpand` | `(dedy_w - 1) * stride_w + 1` |
| `dkHkWk` | `kernel_d * kernel_h * kernel_w` |
| `hkWk` | `kernel_h * kernel_w` |
| `enableSerpentine` | 根据 mCnt≥2 && nCnt≥2 判断 |

#### 3.3.3 新增蛇形走位专项用例

| 用例名 | shape 特征 | 预期蛇形 | 验证目标 |
|-------|-----------|---------|---------|
| `conv3d_dx_serpentine_large_mn` | hi×wi > 512, cin > 256 | 1 | 大 shape 启用蛇形 |
| `conv3d_dx_serpentine_small_m` | hi×wi < 256 | 0 | 小 M 不启用 |
| `conv3d_dx_serpentine_small_n` | cin < 32 | 0 | 小 N 不启用 |
| `conv3d_dx_serpentine_ks_hw` | kernel_split HW, 大 shape | 1 | kernel_split 启用蛇形 |

### 3.4 整合目标

更新后的 UT 全量通过，覆盖：
- 所有原有用例（预期值更新后）
- 4 个蛇形走位专项用例
- `enableSerpentine` 字段被正确验证

### 3.5 穿刺结果判定

| 状态 | 处理 |
|------|------|
| ✅ 成功 | UT 全量通过，进入迭代三 |
| ⚠️ 部分成功 | 修复失败的用例，重新验证 |
| ❌ 失败 | 分析 tiling 逻辑，修正 `CheckSerpentineEnable` 准入条件 |

---

## 4. 迭代三：ST 精度验证与性能验证（待执行）

### 4.1 迭代目标

验证蛇形走位不引入精度问题，并通过性能对比确认优化收益。

### 4.2 精度验证穿刺列表

> 蛇形走位仅改变遍历顺序，理论上无精度影响，但需全量回归

| 任务类型 | 测试场景 | dtype | 说明 |
|---------|---------|-------|------|
| 穿刺1 | 大 M 大 N fp16 | fp16 | 蛇形核心场景精度 |
| 穿刺2 | 大 M 大 N bf16 | bf16 | bf16 精度验证 |
| 穿刺3 | 大 M 大 N fp32 | fp32 | fp32 精度验证 |
| 穿刺4 | KernelSplit HW 大 shape | fp16/bf16 | kernel_split 蛇形精度 |

**精度标准**：参考 `ops-precision-standard` 技能
- fp16/bf16: atol=0.001, rtol=0.001
- fp32: atol=0.0001, rtol=0.0001

### 4.3 性能验证穿刺列表

> 对比启用/禁用蛇形走位的性能差异

| 任务类型 | 测试场景 | loopDirect | 对比指标 | 预期收益 |
|---------|---------|-----------|---------|---------|
| 穿刺1 | M=N 大 shape, dk>1 | LOOP_MDN | MTE2 耗时 | B矩阵 L1 复用提升 |
| 穿刺2 | M>N, hk>1 | LOOP_DMN | MTE2 耗时 | B矩阵 L1 复用提升 |
| 穿刺3 | N>M, dk=1,hk=1 | LOOP_DNM | MTE2 耗时 | A矩阵 L1 复用提升 |
| 穿刺4 | KernelSplit HW | LOOP_DMN | MTE2 耗时 | B矩阵 L1 复用提升 |

**性能对比方法**：
1. 禁用蛇形：临时设置 `enableSerpentine=0` 编译运行
2. 启用蛇形：正常编译运行
3. 使用 `ops-profiling` 技能采集 MTE2/MMAD 耗时对比

### 4.4 全覆盖目标

| 覆盖维度 | 内容 | 说明 |
|---------|------|------|
| 全 dtype | fp16, fp32, bf16, int8, fp8 | 精度无退化 |
| 全模板 | InnerProduct, KernelSplit HW, KernelSplit H | 蛇形均正确 |
| 全 loopDirect | LOOP_DMN, LOOP_DNM, LOOP_MDN | 三种遍历方向均验证 |
| 边界 case | mCnt=1, nCnt=1, mCnt=2, nCnt=2 | 边界自动失效 |
| 性能 case | 4 个性能穿刺场景 | MTE2 有收益或持平 |

### 4.5 穿刺结果判定

| 状态 | 处理 |
|------|------|
| ✅ 成功 | 精度全通过 + 性能有收益或持平 → 特性交付 |
| ⚠️ 部分成功 | 精度通过但部分场景性能退化 → 分析退化场景，调整准入条件 |
| ❌ 失败 | 精度不通过 → 回退实现，重新分析偏移计算逻辑 |

---

## 5. 迭代时间线

| 迭代 | 周期 | 交付物 | 依赖 |
|------|------|-------|------|
| 迭代一 | 已完成 | 核心代码 + 编译通过 + 设计文档 | 无 |
| 迭代二 | 待启动 | UT 测试更新 + 专项用例 + 全量通过 | 迭代一 |
| 迭代三 | 待启动 | ST 精度回归 + 性能对比报告 | 迭代二 |

---

## 6. 风险与应对

| 风险 | 概率 | 影响 | 应对措施 |
|------|------|------|---------|
| UT 预期值更新工作量大（40+用例） | 高 | 迭代二延期 | 可编写脚本自动计算追加字段值 |
| 知识库 Tiling 场景蛇形未生效 | 低 | 无功能影响 | 设计已保证默认值 0，向后兼容 |
| 性能无收益或退化 | 中 | 特性价值降低 | 迭代三穿刺结果指导准入条件调整 |
| KernelSplit H 场景 mCoreIdx_ 越界 | 低 | 计算错误 | 蛇形翻转 nCoreIdx_ 不影响 mCoreIdx_，已分析安全 |

---

## 7. 修订记录

| 版本 | 日期 | 修改人 | 修改内容 |
|------|------|-------|---------|
| 1.0 | 2026-07-17 | - | 初始版本：基于已完成迭代一，规划迭代二、三 |
