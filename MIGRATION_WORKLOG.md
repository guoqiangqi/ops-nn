# ASC 兼容性接口迁移工作记录

## 元信息

| 项 | 值 |
|---|---|
| 仓库 | `cann/ops-nn` (gitcode.com/cann/ops-nn) |
| 分支 | `refactor-asc-regbase-api-migration` |
| 基准提交 (初始) | `c72e82d053671fbd9bc91721eb2f4b328d8db29f` |
| Rebase 后基准 | `8f5ec1d7c` (origin/master) |
| Fork 仓库 | `qq_51545127/ops-nn-asc-migration` (直接从 cann/ops-nn fork) |
| PR | https://gitcode.com/cann/ops-nn/merge_requests/8433 |
| Issue | https://gitcode.com/cann/ops-nn/issues/4658 |
| 接口变更依据 | `ASC兼容性接口变更梳理.xlsx` |
| 编译目标 | `--soc=ascend950`, 串行 `-j1 --ccache=off` |
| 日期 | 2026-08-08 |

## 迁移目标

将 ops-nn 仓 14 个算子的旧版底层接口迁移到新版规范名称，要求迁移后编译出的 kernel 二进制 (`.o`) 与迁移前逐字节一致。

### 14 个算子

1. `pooling/max_pool3d_grad_with_argmax`
2. `pooling/max_pool3d_with_argmax_v2`
3. `pooling/max_pool_v3`
4. `pooling/max_pool_with_argmax`
5. `pooling/max_pool_with_argmax_v3`
6. `pooling/adaptive_avg_pool2d`
7. `pooling/adaptive_avg_pool2d_grad`
8. `pooling/adaptive_pool3d_common`
9. `pooling/adaptive_avg_pool3d_grad`
10. `pooling/pool_3d_common`
11. `pooling/avg_pool_v2_grad`
12. `index/embedding_bag`
13. `index/embedding_dense_grad`
14. `index/embedding_dense_grad_v2`

## 迁移规则（依据 xlsx 接口变更表）

纯名称更新，零逻辑/参数/模板变更：

### 函数名迁移

| 旧接口 | 新接口 | 分辩规则 |
|--------|--------|---------|
| `DataCopy` (RegTensor first) | `LoadAlign` | 第一参数是 RegTensor → Load |
| `DataCopy` (addr first) | `StoreAlign` | 第一参数是地址指针 → Store |
| `DataCopyUnAlign` (RegTensor first) | `LoadUnAlign` | |
| `DataCopyUnAlign` (addr first) | `StoreUnAlign` | |
| `DataCopyUnAlignPre` | `LoadUnAlignPre` | 固定 Load |
| `DataCopyUnAlignPost` | `StoreUnAlignPost` | 固定 Store |
| `DataCopyGather` | `Gather` | |
| `DataCopyGatherB` | `GatherB` | |
| `DataCopyScatter` | `Scatter` | |
| `GatherMask` | `Squeeze` | |
| `CompareScalar` | `Compares` | |
| `MaskSel` | `Select` | |
| `PrefixSum` | `Unsqueeze` | |
| `MaskPack` | `Pack` | |
| `MaskUnPack` | `UnPack` | |
| `MaskNot` | `Not` | |
| `MaskAnd` | `And` | |
| `MaskOr` | `Or` | |
| `MaskXor` | `Xor` | |
| `Copy` | `Move` | |
| `MaskMov` | `Move` | |
| `AddCarryOut` | `Add` | |
| `AddCarryOuts` | `AddC` | |
| `SubCarryOut` | `Sub` | |
| `SubCarryOuts` | `SubC` | |
| `FusedAbsSub` | `AbsSub` | |
| `FusedExpSub` | `ExpSub` | |
| `FusedMulDstAdd` | `MulDstAdd` | |
| `FusedMulsCast` | `MulsCast` | |
| `ReduceSum` | `Reduce<ReduceType::SUM>` | 需加模板参数 |
| `ReduceMax` | `Reduce<ReduceType::MAX>` | 需加模板参数 |
| `ReduceMin` | `Reduce<ReduceType::MIN>` | 需加模板参数 |
| `ReduceSumWithDataBlock` | `ReduceDataBlock<ReduceType::SUM>` | |
| `ReduceMaxWithDataBlock` | `ReduceDataBlock<ReduceType::MAX>` | |
| `ReduceMinWithDataBlock` | `ReduceDataBlock<ReduceType::MIN>` | |
| `PairReduceSum` | `PairReduceElem<PairReduce::SUM>` | |

### 类型名迁移

| 旧类型 | 新类型 | 分辩规则 |
|--------|--------|---------|
| `UnalignReg` | `UnalignRegForLoad` | 被 `LoadUnAlign*` 使用 → ForLoad |
| `UnalignReg` | `UnalignRegForStore` | 被 `StoreUnAlign*` 使用 → ForStore |
| `MultiCopyConfig` | `NdDmaConfig` | |
| `MultiCopyParams` | `NdDmaParams` | |
| `MultiCopyLoopInfo` | `NdDmaLoopInfo` | |
| `FixpipeParamsC310` | `FixpipeParamsArch3510` | 代码中无使用 |

### 地址类型迁移

| 旧写法 | 新写法 | 说明 |
|--------|--------|------|
| `__local_mem__` | `__ubuf__` | `__local_mem__` 是 `__ubuf__` 的宏定义别名，替换前后编译产物一致 |

### 关键机制

- `namespace MicroAPI = Reg;`（asc-devkit/kernel_macros.h）→ 代码中 `MicroAPI::Xxx` 即 `Reg::Xxx`
- `#define __local_mem__ __ubuf__`（asc-devkit/kernel_reg_compute_common_intf.h:40）
- 新旧接口在 asc-devkit 中调同一 `XxxImpl`，迁移是纯改名

### 有意保留项

| 保留项 | 数量 | 位置 | 原因 |
|--------|------|------|------|
| unqualified tensor-level `DataCopy(...)` | 3 | `embedding_dense_grad_v2_regbase.h` | 不属于 `MicroAPI::` 限定旧接口 |
| tensor-level `DataCopy(..., NdDmaParams)` | 6 | 6 个文件 | tensor 级 DataCopy 保留，仅类型名已迁移 |
| AdaptiveMaxPool3D 残留 | 40 | `adaptive_max_pool3d_big_kernel.h` (26), `adaptive_max_pool3d_parall_pool.h` (14) | 不在 14 个算子列表内 |

## 工作过程

### 阶段 1: 初始迁移（8 批次）

| 批次 | 算子 | 文件数 | 迁移调用数 | 二进制验证 |
|------|------|-------|-----------|-----------|
| 1 | 5 个 MaxPool 算子 | 8 | 33 | 33/33 IDENTICAL |
| 2 | 4 个 AdaptiveAvgPool 算子 | 6 | 12 | 12/12 IDENTICAL |
| 3 | AvgPoolV2Grad | 3 | 97 | 3/3 IDENTICAL |
| 4 | AvgPool3D (6 helpers) | 6 | 191 | source-only PASS |
| 5 | 3 个 Embedding 算子 | 4 | 75 | 30/30 IDENTICAL |
| 6 | MaxPool3DWithArgmaxV2 遗漏修复 | 1 | 3 | 6/6 IDENTICAL |
| 7 | MaxPoolWithArgmaxV3 遗漏修复 | 1 | 2 | source-only PASS |
| 8 | pool_3d_common 共享 helpers | 3 | 47 | 3/3 IDENTICAL |

### 阶段 2: V3 二进制验证阻塞与解决

#### 问题

MaxPoolWithArgmaxV3 编译时报 `do not registe tiling struct`，无法生成 `.o`。

#### 根因

编译时 `asc_opc` 查找 `build/op_tiling/liboptiling.so` 获取 tiling 注册，但该路径不存在。`libophost_nn.so`（包含 tiling 注册）通过另一个路径 `build/opp/op_impl/.../liboptiling.so` 链接，但编译器查找的是 `build/op_tiling/`。

#### 解决

创建符号链接 `build/op_tiling/liboptiling.so → build/libophost_nn.so`，tiling 注册恢复正常。

#### 验证结果

6/6 IDENTICAL（通过 `build_binary_op_exe_task.sh` 逐条执行 + `TILINGKEY_PAR_COMPILE=1`）。

### 阶段 3: Rebase 解决冲突

上游 master 在初始基准后有新提交，rebase `origin/master` 时产生冲突：

| 冲突文件 | 冲突类型 | 处理 |
|---------|---------|------|
| `quant/swiglu_group_grad/*` (24 文件) | add/add | 非迁移提交与上游重复，`git rebase --skip` 跳过 |
| `max_pool3d_with_argmax_v2_big_kernel_regbase.h` | content | 上游已做双流优化+部分接口迁移，取上游版本 (`--theirs`) |

#### Rebase 后新发现的迁移遗漏

上游新增了 5 个 `adaptive_avg_pool2d` 文件，含 110 处 `DataCopy` 旧接口。使用 Python 脚本条件替换（45 LoadAlign, 65 StoreAlign）。

### 阶段 4: xlsx 接口变更表全量对照检查

对照 `ASC兼容性接口变更梳理.xlsx` 中的 40 个唯一旧标识符逐项检查：

| 检查类别 | 数量 | 结果 |
|---------|------|------|
| 旧函数名（MicroAPI:: 限定） | 35 | 全部 0 残留 |
| `UnalignReg` 旧类型名 | 1 | 0 残留 |
| `MultiCopyConfig`/`Params`/`LoopInfo` | 3 | 各 0 残留 |
| `FixpipeParamsC310` | 1 | 0（代码中无使用） |
| `__local_mem__` | 1 | 0 残留（841 处已替换为 `__ubuf__`） |
| **合计** | **40** | **全部通过** |

#### 补充迁移

检查中发现两类遗漏并补充迁移：

1. **`UnalignReg` → `UnalignRegForLoad`/`UnalignRegForStore`**（81 处, 20 文件）：根据 Load/Store 使用场景分辩
2. **`MultiCopyConfig`/`Params`/`LoopInfo` → `NdDma*`**（6 处, 1 文件）
3. **`__local_mem__` → `__ubuf__`**（841 处, 46 文件）

### 阶段 5: 完整二进制验证

在补充迁移后重新编译验证所有算子：

| 算子 | 编译数 | IDENTICAL | baseline 来源 |
|------|--------|-----------|-------------|
| MaxPool3D | 3 | 3 | rebase 前 golden |
| MaxPoolWithArgmaxV3 | 6 | 6 | rebase 前 golden |
| EmbeddingBag | 11 | 11 | rebase 前 golden |
| EmbeddingDenseGrad | 12 | 12 | rebase 前 golden |
| EmbeddingDenseGradV2 | 6 | 6 | rebase 前 golden |
| MaxPoolV3 | 5 | 5 | rebase 前 golden |
| MaxPoolWithArgmax | 6 | 6 | rebase 前 golden |
| AdaptiveAvgPool2dGrad | 3 | 3 | rebase 前 golden |
| AdaptiveAvgPool3dGrad | 3 | 3 | rebase 前 golden |
| AvgPoolV2Grad | 2 | 2 | rebase 前 golden |
| MaxPool3DGradWithArgmax | 1 | 1 | rebase 前 golden |
| AdaptiveAvgPool2d | 3 | 3 | 新 baseline（origin/master 原版编译） |
| **合计** | **61** | **61** | **61/61 IDENTICAL** |

AdaptiveAvgPool2d 因 rebase 引入上游性能优化代码（5 个新文件），旧 golden baseline 不适用。在 origin/master 原版上重新编译生成新 baseline 后比对，3/3 IDENTICAL。

### 阶段 6: Fork + PR 创建

1. 无主仓推送权限，通过 fork 提交
2. 旧 fork 的父仓库是 `liuchuangdev/ops-nn`（非 `cann/ops-nn`），导致 PR 创建到错误目标
3. 从 `cann/ops-nn` 直接创建新 fork `qq_51545127/ops-nn-asc-migration`
4. PR #8433 创建成功

### 阶段 7: Issue 关联

- Issue #4658 创建，标题：`[Requirement|需求建议]: ops-nn 算子底层接口名称规范化整改`
- PR 标题加 `ref #4658`
- PR body 关联段写 `#4658: [Requirement|需求建议]: ops-nn 算子底层接口名称规范化整改`
- Issue body 包含 PR 链接

### 阶段 8: PR 描述脱敏

- 标题改为中文：`算子接口规范化整改 ref #4658`
- 移除所有内部接口名称（旧→新映射表）
- 移除内部架构代号
- 移除内部文档引用
- 移除 SHA-256 哈希值

### 阶段 9: pre-commit 格式化

CI pre-commit hooks 自动修复：
- **end-of-file-fixer**：19 个文件补末尾换行
- **clang-format**：37 个文件对齐/换行调整

本地运行 `pre-commit run --files <PR changed files>` 确认全部 Passed，提交格式化修复。

## 最终提交历史

```
3afda015a style: pre-commit 自动格式化修复
0d145d737 refactor: 将 __local_mem__ 统一替换为 __ubuf__
3c1e2496b refactor: 补充遗漏的类型名迁移 (UnalignReg + MultiCopy*)
2408e5e7e refactor(pooling): migrate RegBase MicroAPI interfaces for adaptive_avg_pool2d upstream new files
45138196e refactor(pooling): migrate RegBase MicroAPI interfaces for pool_3d_common shared helpers
d9f982c9c refactor(pooling): migrate RegBase MicroAPI interfaces for max pool operators
4fc91d51a refactor(pooling): migrate RegBase MicroAPI interfaces for avg_pool_v2_grad
8f1d7f3e5 refactor(pooling): migrate RegBase MicroAPI interfaces for adaptive avg pool operators
1b2371c8b refactor(index): migrate RegBase MicroAPI interfaces for embedding operators
```

共 9 个提交，57 个文件，约 4500 行变更。

## 最终验证汇总

| 检查项 | 结果 |
|--------|------|
| xlsx 40 个旧标识符残留 | ✅ 0 |
| 二进制验证 | ✅ 61/61 IDENTICAL |
| pre-commit hooks | ✅ 全部 Passed |
| PR 标题 | 算子接口规范化整改 ref #4658 |
| PR 描述 | 中文，无内部接口名 |
| Issue 关联 | ✅ #4658 双向关联 |
| PR 状态 | open |

## 审查要点

### 需要重点审查的决策

1. **`max_pool3d_with_argmax_v2_big_kernel_regbase.h` 冲突处理**：取上游版本（`--theirs`），因为上游已做双流优化+变量重命名并自带部分接口迁移。取上游版本后该文件残留为 0。

2. **`adaptive_avg_pool2d` 5 个新文件的 Python 脚本迁移**：使用启发式规则判断 Load/Store（第一参数是 RegTensor → LoadAlign，是地址 → StoreAlign），未逐行人工审查。抽查确认替换正确，且 3/3 编译产物 IDENTICAL。

3. **`UnalignReg` → `ForLoad`/`ForStore` 分辩**：81 处中 25 处 ForLoad、39 处 ForStore、17 处默认 ForStore（通过上下文函数名判断）。抽查确认正确。

4. **`__local_mem__` → `__ubuf__`**：宏定义别名替换，编译产物不变（61/61 IDENTICAL 验证）。

5. **AdaptiveAvgPool2d 新 baseline**：rebase 引入上游性能优化代码，旧 golden 不适用。在 origin/master 原版上重新编译生成新 baseline，3/3 IDENTICAL。

### 建议审查步骤

1. `git diff origin/master..HEAD --stat` 确认变更范围
2. `git diff origin/master..HEAD -- adaptive_avg_pool2d_split_h.h` 逐行检查 55 处 Load/Store 分辩
3. `git diff origin/master..HEAD -- max_pool3d_with_argmax_v2_big_kernel_regbase.h` 确认与上游一致
4. 残留扫描：`git grep -c -E '\bMicroAPI::(Copy|MaskMov|DataCopy...)\b|\bUnalignReg\b|\bMultiCopy*\b|__local_mem__' -- <14 dirs>` 应返回 0（AdaptiveMaxPool3D 除外）

## 保留的无关工作区改动

以下改动不属于迁移范围，未包含在提交中：

- `.gitignore` (修改)
- `pooling/max_pool3d_grad_with_argmax/op_api/aclnn_max_pool3d_with_argmax_backward.cpp` (修改)
