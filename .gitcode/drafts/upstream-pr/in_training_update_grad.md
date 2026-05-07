# Upstream PR draft -- INTrainingUpdateGrad (Ascend950)

> ⚠️ **Status**: 代码已迁移到 ops-nn 标准结构，提交在 fork worktree 上。
> 远端编译 + Ascend950 cannsim 验证**尚未完成**——交付时 NPU 远端
> (`10.176.40.17:60022/60122`) 不可达。下方测试结果引用独立工程
> `lt-INTrainingUpdateGrad/INTrainingUpdateGradCustom` 的 7/7 case PASS、
> geomean 2.7x 数据（同样的 kernel 逻辑，不同的 wiring）。
>
> 用户接手时**必须重跑**：
> 1. `bash build.sh --pkg --ops=in_training_update_grad --experimental --soc=ascend950 -j16`
> 2. `bash build_out/cann-ops-nn-custom_linux-aarch64.run --quiet --install-path=$PWD/opp`
> 3. cannsim Ascend950（参见下方"远端验证步骤"）。
> 4. 拿到 PASS 数据后更新本草稿，删掉本 ⚠️ block 与 [WIP] 前缀，再 fork PR 升级 / 跨仓 PR。

---

## 标题

```
[WIP][CANNBot] INTrainingUpdateGrad算子支持Ascend950 AscendC实现
```

## 描述

### 功能说明

实现 InstanceNorm backward training stage-1 reduce-grad 算子的 AscendC 版本。

**算子语义**（与 CANN toolkit `op_proto/inc/reduce_ops.h:1270` REG_OP(INTrainingUpdateGrad) 对齐）：

- 输入：`dy`, `x` (N, C, H, W)，`variance`, `mean` (N, C, 1, 1)
- 输出：`res_gamma`, `res_beta` (N, C, 1, 1)
- 计算：
  - `inv_std = 1 / sqrt(variance + 1e-6)`
  - `x_norm = (x - mean) * inv_std`
  - `res_gamma = sum_{h,w}(dy * x_norm)`  (per (n, c) keep-dim)
  - `res_beta  = sum_{h,w}(dy)`           (per (n, c) keep-dim)
- `EPSLON = 1e-6` 硬编码（与 CANN TBE legacy `Constant.EPSLON` 对齐），不作为属性

**支持的数据类型**（两个注册变体）：

| variant | dy   | x    | variance | mean | res_gamma | res_beta |
|---------|------|------|----------|------|-----------|----------|
| 0       | fp32 | fp32 | fp32     | fp32 | fp32      | fp32     |
| 1       | fp16 | fp16 | fp32     | fp32 | fp32      | fp32     |

输出 dtype 始终为 fp32，与 toolkit canonical 一致；fp16 dy/x 在 UB 内 widening 到 fp32 (CAST_NONE) 后再做 reduce。

**目标芯片**：`Ascend950`（`OpAICoreConfig` 也保留 `ascend910b`，兼容已有 910B 部署；本 PR 主验 Ascend950）

**交付件**：

- `experimental/norm/in_training_update_grad/CMakeLists.txt`
- `op_host/in_training_update_grad_def.cpp` — OpDef，纯定义，2 个 dtype variants × 2 个平台
- `op_host/in_training_update_grad_infershape.cpp` — `IMPL_OP_INFERSHAPE` + `InferDataType`（输出 shape (N,C,1,1)，输出 dtype 始终 fp32）
- `op_host/in_training_update_grad_tiling.cpp` — `IMPL_OP_OPTILING`，row-parallel pivot 调度
- `op_kernel/in_training_update_grad.cpp` — `template<schMode>` kernel 入口，`KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)`，TPipe 栈上分配
- `op_kernel/in_training_update_grad.h` — `Kernel` 类，per-row Kahan reduce
- `op_kernel/in_training_update_grad_tiling_data.h` — POD struct
- `op_kernel/in_training_update_grad_tiling_key.h` — `ASCENDC_TPL_ARGS_DECL`
- `examples/test_aclnn_in_training_update_grad.cpp` — aclnn 两段式 smoke test (fp32 (2,4,4,4) + 行 0 CPU 对照)

### 关联的Issue

`Fix #2307`

### 测试

**编译验证（Ascend950）**：

```bash
bash build.sh --pkg --ops=in_training_update_grad --experimental --soc=ascend950 -j16
```

⚠️ 在标准结构 + Ascend950 下的远端编译验证**尚未完成**（NPU 远端 unreachable
时本地交付）。独立工程 `lt-INTrainingUpdateGrad` 在 ascend910b 上已 7/7 PASS，
逻辑与本版本一致。

**精度验证（独立工程结果，ascend910b 真机；Ascend950 cannsim 待补）**：

| 测试用例 | shape | dtype | 状态 | rel_err |
|----------|-------|-------|------|---------|
| unet_64x64_fp32 | (8,64,64,64) | fp32 | PASS | $< 1\times 10^{-6}$ |
| resnet_layer1 | (32,64,56,56) | fp32 | PASS | $< 1\times 10^{-6}$ |
| small_HW | (16,32,4,4) | fp16 | PASS | $< 1\times 10^{-4}$ |
| non_aligned | (3,67,17,17) | fp16 | PASS | $< 1\times 10^{-4}$ |
| tight_var | (8,32,8,8) | fp32 | PASS | $\sim 8.3\times 10^{-6}$ |
| bigbatch_fp32 | (64,256,32,32) | fp32 | PASS | $< 1\times 10^{-6}$ |
| tiny | (1,4,2,2) | fp32 | PASS | $< 1\times 10^{-6}$ |

**性能验证（独立工程结果，ascend910b）**：

- 几何平均加速比：约 2.7x （相对 torch_npu baseline）
- 范围：0.82x — 7.81x（`bigbatch_fp32` 是 DMA-bound 的 sub-1x case，详 lt 项目 REVIEW.md §4）

**Ascend950 cannsim 验证（待补）**：见下方"远端验证步骤"。

### 文档更新

无

### 类型标签

- [x] 新特性
- [ ] Bug修复
- [ ] 性能优化
- [ ] 文档更新
- [ ] 其他

---

## 技术细节

### 与独立工程的差异

迁移自 `lt-INTrainingUpdateGrad/INTrainingUpdateGradCustom`（PR-ready scaffold）。在迁移到 `cann/ops-nn` 标准结构时按 `kernel-patterns.md` 红线增强：

| 项 | 独立工程 | 迁移后 |
|----|----------|--------|
| TPipe 模式 | 类成员 | 指针 + 栈分配于 entry，传 `TPipe* pipePtr` 给 Init |
| 输入队列 depth | 1 | **2 (DoubleBuffer)** — MTE2->V 重叠 |
| Kernel 类型声明 | 无 | `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)` (纯 Vector) |
| 输出搬运 | DataCopyPad 单参版本 | `DataCopyExtParams{1, myRows*sizeof(float), 0,0,0}` |
| 行内 fp16 cast | CAST_NONE | 同（保留 widening exact 注释） |
| 行尾 sqrt | CCE intrinsic `sqrt(float)` | 同（注释强调非 libm `sqrtf`） |
| Tiling 定义 | 宏 BEGIN_TILING_DATA_DEF | C++ POD struct (`INTrainingUpdateGradTilingData`) |
| Tiling 注册 | 类内 `SetTiling(...)` | 独立 `IMPL_OP_OPTILING(...)` 宏 |
| InferShape/InferDataType | 类内 `SetInferShape(...)` | 独立 `IMPL_OP_INFERSHAPE(...)` 宏，分离到 `*_infershape.cpp` |
| 平台 | ascend910b only | ascend910b + **ascend950** (主验) |

### 并行策略

- `totalRows = N * C`, `rowSize = H * W`
- pivot 分配：`baseRows + (blockId < pivot ? 1 : 0)`，前 pivot 个核多分一行
- 每行独立 reduce，无跨核同步

### 精度保证

- 内部一律 fp32：fp16 dy/x 在 UB 内 widening 后做所有计算
- Per-row Kahan compensation 跨 tile 累加
- 分块 ReduceSum（CHUNK=256）保持单次 reduce 树的精度
- `inv_std` 由 CCE 标量 intrinsic `sqrt(float)` 计算

### 内存预算

- `MAX_TILE_SIZE = 4096` fp32 elements (~16 KB)
- 每核 UB 工作集：2 个 input queue × 2 (depth) × tileSize × sizeof(T) + 5 个 fp32 scratch buf × tileSize × 4 + 2 个 output queue (myRows fp32)
- fp32 path: ≈ 144 KB（910B 上限 192 KB / 950 上限 256 KB），余量足够

---

## 用户手工验证 + 提交流程

### 1. push 到 fork

(在 worktree 内，已 lock `branch.*.remote = origin`)：

```bash
cd /workspace/ops-nn/.claude/worktrees/in_training_update_grad
git push -u origin feat/add-experimental-in_training_update_grad
```

### 2. 远端验证（Ascend950 cannsim on a2）

NPU 容器恢复连通后：

```bash
NPU=/root/.claude/skills/remote-cann-development/scripts/npu.py

# (a) 同步 worktree 到 a2
uv run $NPU -w /workspace/ops-nn/.claude/worktrees/in_training_update_grad sync push a2

# (b) 编译 ascend950 算子包
uv run $NPU exec a2 '
cd /workspace/ops-nn.worktrees/in_training_update_grad
bash build.sh --pkg --ops=in_training_update_grad --experimental --soc=ascend950 -j16
'

# (c) 安装到本地 opp
uv run $NPU exec a2 '
cd /workspace/ops-nn.worktrees/in_training_update_grad
bash build_out/cann-ops-nn-custom_linux-aarch64.run --quiet --install-path=$PWD/opp
ls opp/vendors/custom_nn/op_impl/ai_core/tbe/kernel/ascend950/in_training_update_grad/
'

# (d) 编译 aclnn smoke test
uv run $NPU exec a2 '
cd /workspace/ops-nn.worktrees/in_training_update_grad
OPP=$PWD/opp/vendors/custom_nn
ASC=/usr/local/Ascend/cann-9.0.0-beta.2
g++ -std=c++17 -O2 \
  -I$ASC/include -I$ASC/aarch64-linux/include \
  -I$OPP/op_api/include \
  -L$ASC/aarch64-linux/lib64 -L$OPP/op_api/lib \
  -o examples/test_aclnn_in_training_update_grad \
  experimental/norm/in_training_update_grad/examples/test_aclnn_in_training_update_grad.cpp \
  -lascendcl -lcust_opapi -lnnopbase \
  -Wl,-rpath,$ASC/aarch64-linux/lib64:$OPP/op_api/lib
'

# (e) 跑 cannsim Ascend950（按 cannsim-on-a2-workaround：libnpu_drv.so 已替换 / device 0）
uv run $NPU exec a2 '
cd /workspace/ops-nn.worktrees/in_training_update_grad/examples
source /workspace/ops-nn.worktrees/in_training_update_grad/opp/vendors/custom_nn/bin/set_env.bash
export ASCEND_RT_VISIBLE_DEVICES=0
/usr/local/Ascend/cann-9.0.0-beta.2/bin/cannsim record -s Ascend950 ./test_aclnn_in_training_update_grad 2>&1 | tail -40
LATEST=$(ls -1dt cannsim_2026* | head -1)
grep -E "^\[PASS|^\[FAIL|SUMMARY|diff_rg|diff_rb" $LATEST/cannsim.log || true
'
```

拿到 cannsim PASS 数据后，把"Ascend950 cannsim 验证（待补）"块替换为：

```
**Ascend950 cannsim**: N/N PASS, max_err_fp32=..., max_err_fp16=...
```

并把 ⚠️ status block 删掉、`[WIP]` 前缀去掉。

### 3. fork-internal [WIP] PR

```bash
gc pr create -R fanyuwei_math/ops-nn \
  --head feat/add-experimental-in_training_update_grad \
  --base master \
  --title "[WIP][CANNBot] INTrainingUpdateGrad算子支持Ascend950 AscendC实现" \
  --body-file .gitcode/drafts/upstream-pr/in_training_update_grad.md
```

### 4. （Ascend950 cannsim 通过后）跨仓 PR 由您手工提交

```bash
gc pr create -R cann/ops-nn \
  --head fanyuwei_math:feat/add-experimental-in_training_update_grad \
  --base master \
  --title "[CANNBot] INTrainingUpdateGrad算子支持Ascend950 AscendC实现" \
  --body-file .gitcode/drafts/upstream-pr/in_training_update_grad.md
```

跨仓 PR 创建后，**您手工**评论 `compile` 触发 cann-bot CI（HARD RULE: AI 不做这一步）。
