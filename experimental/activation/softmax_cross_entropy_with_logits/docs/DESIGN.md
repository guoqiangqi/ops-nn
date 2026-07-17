# SoftmaxCrossEntropyWithLogits 设计文档

## 1. 概述

### 1.1 基本信息

| 项目 | 内容 |
|-----|------|
| 算子名称 | SoftmaxCrossEntropyWithLogits |
| 算子类别 | Loss / Norm（含末轴 Reduction） |
| 支持数据类型 | float32 / float16 / bfloat16 |
| **目标芯片** | Ascend910B |
| **目标架构** | DAV_2201（arch22） |

### 1.2 算子功能

计算 softmax 交叉熵代价，与 TensorFlow `SoftmaxCrossEntropyWithLogits` 及昇腾内置 TBE 算子语义一致。两输入同形状（不广播），规约轴为最后一维（类别轴 C），输出每样本损失 `loss` 与反向梯度 `backprop`。

### 1.3 数学公式

```
m        = max(features, axis=-1, keepdim)
sub      = features - m
exp      = e^sub
s        = sum(exp, axis=-1, keepdim)
softmax  = exp / s
logsm    = sub - log(s)
loss     = -sum(labels * logsm, axis=-1)   # 形状 = features 去掉末轴
backprop = softmax - labels                 # 形状 = features
```

减最大值（`sub = features - m`）保证 exp 不上溢，是数值稳定的关键。

---

## 2. 架构设计

### 2.1 逻辑视图

| 模块 | 职责 | 核心文件 |
|------|------|---------|
| **op_api** | ACLNN 接口层（由 OpDef 自动生成）：对外暴露 `aclnnSoftmaxCrossEntropyWithLogits` | `aclnn_softmax_cross_entropy_with_logits.{h,cpp}`（autogen） |
| **op_host** | 算子定义、Shape/DataType 推导、Tiling 切分 | `_def.cpp`, `_proto.cpp`, `_tiling.cpp`, `_tiling.h` |
| **op_kernel** | NPU 计算逻辑（Init/Compute/CopyOut） | `softmax_cross_entropy_with_logits.cpp` |

**模块依赖**：

```
aclnnSoftmaxCrossEntropyWithLogitsGetWorkspaceSize() ──▶ op_host (Tiling4...)
aclnnSoftmaxCrossEntropyWithLogits()                 ──▶ op_kernel (kernel 执行)
```

### 2.2 开发视图

```
softmax_cross_entropy_with_logits/
├── CMakeLists.txt
├── README.md
├── docs/{REQUIREMENTS.md, DESIGN.md, aclnnSoftmaxCrossEntropyWithLogits.md}
├── examples/AclNNInvocationNaive/{main.cpp, gen_data.py, verify_result.py, run.sh, CMakeLists.txt}
├── op_host/
│   ├── softmax_cross_entropy_with_logits_def.cpp        # OpDef 原型注册（OP_ADD）
│   ├── softmax_cross_entropy_with_logits_proto.cpp      # IMPL_OP_INFERSHAPE（Shape + DataType）
│   ├── softmax_cross_entropy_with_logits_tiling.cpp     # IMPL_OP_OPTILING（Tiling4...）
│   └── softmax_cross_entropy_with_logits_tiling.h       # TilingData 定义
├── op_kernel/
│   └── softmax_cross_entropy_with_logits.cpp            # 模板化 kernel（DTYPE_FEATURES）
└── tests/{ut, st, TEST_CASE_DESIGN.md}
```

### 2.3 运行视图

**数据流**（小 C 单遍路径）：

```
GM(features,labels) ─DataCopyPad→ UB ─(可选 Cast→fp32)→ 计算(ReduceMax/Exp/ReduceSum/Ln/Muls/Sub/Mul) ─(可选 Cast)→ UB ─DataCopyPad→ GM(loss,backprop)
```

**执行流程**：

```
aclnn...GetWorkspaceSize() → op_host Tiling4...：读 shape → 算 N/C、多核切分、bigC/列切分、lossChunk → 写 TilingData + SetBlockDim
aclnn...()               → kernel：按 GetBlockIdx 取本核行段 → 逐行(或逐列块) 计算 → loss 分块 DataCopyPad、backprop 逐行 DataCopyPad 写回
```

### 2.4 用户视图

| 调用方式 | 说明 |
|---------|------|
| ACLNN 调用 | `GetWorkspaceSize → malloc workspace → 执行`（见 examples/AclNNInvocationNaive）|
| 图模式 | 已注册 IR 原型 + InferShape/InferDataType |

---

## 3. 实现方案

### 3.1 模板划分总览

按「一行的工作集是否放得下 UB」选择两条计算路径（host 用 `bigC` 标志区分；同时按 `DTYPE_FEATURES` 模板特化 dtype）。

**模板参数定义**：

| 参数 | 类型 | 取值范围 | 说明 |
|-----|------|---------|------|
| T (DTYPE_FEATURES) | DataType | {float, half, bfloat16_t} | IO 数据类型；计算统一 fp32 |
| bigC | UINT | {0, 1} | 0=单遍（行入 UB）；1=列切分两遍 online-softmax |

**模板划分表**：

| 模板 | 触发条件 | 适用场景 |
|-----|---------|---------|
| 模板一（单遍） | `bigC==0`：C ≤ 单遍 UB 上限（约 180KB/(11×4)≈4180 列） | 常规/小 C |
| 模板二（列切分两遍） | `bigC==1`：C 超过单遍上限 | 大 C（如 8192/32768） |

> 两模板均做：多核按展平批 N 行并行切分；loss 在 UB 累积、按 `lossChunk` 行用 DataCopyPad 写回（避免跨核标量写不稳定，并控 UB）。

### 3.2 TilingData 结构体

**文件**：`op_host/softmax_cross_entropy_with_logits_tiling.h`

```cpp
struct SoftmaxCrossEntropyWithLogitsTilingData {
    uint32_t rowCount;        // N（展平前导维）
    uint32_t colCount;        // C（末轴）
    uint32_t useCoreNums;     // 实际使用核数
    uint32_t rowsPerCore;     // 非尾核行数
    uint32_t rowsPerCoreTail; // 尾核行数
    uint32_t bigC;            // 0=单遍, 1=列切分
    uint32_t colTileLen;      // 列切分单块列数
    uint32_t colLoopNum;      // 列块数
    uint32_t colTailLen;      // 末列块列数
    uint32_t lossChunk;       // loss 分块 flush 的行数上限
};
```

---

### 3.3 模板一：单遍（小 C 主路径）

#### 3.3.1 触发条件
`bigC == 0`，即 `C ≤ UB_BUDGET / SINGLE_PASS_BYTES_PER_COL`（180KB / 44B ≈ 4180）。

#### 3.3.2 Host 侧 Tiling
按 `GetCoreNumAiv()` 把 N 行均分到各核（ceil + 重算实际核数 + 尾核）；`bigC=0`，`colTileLen=C`；`lossChunk=min(rowsPerCore, 2048)`；workspace 取 `GetLibApiWorkSpaceSize()`。

#### 3.3.3 Kernel 侧模板实例化
```cpp
extern "C" __global__ __aicore__ void softmax_cross_entropy_with_logits(
    GM_ADDR features, GM_ADDR labels, GM_ADDR loss, GM_ADDR backprop,
    GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(t, tiling);
    KernelSoftmaxCrossEntropyWithLogits<DTYPE_FEATURES> op;
    op.Init(features, labels, loss, backprop, t);
    op.Process();   // bigC==0 走 ComputeRowSmall
}
```

#### 3.3.4 API 映射

| 计算步骤 | Ascend C API | 约束说明 |
|---------|-------------|---------|
| 数据搬入 | `DataCopyPad<T>` (dst, src, DataCopyExtParams, DataCopyPadExtParams) | GM→UB，按 C*sizeof(T) 字节，容忍非 32B 对齐 |
| dtype 提升（fp16/bf16） | `Cast` (dst_f32, src_T, CAST_NONE, colCount) | 仅 fp16/bf16 路径；fp32 直接别名 |
| 行最大值 | `ReduceMax<float>` (dst, src, work, colCount) | 末轴规约，配 V_S/S_V 事件取标量 |
| 减最大值 | `Adds` (sub, feat, -m, colCount) | 标量减 |
| 指数 | `Exp` (exp, sub, colCount) | - |
| 行和 | `ReduceSum<float>` (sum, exp, work, colCount) | - |
| log(sum) | `Ln` (lnLocal, sumLocal, 1) | 单元素 |
| softmax | `Muls` (exp, exp, 1/s, colCount) | - |
| backprop | `Sub` (bp, softmax, labels, colCount) | fp32 后 `Cast`(CAST_RINT) 回 T |
| logsm | `Adds` (logsm, sub, -logS, colCount) | - |
| 交叉项 | `Mul` (mul, labels, logsm, colCount) + `ReduceSum` | loss = -sum |
| loss 写回 | `DataCopyPad` (lossGm[chunkStart], lossLocal, ExtParams) | 每核连续切片，按 chunkRows*sizeof(T) |
| backprop 写回 | `DataCopyPad` (bpGm[row*C], bpLocal, ExtParams) | 逐行 |

#### 3.3.5 API 验证记录
所有 API 均来自 `reference/docs/ascendc_dev_guide_sections/`（ReduceMax/ReduceSum/Exp/Ln/Adds/Muls/Sub/Mul/Cast/DataCopyPad）并经真机编译通过（B5：100% Built）。

#### 3.3.6 数据流设计
```
DataCopyPad GM→UB(feat,label) → [Cast→fp32] → ReduceMax→m → Adds(-m)→sub → Exp→exp → ReduceSum→s → Ln→logS
  → Muls(1/s)→softmax → Sub(-labels)→[Cast]→backprop(逐行写回)
  → Adds(sub,-logS)→logsm → Mul(labels)→ReduceSum→crossSum → loss=-crossSum（累积到 lossLocal）
```

#### 3.3.7 内存管理

| 内存区域 | 大小 | 说明 |
|---------|------|------|
| inQueueFeat/Label | `alignedCol*sizeof(T)` ×2 | 输入行 |
| outQueueBackprop | `alignedCol*sizeof(T)` | 输出行 |
| calcBuf | `alignedCol*sizeof(float)*5` | sub/exp/logsm/mul/reduceTmp |
| castFeat/Label（fp16/bf16） | `alignedCol*sizeof(float)` ×2 | dtype 提升缓冲 |
| lossBuf | `alignedChunk*sizeof(float)` | loss 分块累积 |
| scalarBuf | 32*sizeof(float) | max/sum/ln 标量 |

#### 3.3.8 UB 容量验证

| 平台 | 总 UB | 向量可用 | 验证公式 |
|------|-------|---------|---------|
| DAV_2201 (Ascend910B) | 192 KB | ~184 KB | `sum(buffers) ≤ 184*1024` |

单遍上限按 fp32 最密路径 `11×C×4B ≤ 180KB` 反推 C 上限（约 4180），host 据此决定 bigC；故单遍路径下 UB 必然满足。`alignedCol` 向上取整到 32B，保证 VEC 指令起始地址对齐。

---

### 3.4 模板二：列切分两遍（大 C，online-softmax）

#### 3.4.1 触发条件
`bigC == 1`：一行放不下 UB。host 给出 `colTileLen`（按最坏 fp16/bf16 路径 32B/列预算）、`colLoopNum`、`colTailLen`。

#### 3.4.2 Host 侧 Tiling
`colTileLen = floor(180KB/32/8)*8`；`colLoopNum = ceil(C/colTileLen)`；`colTailLen` 为末块。其余多核/lossChunk 同模板一。

#### 3.4.3 Kernel 侧实例化
同入口，`Process()` 在 `bigC==1` 时走 `ComputeRowBigC`（两遍）。

#### 3.4.4 算法（online-softmax）
- **Pass 1**（求 max + 指数和）：逐列块加载，维护 `runMax`、`runSum`，每块用重标定 `runSum = runSum*exp(runMax-newMax) + tileSum` 合并；得 `logS=ln(runSum)`、`invS=1/runSum`。
- **Pass 2**（写输出 + 累积 loss）：再次逐列块加载，`softmax=exp(feat-runMax)*invS`，`backprop=softmax-labels` 经 DataCopyPad 写回；`logsm=feat-(runMax+logS)`，`crossSum += sum(labels*logsm)`，最终 `loss=-crossSum`。

#### 3.4.5 数据流设计
```
Pass1: for tile: DataCopyPad→[Cast]→ReduceMax→newMax→重标定 runSum
Pass2: for tile: DataCopyPad→[Cast]→Exp/Muls→Sub→[Cast]→DataCopyPad(backprop); Adds/Mul→ReduceSum→accum crossSum
```

#### 3.4.6 内存管理
单列块的 fp32 缓冲：featFloat/labelFloat/exp/tmp/reduce（5×colTile×4B）+（fp16/bf16）featRaw/labelRaw/bpRaw（3×colTile×2B）≈ 26B/列，预算按 32B/列留头。

**UB 容量验证**：`colTileLen` 即由 `180KB/32` 反推，单块缓冲总和 ≤ 可用 UB ✅。

---

## 4. 性能优化

### 4.1 并行策略
按展平批 N 行并行切分到全部 AI 核（`useCoreNums = min(N, GetCoreNumAiv())`），每核独立处理连续行段，无跨核依赖。

### 4.2 流水线设计
- 输入用 TQue（VECIN）+ EnQue/DeQue，搬运与计算重叠。
- loss 在 UB 累积后按 `lossChunk` 行单次 DataCopyPad 写回，替代逐行标量 SetValue（后者跨核不稳定且慢），并控 UB。
- 标量取值处用 `SetFlag/WaitFlag<V_S/S_V>` 精确同步，避免 PipeBarrier 全局阻塞。

性能实测：所有核场景下自研 ≥ 内置 TBE（快 5%–23%），小 shape 快 2.4×–5×（见 `perf/PERF_REPORT.md`）。

---

## 5. 风险评估

### 5.1 API 风险
所选 API 均为 Vector 基础指令，DAV_2201 全支持；已真机编译+出包验证，无兼容性风险。

### 5.2 精度风险
- fp16/bf16 直接规约会丢精度 → 已片上转 fp32 计算再 cast 回。
- 大 C 多块累加的舍入 → online-softmax 重标定在 fp32 进行，误差可控（实测 backprop 小值域 bad=0）。

### 5.3 应对措施
全 dtype×shape 精度矩阵 10/10 通过（`precision/PRECISION_REPORT.md`）。

---

## 6. 交付件清单

**必需**：`op_host/`, `op_kernel/`, `tests/`, `CMakeLists.txt`, `README.md`, `docs/`
**可选**：`op_graph/`（本算子 InferShape 已在 op_host/_proto.cpp 注册，未单列 op_graph）

---

## 7. 迭代规划

| 迭代 | 目标 | 状态 |
|------|------|------|
| 迭代一 | 骨架 + 单核 fp32 正确性 | ✅ 完成 |
| 迭代二 | 多核 + fp16/bf16 + 多 dtype | ✅ 完成 |
| 迭代三 | shape 泛化（大 C 列切分、非对齐、3D）+ 全量 UT/ST + 精度/性能验收 | ✅ 完成 |
