# CtcLossV2Grad Kernel AICore Error 根因分析与修复

## 1. 问题概述

| 项目 | 内容 |
|------|------|
| **算子名称** | CtcLossV2Grad (aclnnCtcLossBackward) |
| **代码仓库** | https://gitcode.com/cann/ops-nn.git |
| **硬件平台** | Ascend950 (arch35) |
| **错误类型** | AICore Error (压测必现) |
| **触发场景** | TILING_KEY_INT64 路径 (大 shape, 元素数 > INT32_MAX) |
| **输入配置** | grad_out=fp32, log_probs=fp32, targets=int64, input_lengths=int64, target_lengths=int64, neg_log_likelihood=fp32, log_alpha=fp32, grad=fp32 |

## 2. 根因定位

### 2.1 触发路径

```
IsLargeSize() == true
  → TILING_KEY = TILING_KEY_INT64 (1)
  → CTCLossV2Grad<T=float, DataType=int64_t, ThreadType=int64_t>
  → THREAD_NUM_512 (vs INT32 路径的 THREAD_NUM_1024)
```

`IsLargeSize()` 判定条件 (tiling_arch35.cpp:199-207)：

```cpp
return (batchSize > INT32_MAX) || (symbolSet > INT32_MAX) || (maxInputLength > INT32_MAX) ||
       (alphaLength > INT32_MAX) || (batchSize * symbolSet > INT32_MAX) ||
       (batchSize * logAlphaT * alphaLength > INT32_MAX) ||
       (maxInputLength * batchSize * symbolSet > INT32_MAX) ||
       (targetsNum > INT32_MAX);
```

压测场景下张量元素总数超过 INT32_MAX → 走 INT64 模板路径 → 触发 kernel 内 3 个 P0 级隐患。

## 3. P0 隐患详解

### 3.1 隐患 #1：LogBetaCompute 缺少 asc_threadfence_block

**位置**：`op_kernel/arch35/ctc_loss_v2_grad.h:332-361`

```cpp
for (ThreadType t = maxInputLength - 2; t >= 0; t--) {
    asc_syncthreads();   // ⚠️ 仅同步线程到达，不保证 GM 写入可见性
    if ((t < inputLength - 1) && (s < 2 * targetLength + 1)) {
        float lb1 = logBetaGm[logBetaBatchOffset + (t + 1) * alphaLength + s];      // 跨线程读
        float lb2 = logBetaGm[logBetaBatchOffset + alphaLength * (t + 1) + (s + 1)]; // 跨线程读
        float lb3 = logBetaGm[logBetaBatchOffset + alphaLength * (t + 1) + (s + 2)]; // 跨线程读
        ...
        logBetaGm[logBetaBatchOffset + alphaLength * t + s] = lb;                    // 跨线程写
    }
}
```

**SIMT 同步语义** (参考 ascendc-dev code-review-checklist 9.6)：

| 函数 | 语义 |
|------|------|
| `asc_syncthreads` | block 栅栏，同步线程到达，**不保证 GM 写入对其他线程可见** |
| `asc_threadfence` | 全局内存序，不阻塞 |
| `asc_threadfence_block` | block 内内存序，保证 block 内 GM 写入可见 |

**问题**：线程 `s` 读取 `s+1`、`s+2` 位置的 logBeta（由其他线程在上一轮 `t+1` 写入），但 `asc_syncthreads` 后缺少 memory fence → 可能读到脏数据（旧值或未初始化的 -INFINITY）。

**后果链**：

```
脏数据 → lbmax == neginf → __expf(neginf - 0) = 0
  → __logf(0+0+0) = -Inf → 后续 __expf(-Inf) = 0
  → __logf(0) = -Inf → NaN/Inf 传播 → AICore Error
```

**INT64 路径更易触发**：`IsLargeSize()` = true 意味着张量更大 → GM 流量更大 → 写缓冲更满 → `asc_syncthreads` 后脏读概率更高。压测下内存压力最大，必然爆发。

### 3.2 隐患 #2：LogBetaCompute 中 logBetaGm 未声明 volatile

**位置**：`op_kernel/arch35/ctc_loss_v2_grad.h:278` vs `:200`

| 函数 | logBetaGm 限定符 | 行号 |
|------|-----------------|------|
| `LogBetaCompute` | `__gm__ float*` (**非 volatile**) | 278 |
| `UpdateLcabCompute` | `__gm__ volatile float*` (volatile) | 201 |

**问题**：`LogBetaCompute` 中线程**先写后读同一 GM 地址**（循环 `t` 递减，每轮写 `t` 位置、读 `t+1` 位置）。非 `volatile` 时编译器可能将读优化为寄存器缓存，跳过实际 GM 加载。即使加了 `asc_threadfence_block`，非 volatile 仍可能被编译器重排读操作。

**对比**：`UpdateLcabCompute` 正确使用了 `volatile`，但 `LogBetaCompute` 遗漏了。

### 3.3 隐患 #3：dispatch 传 workspace 而非 usrWorkspace

**位置**：`op_kernel/ctc_loss_v2_grad.cpp:41-44`

```cpp
if (TILING_KEY_IS(TILING_KEY_INT64)) {
    GM_ADDR usrWorkspace = AscendC::GetUserWorkspace(workspace);  // 计算了但未使用！
    CTCLossV2GradNS::CTCLossV2Grad<DTYPE_GRAD, DTYPE_TARGETS, int64_t> op;
    op.Init(..., workspace, &tilingData);  // ⚠️ 传 workspace 而非 usrWorkspace
}
```

而 `Init` 中 (`ctc_loss_v2_grad.h:128-130`)：

```cpp
logBetaGm.SetGlobalBuffer((__gm__ float*)(workspace), batchSize * maxInputLength * alphaLength);
tempGradGm.SetGlobalBuffer((__gm__ float*)(workspace) + ..., ...);
```

**workspace 布局**：

```
[16MB 系统工作空间 | 用户数据区]
 ^-- workspace 起始
                 ^-- usrWorkspace 起始 (GetUserWorkspace 返回值)
```

传 `workspace` → logBeta/tempGrad 从**系统工作空间起始处**写入 → 覆盖 AscendC 内部 DMA 缓冲 → `InitOutput` 等 API 内部状态损坏。

**INT64 路径更严重**：数据量大（`batchSize * maxInputLength * alphaLength * 4` 可能数百 MB），远超 16MB 系统区，完全覆盖。压测下多次调用 → 系统工作空间持续被破坏 → AICore Error。

## 4. 修复方案

### 4.1 修复 #1+#2：LogBetaCompute 同步与可见性

**文件**：`op_kernel/arch35/ctc_loss_v2_grad.h`

**修改 1**：函数签名中 `logBetaGm` 改为 `volatile`：

```cpp
// 修改前 (line 278)
__gm__ float* logBetaGm,

// 修改后
__gm__ volatile float* logBetaGm,
```

**修改 2**：循环内加 `asc_threadfence_block`：

```cpp
// 修改前 (line 333)
asc_syncthreads();

// 修改后
asc_syncthreads();
asc_threadfence_block();
```

**修改 3**：两处调用 (`line 378, 410`) 同步加 `volatile`：

```cpp
// 修改前
(__gm__ float*)(logBetaGm.GetPhyAddr()),

// 修改后
(__gm__ volatile float*)(logBetaGm.GetPhyAddr()),
```

### 4.2 修复 #3：workspace 覆盖

**文件**：`op_kernel/ctc_loss_v2_grad.cpp`

```cpp
// 修改前 (line 44)
op.Init(grad_out, log_probs, targets, input_lengths, target_lengths,
        neg_log_likelihood, log_alpha, grad,
        workspace, &tilingData);  // ⚠️

// 修改后
op.Init(grad_out, log_probs, targets, input_lengths, target_lengths,
        neg_log_likelihood, log_alpha, grad,
        usrWorkspace, &tilingData);  // ✅
```

INT32 分支 (`line 36`) 同步修复。

## 5. 修复优先级

| 优先级 | 隐患 | 影响 | 修复方式 |
|--------|------|------|---------|
| **P0** | #1 缺 asc_threadfence | 跨线程脏读 → NaN/Inf → AICore Error | 加 `asc_threadfence_block()` |
| **P0** | #2 logBetaGm 非 volatile | 编译器缓存 → 跳过 GM 加载 | 参数改 `volatile float*` |
| **P0** | #3 workspace 覆盖 | 系统工作空间被破坏 | 传 `usrWorkspace` |

**三项 P0 修复是压测 AICore Error 的直接根因**，作为最小修复集合。

## 6. 验证方法

### 6.1 修复前 (问题复现)

```
输入: grad_out=fp32, log_probs=fp32, targets=int64, ...
      T*N*C > INT32_MAX → TILING_KEY_INT64
结果: aclrtSynchronizeStream failed. ERROR: 507035
      AICore Error (EZ9999)
```

### 6.2 修复后 (预期通过)

```
同上输入 → TILING_KEY_INT64 路径
结果: aclrtSynchronizeStream 返回 ACL_SUCCESS
      精度验证通过 (atol/rtol 达标)
      压测 1000 次无 AICore Error
```

## 7. 相关代码位置

| 文件 | 路径 | 修改点 |
|------|------|--------|
| Kernel 头文件 | `op_kernel/arch35/ctc_loss_v2_grad.h` | #1 asc_threadfence, #2 volatile |
| Kernel 入口 | `op_kernel/ctc_loss_v2_grad.cpp` | #3 usrWorkspace |
| Tiling | `op_host/arch35/ctc_loss_v2_grad_tiling_arch35.cpp` | IsLargeSize() 触发条件 (仅参考) |

---

**文档版本**：v1.0
**创建日期**：2026-08-17
**作者**：CANNBot AI Assistant
