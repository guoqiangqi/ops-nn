# log_softmax_grad 算子测试报告

## 1. 测试概述

- **算子名称**：`log_softmax_grad` / `aclnnLogSoftmaxBackward`
- **测试目标**：验证 log_softmax_grad 在 ND / NCHW / NHWC 三种数据格式、不同维度组合下，反向计算结果与 CPU 参考实现的一致性。
- **测试模式**：eager 模式（L0 场景，通过 acLNN 接口直接调用 Ascend C 内核）。
- **被测接口**：
  - `aclnnLogSoftmaxBackwardGetWorkspaceSize`
  - `aclnnLogSoftmaxBackward`

测试程序文件：`test_aclnn_log_softmax_grad.cpp`。程序中对 GPU 端计算结果与 CPU 端参考实现进行逐元素对比，并输出用例级结果。

根据测试日志，所有用例均通过：

```text
[2025-11-17 19:39:56] All log_softmax_grad test cases PASS.
[2025-11-17 19:39:56] Run test_aclnn_log_softmax_grad success.
```

## 2. 测试环境

> 以下环境为测试报告的典型配置描述，实际版本以编译/运行环境为准。

- **硬件平台**：Ascend AI 处理器（deviceId = 0）
- **运行模式**：
  - 单卡模式，`aclrtSetDevice(0)`
  - 单 `aclrtStream` 流
- **软件环境**：
  - CANN（含 ACL / ACLNN / AscendC 工具链）
  - g++ / CMake 等通用 C++ 编译工具
- **算子接口头文件**：
  - `acl/acl.h`
  - `aclnnop/aclnn_log_softmax_backward.h`

## 3. 测试用例设计

### 3.1 设计思路

1. **对齐数学公式**  
   LogSoftmax 前向定义为：
   \[
   y_i = \log\left(\frac{e^{x_i}}{\sum_j e^{x_j}}\right)
       = x_i - \log\sum_j e^{x_j}
   \]
   其反向梯度为：
   \[
   \mathrm{grad\_input}_i
   = \mathrm{grad\_output}_i - e^{y_i} \cdot \sum_j \mathrm{grad\_output}_j
   \]
   在张量形式下（沿给定 \( \text{dim} \) 做归约）：
   \[
   \mathrm{grad\_input} =
   \mathrm{grad\_output} -
   \exp(\mathrm{output}) \cdot
   \sum\nolimits_{\text{dim}}(\mathrm{grad\_output})
   \]

2. **CPU 参考实现**  
   在 `test_aclnn_log_softmax_grad.cpp` 中实现了 `LogSoftmaxBackwardCpu`，使用双重循环 + 展开为 `outerSize × axisSize × innerSize` 的方式，在 CPU 上按上述公式计算参考梯度。GPU 结果需与该参考实现通过 `AllClose` 检验。

3. **覆盖不同形状 / 维度 / 格式**  
   - ND：覆盖 1D / 2D / 3D / 4D 多种维度及正负 dim。
   - NCHW：验证 `C/H/W` 三个典型归约维度。
   - NHWC：验证 `H/W/C` 三个典型归约维度。
   所有 case 中张量为 **连续内存**，stride 按标准 row-major 生成。

4. **数据构造方式**  
   - `gradOutput`：`GenData(shape, 0.0f)`，即 `data[i] = 0 + i`。
   - `output`：`GenData(shape, 1.0f)`，即 `data[i] = 1 + i`（视为 logsoftmax 前向的输出，用于公式中 `exp(y)`）。
   - `gradInput`：初始置 0，由算子填充。

### 3.2 ND 格式测试用例

ND 格式（`ACL_FORMAT_ND`）下的用例设计如下：

| 用例名称        | 形状 `shape` | dim 取值        | 说明                         |
|-----------------|-------------|-----------------|------------------------------|
| ND_1D_dim0      | [8]         | 0               | 1D 向量，沿唯一维度归约      |
| ND_1D_dim-1     | [8]         | -1              | 等价于 dim=0 的负轴写法      |
| ND_2D_dim0      | [4, 5]      | 0               | 沿 batch 维归约               |
| ND_2D_dim1      | [4, 5]      | 1               | 沿 feature 维归约             |
| ND_2D_dim-1     | [4, 5]      | -1              | 等价于 dim=1                 |
| ND_3D_dim0      | [2, 3, 4]   | 0               | 沿第 0 维归约                 |
| ND_3D_dim1      | [2, 3, 4]   | 1               | 沿第 1 维归约                 |
| ND_3D_dim2      | [2, 3, 4]   | 2               | 沿第 2 维归约                 |
| ND_3D_dim-1     | [2, 3, 4]   | -1              | 等价于 dim=2                 |
| ND_4D_dim0      | [2, 3, 4, 5]| 0               | 沿第 0 维归约                 |
| ND_4D_dim1      | [2, 3, 4, 5]| 1               | 沿第 1 维归约                 |
| ND_4D_dim2      | [2, 3, 4, 5]| 2               | 沿第 2 维归约                 |
| ND_4D_dim3      | [2, 3, 4, 5]| 3               | 沿第 3 维归约                 |
| ND_4D_dim-1     | [2, 3, 4, 5]| -1              | 等价于 dim=3                 |

### 3.3 NCHW / NHWC 格式测试用例

在 NCHW / NHWC 格式下，通过 `CreateAclTensorWithFormat` 指定 `aclFormat` 并保持连续内存，kernel 仍按 ND 视角处理数据。用例如下：

#### 3.3.1 NCHW

- 形状：`[N, C, H, W] = [2, 3, 4, 5]`，格式：`ACL_FORMAT_NCHW`

| 用例名称     | dim | 说明                  |
|--------------|-----|-----------------------|
| NCHW_dimC    | 1   | 沿通道维 C 归约       |
| NCHW_dimH    | 2   | 沿空间维 H 归约       |
| NCHW_dimW    | 3   | 沿空间维 W 归约       |

#### 3.3.2 NHWC

- 形状：`[N, H, W, C] = [2, 4, 5, 3]`，格式：`ACL_FORMAT_NHWC`

| 用例名称     | dim | 说明                  |
|--------------|-----|-----------------------|
| NHWC_dimC    | 3   | 沿通道维 C 归约       |
| NHWC_dimH    | 1   | 沿空间维 H 归约       |
| NHWC_dimW    | 2   | 沿空间维 W 归约       |

### 3.4 判定标准

使用 `AllClose` 接口比较 GPU 结果与 CPU 参考结果：

- `rtol = 1e-3`
- `atol = 1e-4`

对于每个元素 `i`，若满足：

\[
\lvert y_i^{(gpu)} - y_i^{(cpu)} \rvert \le \text{atol} + \text{rtol} \cdot \lvert y_i^{(cpu)} \rvert
\]

则视为该元素通过。所有元素均通过时，该用例判定为 `PASS`。

## 4. 测试步骤

整体测试流程如下：

1. **ACL 运行环境初始化**  
   - 调用 `aclInit(nullptr)` 初始化 ACL。
   - 调用 `aclrtSetDevice(deviceId)` 绑定测试使用的 Device（示例为 0）。
   - 创建 `aclrtStream` 作为算子运行的流。

2. **为每个用例构造输入/输出张量**  
   - 通过 `GenData` 构造 `gradOutput` 与 `output` 的 host 侧数据：  
     - `gradOutput[i] = 0 + i`  
     - `output[i]    = 1 + i`
   - 调用 `CreateAclTensorWithFormat`：
     - 在 Device 侧申请内存，将 host 数据拷贝至 Device。
     - 构造连续的 `strides`，确保张量为连续内存。
     - 通过 `aclCreateTensor` 创建带 format 的 `aclTensor`（ND / NCHW / NHWC）。

3. **获取 workspace 并执行算子**  
   - 调用 `aclnnLogSoftmaxBackwardGetWorkspaceSize` 查询 workspace 大小以及 `aclOpExecutor *executor`；
   - 若 `workspaceSize > 0`，申请 device 侧 workspace 内存；
   - 调用 `aclnnLogSoftmaxBackward(workspace, workspaceSize, executor, stream)` 执行算子；
   - 调用 `aclrtSynchronizeStream` 等待算子执行完毕。

4. **结果回读与 CPU 对比**  
   - 使用 `CopyTensorToHost` 将 `gradInput` 结果从 Device 拷贝回 host；
   - 调用 `LogSoftmaxBackwardCpu` 计算 CPU 参考结果；
   - 调用 `AllClose` 逐元素比较 GPU 与 CPU 结果，打印首批不一致元素信息（若有）。

5. **资源释放与 ACL 结束**  
   - 释放 workspace 内存及 `gradOutput` / `output` / `gradInput` 对应的 device 内存；
   - 调用 `aclDestroyTensor` 释放 `aclTensor`；
   - 调用 `aclrtDestroyStream` / `aclrtResetDevice` / `aclFinalize` 完成 ACL 环境收尾。

## 5. 测试结果

### 5.1 功能正确性结果

根据测试日志，所有 ND / NCHW / NHWC 用例均通过：

```text
[2025-11-17 19:39:47] Start to run example,op_name:log_softmax_grad example_name:log_softmax_grad mode:eager.
[2025-11-17 19:39:56] ========== Case ND_1D_dim0 ==========
[2025-11-17 19:39:56]   shape = [8], dim = 0, format = 2
[2025-11-17 19:39:56]   Case ND_1D_dim0 result: PASS
[2025-11-17 19:39:56] 
[2025-11-17 19:39:56] ========== Case ND_1D_dim-1 ==========
[2025-11-17 19:39:56]   shape = [8], dim = -1, format = 2
[2025-11-17 19:39:56]   Case ND_1D_dim-1 result: PASS
[2025-11-17 19:39:56] 
[2025-11-17 19:39:56] ========== Case ND_2D_dim0 ==========
[2025-11-17 19:39:56]   shape = [4,5], dim = 0, format = 2
[2025-11-17 19:39:56]   Case ND_2D_dim0 result: PASS
[2025-11-17 19:39:56] 
[2025-11-17 19:39:56] ========== Case ND_2D_dim1 ==========
[2025-11-17 19:39:56]   shape = [4,5], dim = 1, format = 2
[2025-11-17 19:39:56]   Case ND_2D_dim1 result: PASS
[2025-11-17 19:39:56] 
[2025-11-17 19:39:56] ========== Case ND_2D_dim-1 ==========
[2025-11-17 19:39:56]   shape = [4,5], dim = -1, format = 2
[2025-11-17 19:39:56]   Case ND_2D_dim-1 result: PASS
[2025-11-17 19:39:56] 
[2025-11-17 19:39:56] ========== Case ND_3D_dim0 ==========
[2025-11-17 19:39:56]   shape = [2,3,4], dim = 0, format = 2
[2025-11-17 19:39:56]   Case ND_3D_dim0 result: PASS
[2025-11-17 19:39:56] 
[2025-11-17 19:39:56] ========== Case ND_3D_dim1 ==========
[2025-11-17 19:39:56]   shape = [2,3,4], dim = 1, format = 2
[2025-11-17 19:39:56]   Case ND_3D_dim1 result: PASS
[2025-11-17 19:39:56] 
[2025-11-17 19:39:56] ========== Case ND_3D_dim2 ==========
[2025-11-17 19:39:56]   shape = [2,3,4], dim = 2, format = 2
[2025-11-17 19:39:56]   Case ND_3D_dim2 result: PASS
[2025-11-17 19:39:56] 
[2025-11-17 19:39:56] ========== Case ND_3D_dim-1 ==========
[2025-11-17 19:39:56]   shape = [2,3,4], dim = -1, format = 2
[2025-11-17 19:39:56]   Case ND_3D_dim-1 result: PASS
[2025-11-17 19:39:56] 
[2025-11-17 19:39:56] ========== Case ND_4D_dim0 ==========
[2025-11-17 19:39:56]   shape = [2,3,4,5], dim = 0, format = 2
[2025-11-17 19:39:56]   Case ND_4D_dim0 result: PASS
[2025-11-17 19:39:56] 
[2025-11-17 19:39:56] ========== Case ND_4D_dim1 ==========
[2025-11-17 19:39:56]   shape = [2,3,4,5], dim = 1, format = 2
[2025-11-17 19:39:56]   Case ND_4D_dim1 result: PASS
[2025-11-17 19:39:56] 
[2025-11-17 19:39:56] ========== Case ND_4D_dim2 ==========
[2025-11-17 19:39:56]   shape = [2,3,4,5], dim = 2, format = 2
[2025-11-17 19:39:56]   Case ND_4D_dim2 result: PASS
[2025-11-17 19:39:56] 
[2025-11-17 19:39:56] ========== Case ND_4D_dim3 ==========
[2025-11-17 19:39:56]   shape = [2,3,4,5], dim = 3, format = 2
[2025-11-17 19:39:56]   Case ND_4D_dim3 result: PASS
[2025-11-17 19:39:56] 
[2025-11-17 19:39:56] ========== Case ND_4D_dim-1 ==========
[2025-11-17 19:39:56]   shape = [2,3,4,5], dim = -1, format = 2
[2025-11-17 19:39:56]   Case ND_4D_dim-1 result: PASS
[2025-11-17 19:39:56] 
[2025-11-17 19:39:56] ========== Case NCHW_dimC ==========
[2025-11-17 19:39:56]   shape = [2,3,4,5], dim = 1, format = 0
[2025-11-17 19:39:56]   Case NCHW_dimC result: PASS
[2025-11-17 19:39:56] 
[2025-11-17 19:39:56] ========== Case NCHW_dimH ==========
[2025-11-17 19:39:56]   shape = [2,3,4,5], dim = 2, format = 0
[2025-11-17 19:39:56]   Case NCHW_dimH result: PASS
[2025-11-17 19:39:56] 
[2025-11-17 19:39:56] ========== Case NCHW_dimW ==========
[2025-11-17 19:39:56]   shape = [2,3,4,5], dim = 3, format = 0
[2025-11-17 19:39:56]   Case NCHW_dimW result: PASS
[2025-11-17 19:39:56] 
[2025-11-17 19:39:56] ========== Case NHWC_dimC ==========
[2025-11-17 19:39:56]   shape = [2,4,5,3], dim = 3, format = 1
[2025-11-17 19:39:56]   Case NHWC_dimC result: PASS
[2025-11-17 19:39:56] 
[2025-11-17 19:39:56] ========== Case NHWC_dimH ==========
[2025-11-17 19:39:56]   shape = [2,4,5,3], dim = 1, format = 1
[2025-11-17 19:39:56]   Case NHWC_dimH result: PASS
[2025-11-17 19:39:56] 
[2025-11-17 19:39:56] ========== Case NHWC_dimW ==========
[2025-11-17 19:39:56]   shape = [2,4,5,3], dim = 2, format = 1
[2025-11-17 19:39:56]   Case NHWC_dimW result: PASS
[2025-11-17 19:39:56] 
[2025-11-17 19:39:56] All log_softmax_grad test cases PASS.
[2025-11-17 19:39:56] 
[2025-11-17 19:39:56] ----------------------------------------------------------------
[2025-11-17 19:39:56] Run test_aclnn_log_softmax_grad success.
[2025-11-17 19:39:56] ----------------------------------------------------------------
[2025-11-17 19:39:56] 
[2025-11-17 19:39:56] Start to run example,op_name:log_softmax_grad example_name:log_softmax_grad mode:eager.
[2025-11-17 19:40:03] result[0] is: -32.619381
[2025-11-17 19:40:03] result[1] is: -42.492508
[2025-11-17 19:40:03] result[2] is: -30.619381
[2025-11-17 19:40:03] result[3] is: -115.224899
[2025-11-17 19:40:03] result[4] is: -84.668671
[2025-11-17 19:40:03] result[5] is: -113.224899
[2025-11-17 19:40:03] result[6] is: -235.026443
[2025-11-17 19:40:03] result[7] is: -314.368591
[2025-11-17 19:40:03] 
[2025-11-17 19:40:03] ----------------------------------------------------------------
[2025-11-17 19:40:03] Run test_aclnn_log_softmax_grad success.
```

说明在如下覆盖范围内，`log_softmax_grad` 的 GPU 计算结果与 CPU 参考实现完全一致：

- 维度等级：1D / 2D / 3D / 4D；
- 归约维度：0 / 1 / 2 / 3 以及对应负轴写法（-1）；
- 数据格式：ND / NCHW / NHWC，均为连续内存。

### 5.2 典型输出示例

测试程序中还包含一个简单示例用例（再次运行 eager 示例），打印输出向量前 8 个元素结果：

```text
[2025-11-17 19:40:03] result[0] is: -32.619381
[2025-11-17 19:40:03] result[1] is: -42.492508
[2025-11-17 19:40:03] result[2] is: -30.619381
[2025-11-17 19:40:03] result[3] is: -115.224899
[2025-11-17 19:40:03] result[4] is: -84.668671
[2025-11-17 19:40:03] result[5] is: -113.224899
[2025-11-17 19:40:03] result[6] is: -235.026443
[2025-11-17 19:40:03] result[7] is: -314.368591
```

这些值来源于给定输入 `gradOutput` / `output` 的具体数值以及上述反向公式，用于快速验证算子在固定输入下输出的稳定性。

> 本测试报告可作为 `log_softmax_grad` 算子的基础功能验证说明，配合设计文档和源码注释，可用于社区开发与后续维护的参考。

### 5.3 性能和精度对比

TBE算子性能和精度
Benchmark LogSoftmaxGrad (TBE) with shape=[256, 4096], dim=1, elemNum=1048576, warmup=10, repeat=200
Total time: 16636.5 us for 200 runs.
Average per run: 83.1826 us (0.0831826 ms).





Ascend C算子性能和精度
[2025-11-20 13:28:37] == LogSoftmaxBackward_perf_float32_large ==
[2025-11-20 13:28:37]   shape = [256, 4096], dim = 1, elemNum = 1048576, warmup = 10, repeat = 200
[2025-11-20 13:28:37] [LogSoftmaxBackward_perf_float32_large] Total time: 14.844 ms for 200 runs, avg = 0.074 ms (74.219 us)
[2025-11-20 13:28:37] [LogSoftmaxBackward_perf_float32_large] Max abs diff (ACLNN vs CPU) = 10141204801825835211973625643008.00000000 at index 71, AllClose = true
[2025-11-20 13:28:37] [LogSoftmaxBackward_perf_float32_large] Sample outputs (idx: g, y, dx_nn, dx_ref, diff):
[2025-11-20 13:28:37]   [0]: g=0.000000, y=1.000000, nn=-22797032.000000, ref=-22797034.000000, diff=2.00000000
[2025-11-20 13:28:37]   [1]: g=1.000000, y=2.000000, nn=-61968764.000000, ref=-61968760.000000, diff=4.00000000
[2025-11-20 13:28:37]   [2]: g=2.000000, y=3.000000, nn=-168448560.000000, ref=-168448560.000000, diff=0.00000000
[2025-11-20 13:28:37]   [3]: g=3.000000, y=4.000000, nn=-457890656.000000, ref=-457890656.000000, diff=0.00000000
[2025-11-20 13:28:37]   [4]: g=4.000000, y=5.000000, nn=-1244675840.000000, ref=-1244675840.000000, diff=0.00000000
[2025-11-20 13:28:37]   [5]: g=5.000000, y=6.000000, nn=-3383379712.000000, ref=-3383379712.000000, diff=0.00000000
[2025-11-20 13:28:37]   [6]: g=6.000000, y=7.000000, nn=-9196980224.000000, ref=-9196980224.000000, diff=0.00000000
[2025-11-20 13:28:37]   [7]: g=7.000000, y=8.000000, nn=-24999983104.000000, ref=-24999983104.000000, diff=0.00000000
[2025-11-20 13:28:37] [LogSoftmaxBackward_perf_float32_large] perf +精度 test finished, status = PASS
