# `logsoftmax_v2` 单算子功能测试报告

## 1. 测试目的

依据测试程序 `test_aclnn_logsoftmax_v2.cpp` 中的用例设计，通过对比 NPU 端 `aclnnLogSoftmax` 的输出与 CPU 参考实现 `CpuLogSoftmax` 的结果，验证 `logsoftmax_v2` 算子在不同输入维度和不同归一化轴（`dim`）上的数值正确性。

---

## 2. 测试用例设计

### 2.1 输入数据与参考实现

- 输入张量元素在 Host 端按如下公式生成（`float32`）：

  \[
  x[i] = \sin(0.13 \cdot i) \times 3.0 + \cos(0.07 \cdot i) \times 0.5
  \]

- CPU 端参考实现 `CpuLogSoftmax` 将原始 `shape` 重排为 `[outerSize, axisSize, innerSize]`，在每条长度为 `axisSize` 的向量上依次执行：

  1. 计算该向量的最大值 `maxVal`；  
  2. 计算 `sum(exp(x - maxVal))`，并取其对数 `logS`；  
  3. 输出 `y = x - maxVal - logS`，即 `logsoftmax`。

- NPU 端调用流程：  
  1. 通过 `CreateDeviceTensorF32` 将 Host 输入拷贝至 Device，创建 `aclTensor`；  
  2. 调用 `aclnnLogSoftmaxGetWorkspaceSize(x, dim, y, &workspaceSize, &executor)` 获取工作空间与执行器；  
  3. 调用 `aclnnLogSoftmax(workspace, workspaceSize, executor, stream)` 执行算子；  
  4. 使用 `aclrtSynchronizeStream` 同步，随后拷回 Host，与 CPU 结果比较最大绝对误差 `max |y_npu - y_ref|`。

- 判定标准：`max |y_npu - y_ref| ≤ 1e-4` 视为 **PASS**。

### 2.2 测试用例列表

测试程序中共定义 11 组用例，覆盖 1D–5D 的不同形状及正/负 `dim` 轴索引：

| 序号 | 用例名      | 输入 shape         | dim  | 说明                          |
|------|-------------|--------------------|------|-------------------------------|
| 1    | 1D_dim0     | `[5]`              | 0    | 1D 向量，沿唯一轴做 logsoftmax |
| 2    | 2D_dim0     | `[2, 3]`           | 0    | 2D 张量，按行（dim=0）归一化   |
| 3    | 2D_dim1     | `[2, 3]`           | 1    | 2D 张量，按列（dim=1）归一化   |
| 4    | 3D_dim0     | `[2, 3, 4]`        | 0    | 3D 张量，沿第 0 轴归一化       |
| 5    | 3D_dim1     | `[2, 3, 4]`        | 1    | 3D 张量，沿第 1 轴归一化       |
| 6    | 3D_dim2     | `[2, 3, 4]`        | 2    | 3D 张量，沿第 2 轴归一化       |
| 7    | 3D_dim-1    | `[2, 3, 4]`        | -1   | 3D 张量，负轴索引 dim=-1=2     |
| 8    | 4D_dim1     | `[2, 3, 4, 5]`     | 1    | 4D 张量，沿第 1 轴归一化       |
| 9    | 4D_dim-2    | `[2, 3, 4, 5]`     | -2   | 4D 张量，负轴索引 dim=-2=2     |
| 10   | 5D_dim3     | `[1, 2, 3, 4, 5]`  | 3    | 5D 张量，沿第 3 轴归一化       |
| 11   | 5D_dim-1    | `[1, 2, 3, 4, 5]`  | -1   | 5D 张量，负轴索引 dim=-1=4     |

---

## 3. 测试流程概要

1. 初始化 ACL 运行时，设置 Device 并创建 `context` 与 `stream`；  
2. 依次遍历上述 11 个 `LogSoftmaxCase`，对每个用例执行：  
   - 构造 Host 输入数据；  
   - 构造 Device 输入/输出张量；  
   - 调用 `aclnnLogSoftmaxGetWorkspaceSize` 与 `aclnnLogSoftmax`；  
   - 同步流，拷贝 Device 输出到 Host；  
   - 使用 `CpuLogSoftmax` 计算参考结果；  
   - 计算 `max |y_npu - y_ref|` 并输出；  
3. 汇总所有用例是否通过，打印 `All cases PASS/FAIL`；  
4. 销毁 `stream/context`，重置 Device 并调用 `aclFinalize` 结束。

---

## 4. 测试结果

### 4.1 单算子精度对比结果（根据实际运行日志）

**运行模式：** `Start to run example, op_name: logsoftmax_v2, example_name: logsoftmax_v2, mode: eager.`  

逐用例的最大绝对误差与判定结果如下（与实际运行日志逐项对应）：

| 序号 | 用例名      | 输入 shape        | dim  | `max |y_npu - y_ref|` | 结果 |
|------|-------------|-------------------|------|---------------------|------|
| 1    | 1D_dim0     | `5`               | 0    | `0`                 | PASS |
| 2    | 2D_dim0     | `2 3`             | 0    | `2.98023e-08`       | PASS |
| 3    | 2D_dim1     | `2 3`             | 1    | `0`                 | PASS |
| 4    | 3D_dim0     | `2 3 4`           | 0    | `0`                 | PASS |
| 5    | 3D_dim1     | `2 3 4`           | 1    | `2.98023e-08`       | PASS |
| 6    | 3D_dim2     | `2 3 4`           | 2    | `0`                 | PASS |
| 7    | 3D_dim-1    | `2 3 4`           | -1   | `0`                 | PASS |
| 8    | 4D_dim1     | `2 3 4 5`         | 1    | `1.19209e-07`       | PASS |
| 9    | 4D_dim-2    | `2 3 4 5`         | -2   | `1.19209e-07`       | PASS |
| 10   | 5D_dim3     | `1 2 3 4 5`       | 3    | `1.19209e-07`       | PASS |
| 11   | 5D_dim-1    | `1 2 3 4 5`       | -1   | `2.38419e-07`       | PASS |

日志末尾汇总信息为：

- `===============================`  
- `All cases PASS`  

即 **全部 11 组测试用例均满足精度阈值要求，算子功能正确。**

### 4.2 总结

- 对于 1D–5D 所有测试组合，NPU 端 `logsoftmax_v2` 输出与 CPU 参考实现之间的最大绝对误差均在 `1.19209e-07` 量级或更小，远低于预设阈值 `1e-4`；  
- 包括正向 `dim` 索引和负向 `dim` 索引在内的所有测试用例均 **PASS**，验证了算子在不同维度配置下的数值稳定性与正确性。

---

## 5. 示例调用输出结果

在完成上述多用例精度测试后，再次以 `eager` 模式运行 `logsoftmax_v2` 示例，打印了一组连续输出元素 `result[i]`，运行日志为：  

```text
Start to run example,op_name:logsoftmax_v2 example_name:logsoftmax_v2 mode:eager.
result[0] is: -2.407606
result[1] is: -1.407606
result[2] is: -0.407606
result[3] is: -2.407606
result[4] is: -1.407606
result[5] is: -0.407606
result[6] is: -2.407606
result[7] is: -1.407606
result[8] is: -0.407606

----------------------------------------------------------------
Run test_aclnn_logsoftmax_v2 success.
----------------------------------------------------------------
```

该部分用于展示算子在实际业务输入上的典型数值输出，结果与运行日志完全一致，整体测试流程以 **“Run test_aclnn_logsoftmax_v2 success.”** 收尾，表明本次 `logsoftmax_v2` 单算子测试全部执行成功且无异常。

## 6. 精度对比

TBE性能与精度：

[ma-user examples]$./test_tbe_logsoftmax_v2 
==== [TBE] Case: 1D_dim0, shape=5 , dim=0 ====
  [TBE] avg time over 50 runs = 0.0433861 ms
  max |y_tbe - y_ref| = 0
  ==> PASS
==== [TBE] Case: 2D_dim0, shape=2 3 , dim=0 ====
  [TBE] avg time over 50 runs = 0.0405259 ms
  max |y_tbe - y_ref| = 2.98023e-08
  ==> PASS
==== [TBE] Case: 2D_dim1, shape=2 3 , dim=1 ====
  [TBE] avg time over 50 runs = 0.0666099 ms
  max |y_tbe - y_ref| = 0
  ==> PASS
==== [TBE] Case: 3D_dim0, shape=2 3 4 , dim=0 ====
  [TBE] avg time over 50 runs = 0.0424431 ms
  max |y_tbe - y_ref| = 0
  ==> PASS
==== [TBE] Case: 3D_dim1, shape=2 3 4 , dim=1 ====
  [TBE] avg time over 50 runs = 0.0499946 ms
  max |y_tbe - y_ref| = 2.38419e-07
  ==> PASS
==== [TBE] Case: 3D_dim2, shape=2 3 4 , dim=2 ====
  [TBE] avg time over 50 runs = 0.0608627 ms
  max |y_tbe - y_ref| = 0
  ==> PASS
==== [TBE] Case: 3D_dim-1, shape=2 3 4 , dim=-1 ====
  [TBE] avg time over 50 runs = 0.0604521 ms
  max |y_tbe - y_ref| = 0
  ==> PASS
==== [TBE] Case: 4D_dim1, shape=2 3 4 5 , dim=1 ====
  [TBE] avg time over 50 runs = 0.0429821 ms
  max |y_tbe - y_ref| = 1.19209e-07
  ==> PASS
==== [TBE] Case: 4D_dim-2, shape=2 3 4 5 , dim=-2 ====
  [TBE] avg time over 50 runs = 0.0589887 ms
  max |y_tbe - y_ref| = 1.19209e-07
  ==> PASS
==== [TBE] Case: 5D_dim3, shape=1 2 3 4 5 , dim=3 ====
  [TBE] avg time over 50 runs = 0.0536474 ms
  max |y_tbe - y_ref| = 1.19209e-07
  ==> PASS
==== [TBE] Case: 5D_dim-1, shape=1 2 3 4 5 , dim=-1 ====
  [TBE] avg time over 50 runs = 0.0642647 ms
  max |y_tbe - y_ref| = 1.19209e-07

  ==> PASS

[TBE] All cases PASS






Ascend C性能与精度：

[ma-user ops-nn]$bash build.sh --run_example logsoftmax_v2 eager cust 
[2025-11-25 11:17:24] CMAKE_ARGS: -DBUILD_PATH=/home/ma-user/work/ops-nn/build -DENABLE_ASAN=FALSE -DENABLE_VALGRIND=FALSE -DENABLE_DEBUG=FALSE -DENABLE_TEST=FALSE -DENABLE_UT_EXEC=TRUE -DENABLE_CUSTOM=FALSE -UASCEND_OP_NAME -UVENDOR_NAME -DENABLE_BINARY=FALSE -DENABLE_PACKAGE=FALSE -DENABLE_EXPERIMENTAL=FALSE -DBUILD_MODE= -DOP_HOST_UT=FALSE -DOP_API_UT=FALSE -DOP_KERNEL_UT=FALSE -DUT_TEST_ALL=FALSE -UASCEND_COMPUTE_UNIT
[2025-11-25 11:17:24] ----------------------------------------------------------------
[2025-11-25 11:17:25] Start to run example,op_name:logsoftmax_v2 example_name:logsoftmax_v2 mode:eager.
[2025-11-25 11:17:28] ==== ACLNN Case: 1D_dim0, shape=5 , dim=0 ====
[2025-11-25 11:17:28]   [Accuracy] max |y_npu - y_ref| = 0
[2025-11-25 11:17:28]   ==> accuracy PASS
[2025-11-25 11:17:28]   [Perf ACLNN] total 2.06699 ms, avg 0.0413397 ms, QPS 24189.8
[2025-11-25 11:17:28] ==== ACLNN Case: 2D_dim0, shape=2 3 , dim=0 ====
[2025-11-25 11:17:28]   [Accuracy] max |y_npu - y_ref| = 2.98023e-08
[2025-11-25 11:17:28]   ==> accuracy PASS
[2025-11-25 11:17:28]   [Perf ACLNN] total 1.82803 ms, avg 0.0365605 ms, QPS 27351.9
[2025-11-25 11:17:28] ==== ACLNN Case: 2D_dim1, shape=2 3 , dim=1 ====
[2025-11-25 11:17:28]   [Accuracy] max |y_npu - y_ref| = 0
[2025-11-25 11:17:28]   ==> accuracy PASS
[2025-11-25 11:17:28]   [Perf ACLNN] total 2.24155 ms, avg 0.044831 ms, QPS 22306
[2025-11-25 11:17:28] ==== ACLNN Case: 3D_dim0, shape=2 3 4 , dim=0 ====
[2025-11-25 11:17:28]   [Accuracy] max |y_npu - y_ref| = 0
[2025-11-25 11:17:28]   ==> accuracy PASS
[2025-11-25 11:17:28]   [Perf ACLNN] total 1.91951 ms, avg 0.0383901 ms, QPS 26048.4
[2025-11-25 11:17:28] ==== ACLNN Case: 3D_dim1, shape=2 3 4 , dim=1 ====
[2025-11-25 11:17:28]   [Accuracy] max |y_npu - y_ref| = 2.98023e-08
[2025-11-25 11:17:28]   ==> accuracy PASS
[2025-11-25 11:17:28]   [Perf ACLNN] total 2.00039 ms, avg 0.0400077 ms, QPS 24995.2
[2025-11-25 11:17:28] ==== ACLNN Case: 3D_dim2, shape=2 3 4 , dim=2 ====
[2025-11-25 11:17:28]   [Accuracy] max |y_npu - y_ref| = 0
[2025-11-25 11:17:28]   ==> accuracy PASS
[2025-11-25 11:17:28]   [Perf ACLNN] total 2.21504 ms, avg 0.0443008 ms, QPS 22573
[2025-11-25 11:17:28] ==== ACLNN Case: 3D_dim-1, shape=2 3 4 , dim=-1 ====
[2025-11-25 11:17:28]   [Accuracy] max |y_npu - y_ref| = 0
[2025-11-25 11:17:28]   ==> accuracy PASS
[2025-11-25 11:17:28]   [Perf ACLNN] total 2.13121 ms, avg 0.0426241 ms, QPS 23460.9
[2025-11-25 11:17:28] ==== ACLNN Case: 4D_dim1, shape=2 3 4 5 , dim=1 ====
[2025-11-25 11:17:28]   [Accuracy] max |y_npu - y_ref| = 1.19209e-07
[2025-11-25 11:17:28]   ==> accuracy PASS
[2025-11-25 11:17:28]   [Perf ACLNN] total 1.88096 ms, avg 0.0376193 ms, QPS 26582.1
[2025-11-25 11:17:28] ==== ACLNN Case: 4D_dim-2, shape=2 3 4 5 , dim=-2 ====
[2025-11-25 11:17:28]   [Accuracy] max |y_npu - y_ref| = 1.19209e-07
[2025-11-25 11:17:28]   ==> accuracy PASS
[2025-11-25 11:17:28]   [Perf ACLNN] total 1.9517 ms, avg 0.0390339 ms, QPS 25618.7
[2025-11-25 11:17:28] ==== ACLNN Case: 5D_dim3, shape=1 2 3 4 5 , dim=3 ====
[2025-11-25 11:17:28]   [Accuracy] max |y_npu - y_ref| = 1.19209e-07
[2025-11-25 11:17:28]   ==> accuracy PASS
[2025-11-25 11:17:28]   [Perf ACLNN] total 1.98801 ms, avg 0.0397601 ms, QPS 25150.8
[2025-11-25 11:17:28] ==== ACLNN Case: 5D_dim-1, shape=1 2 3 4 5 , dim=-1 ====
[2025-11-25 11:17:28]   [Accuracy] max |y_npu - y_ref| = 2.38419e-07
[2025-11-25 11:17:28]   ==> accuracy PASS
[2025-11-25 11:17:28]   [Perf ACLNN] total 2.21385 ms, avg 0.044277 ms, QPS 22585.1
[2025-11-25 11:17:28] ===============================
[2025-11-25 11:17:28] [ACLNN] All cases PASS
[2025-11-25 11:17:32] 
[2025-11-25 11:17:32] ----------------------------------------------------------------
[2025-11-25 11:17:32] Run test_aclnn_logsoftmax_v2 success.
[2025-11-25 11:17:32] ----------------------------------------------------------------
[2025-11-25 11:17:32] 
