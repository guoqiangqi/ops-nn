# SoftmaxGrad 算子目录说明

本目录用于存放 **Softmax 梯度算子 `aclnnSoftmaxGrad`** 的相关代码与文档，包括：

- acLNN 层两段式接口声明与 Host 封装
- L0 层 SoftmaxGrad 算子封装
- 使用示例与单元测试
- API 说明文档

> 📌 详细接口与规格说明请参考：`docs/aclnnSoftmaxGrad.md`  
> （包含产品支持情况、计算公式、参数说明、返回码、完整示例等）

---

## 1. 目录结构

建议目录结构如下（实际以仓库为准）：

```text
softmaxgrad/
  README.md                         # 本文件
  docs/
    aclnnSoftmaxGrad.md             # acLNN SoftmaxGrad API 说明文档
  op_host/
    CMakeLists.txt                  # Host 侧构建脚本
    op_api/
      aclnn_softmax_grad.h          # aclnnSoftmaxGrad 两段式接口声明
      aclnn_softmax_grad.cpp        # aclnnSoftmaxGrad Host 实现（参数校验 + 执行器构建）
      softmax_grad.h                # L0 SoftmaxGrad 算子声明
      softmax_grad.cpp              # L0 SoftmaxGrad 算子 Host 封装（加入执行队列）
  tests/
    CMakeLists.txt
    ut/op_host/op_api/
      test_aclnn_softmax_grad.cpp   # aclnnSoftmaxGrad 单元测试（功能/边界校验）
  examples/
    aclnn_softmax_grad_example.cpp  # 调用 aclnnSoftmaxGrad 的示例代码
  CMakeLists.txt                    # 子目录聚合 CMake
````

---

## 2. 算子功能概览

* **算子名称：** `aclnnSoftmaxGrad`
* **功能：** 计算 softmax 的输入梯度 `grad_x`
  给定 softmax 正向输出 `softmax` 与输出梯度 `grad_softmax`，在指定轴 `axes` 上计算：
  [
  grad_x = softmax \cdot (grad_softmax - \mathrm{sum}(grad_softmax \cdot softmax,\ \mathrm{axes}))
  ]
* **典型应用：** 分类头、注意力机制等使用 softmax 的网络反向传播。

更多细节（广播规则、axes 取值范围、维度上限、支持的数据类型与数据格式等）请参见
`docs/aclnnSoftmaxGrad.md` 中的「功能说明」与「参数说明」章节。

---

## 3. acLNN 两段式接口（快速参考）

SoftmaxGrad 采用 acLNN 通用的两段式接口调用方式：

```cpp
// 第一段：参数检查 + 计算 workspace 大小 + 构建执行器
aclnnStatus aclnnSoftmaxGradGetWorkspaceSize(
    const aclTensor   *grad_softmax,
    const aclTensor   *softmax,
    const aclIntArray *axes,
    const aclTensor   *grad_x,
    uint64_t          *workspaceSize,
    aclOpExecutor    **executor);

// 第二段：使用执行器在指定 stream 上下发算子
aclnnStatus aclnnSoftmaxGrad(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream);
```

典型调用流程：

1. 创建 `grad_softmax`、`softmax`、`grad_x` 的 `aclTensor`，以及 `axes` 的 `aclIntArray`；
2. 调用 `aclnnSoftmaxGradGetWorkspaceSize` 获取 `workspaceSize` 和 `executor`；
3. 在 Device 上按 `workspaceSize` 申请 workspace 内存；
4. 调用 `aclnnSoftmaxGrad` 在指定 `stream` 上执行；
5. 同步 stream，拷回 `grad_x` 做结果校验；
6. 释放 tensor、workspace、executor、stream 等资源。

完整示例代码见：`docs/aclnnSoftmaxGrad.md` 的「调用示例」章节或 `examples/aclnn_softmax_grad_example.cpp`。

---

## 4. 面向开发者的说明

* **接口使用者（框架 / 应用层）：**

  * 直接依赖头文件 `aclnn_softmax_grad.h` 与文档 `aclnnSoftmaxGrad.md` 即可；
  * 按两段式接口规范分配/释放 workspace 与 executor。

* **算子开发者（后续优化 / AscendC 内核）：**

  * 阅读 `op_host/op_api/aclnn_softmax_grad.cpp` 了解参数检查逻辑、axes 处理与 LaunchList 组装；
  * 阅读 `op_host/op_api/softmax_grad.cpp` 了解 L0 SoftmaxGrad 的封装方式；
  * 内核实现需满足文档中约定的：

    * 广播语义（与前向 softmax 对齐）；
    * axes 支持（包括负轴与多轴归约）；
    * 支持的数据类型/数据格式及精度要求；
    * 在典型训练场景下对标 TBE 的性能要求。

当你开始实现或优化 SoftmaxGrad 内核时，推荐先阅读
`docs/aclnnSoftmaxGrad.md` 中的计算公式与约束说明，再结合 `tests/ut/op_host/op_api/test_aclnn_softmax_grad.cpp` 中的用例进行自验证。
