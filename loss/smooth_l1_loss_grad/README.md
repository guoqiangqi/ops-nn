# SmoothL1LossGrad

## 产品支持情况

| 产品 | 是否支持 |
| :----------------------------------------- | :------:|
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | × |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | × |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | × |
| <term>Atlas 训练系列产品</term> | × |

- **芯片架构**：DAV_3510（arch35），编译宏 `__NPU_ARCH__=3510`
- **CANN 版本**：9.0.0+
- **平台说明**：canndev 无 Ascend950 实现，本算子按 Ascend910B 语义（含 bf16）从零开发到 Ascend950。详见 [REQUIREMENTS.md](docs/REQUIREMENTS.md)「芯片类型」。

## 功能说明

- 算子功能：SmoothL1LossGrad 是 SmoothL1Loss 的**反向梯度算子**，在 `reduction='none'` 语义下计算损失对预测值 `predict` 的逐元素梯度，并与上游梯度 `dout` 相乘输出。典型应用于目标检测模型训练（Fast R-CNN、Faster R-CNN、SSD、RetinaNet、YOLO 系列）中边界框回归（Bounding Box Regression）分支的梯度计算。算子无分支、无循环、无 workspace、无 exp/ln/sqrt 等数值敏感运算，由 5 条向量指令链（Sub → Mins → Maxs → Muls → Mul）组成纯向量化计算。
- 计算公式：

  $$
  gradient = \mathrm{clamp}\!\left(\frac{predict - label}{sigma},\ -1,\ 1\right) \times dout
  $$

  等价的先钳位再归一化形式（规避除零，与实现指令链一致）：

  $$
  gradient = \frac{\max(\min(predict - label,\ sigma),\ -sigma)}{sigma} \times dout
  $$

  其中 `sigma` 等价于 PyTorch `smooth_l1_loss` 的 `beta` 参数。当差值 `predict - label = 0` 时 `gradient = 0`。

- **GEIR 注册名**：SmoothL1LossGrad（对齐 canndev `REG_OP(SmoothL1LossGrad)`）
- **ACLNN 接口**：aclnnSmoothL1LossGrad（两段式，aclnn_exclude——手写 L2 + L0，对外交付）
- **算子性质**：3 输入 + 1 输出、纯逐元素（Elementwise）运算；无归约（mean/sum 归约由前向 SmoothL1Loss 承担）；无 exp/ln/sqrt、无 reduce/matmul、无 workspace。

## 参数说明

<table style="table-layout: fixed; width: 1576px"><colgroup>
<col style="width: 170px">
<col style="width: 170px">
<col style="width: 400px">
<col style="width: 260px">
<col style="width: 170px">
</colgroup>
<thead>
  <tr>
    <th>参数名</th>
    <th>输入/输出/属性</th>
    <th>描述</th>
    <th>数据类型</th>
    <th>数据格式</th>
  </tr></thead>
<tbody>
  <tr>
    <td>predict</td>
    <td>输入</td>
    <td>预测值，对应公式中 predict。支持空 Tensor（0 元素）。支持 0-8 维。shape/dtype 需与 label、dout 一致。</td>
    <td>FLOAT16、FLOAT、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>label</td>
    <td>输入</td>
    <td>目标值，对应公式中 label。shape/dtype 与 predict 保持一致。</td>
    <td>FLOAT16、FLOAT、BFLOAT16（与 predict 一致）</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>dout</td>
    <td>输入</td>
    <td>上游梯度，对应公式中 dout。shape/dtype 与 predict 保持一致。</td>
    <td>FLOAT16、FLOAT、BFLOAT16（与 predict 一致）</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>sigma</td>
    <td>属性</td>
    <td>Smooth L1 平滑阈值，对应公式中 sigma，等价 PyTorch 的 beta。控制 L1 与 L2 之间的平滑过渡阈值。ACLNN 通路为运行时 double 入参，GEIR 通路为编译期 Float 属性。</td>
    <td>FLOAT（GEIR 属性）；double（ACLNN 入参）</td>
    <td>-</td>
  </tr>
  <tr>
    <td>gradient</td>
    <td>输出</td>
    <td>输出梯度，对应公式中 gradient。shape/dtype 与 predict 一致（无广播、无类型提升）。ACLNN 通路不支持空指针。</td>
    <td>FLOAT16、FLOAT、BFLOAT16（与 predict 一致）</td>
    <td>ND</td>
  </tr>
</tbody></table>

## 约束说明

- 类型约束：predict、label、dout 三者数据类型必须一致，且均为 FLOAT16、FLOAT、BFLOAT16 之一；gradient 的数据类型与 predict 一致。
- shape 约束：predict、label、dout、gradient 四者 shape 必须一致（当前不支持 broadcast）；支持 0-8 维。
- sigma 约束：取值必须大于 0（默认 1.0），不实现 `sigma ≤ 0` 降级为 L1 Loss backward 的语义。
- 边界情况：支持空 Tensor（0 元素 → 输出同 shape 空 Tensor，无计算）；`predict == label`（diff = 0）时 `gradient = 0`（clamp 链天然覆盖）。
- 确定性：算子默认确定性实现（纯逐元素运算，无并行累加/reduce/矩阵运算，相同输入必然产生相同输出）。
- 资源约束：无 workspace（`workspaceSize` 预期为 0）。
- <term>Ascend 950PR/Ascend 950DT</term>：BFLOAT16 在计算时升为 FLOAT32 计算、结果降回 BFLOAT16；FLOAT16 采用原生精度计算，不做 FLOAT16→FLOAT32 提升。

## 调用说明

<table><thead>
  <tr>
    <th>调用方式</th>
    <th>调用样例</th>
    <th>说明</th>
  </tr></thead>
<tbody>
  <tr>
    <td>ACLNN 单算子调用（两段式）</td>
    <td><a href="examples/test_aclnn_smooth_l1_loss_grad.cpp">test_aclnn_smooth_l1_loss_grad</a></td>
    <td rowspan="2">参见 <a href="examples/">examples/</a> 目录获取完整编译与运行说明（<a href="examples/run.sh">run.sh</a> / <a href="examples/CMakeLists.txt">CMakeLists.txt</a>）。</td>
  </tr>
  <tr>
    <td>GE IR 图模式调用</td>
    <td><a href="examples/test_geir_smooth_l1_loss_grad.cpp">test_geir_smooth_l1_loss_grad</a></td>
  </tr>
</tbody></table>

### ACLNN 两段式接口

```cpp
// 第一段：获取 workspace 大小和执行器（本算子 workspaceSize 预期为 0）
uint64_t workspaceSize = 0;
aclOpExecutor* executor = nullptr;
aclnnSmoothL1LossGradGetWorkspaceSize(predict, label, dout, sigma, gradient,
                                       &workspaceSize, &executor);

// 第二段：执行计算（workspace 预期为 0，可传 nullptr）
aclnnSmoothL1LossGrad(nullptr, workspaceSize, executor, stream);
```

### GE IR 图模式

通过 GEIR 注册算子 `SmoothL1LossGrad` 在图模式中构图调用：输入 `predict` / `label` / `dout`，属性 `sigma`（Float，默认 `1.0`），输出 `gradient`，支持动态 shape。GE 图执行时经 TBE 动态编译加载自定义 kernel（`op_host` tiling → `op_kernel` 5 步指令链）。

```cpp
// 构建 Data(predict/label/dout) -> SmoothL1LossGrad(sigma) 图，经 ge::Session AddGraph + RunGraph 执行
auto predict = op::Data("predict").set_attr_index(0);
auto label   = op::Data("label").set_attr_index(1);
auto dout    = op::Data("dout").set_attr_index(2);
auto grad    = op::SmoothL1LossGrad("smooth_l1_loss_grad_0")
                   .set_input_predict(predict)
                   .set_input_label(label)
                   .set_input_dout(dout)
                   .set_attr_sigma(1.0f);
// graph.SetInputs({predict, label, dout}).SetOutputs({grad})
```

## 精度标准

采用「双千双万」商用标准（详见 [REQUIREMENTS.md](docs/REQUIREMENTS.md)「精度要求」）：

| dtype | 类别 | rtol | atol | ptol | 判定口径 |
|:------|:-----|:-----|:-----|:-----|:---------|
| float16 | 浮点计算类·双千分之一 | 1e-3 | 1e-3 | 1e-3 | 误差超阈元素占比 ≤ 1e-3 |
| bfloat16 | 浮点计算类·双千分之一 | 1e-3 | 1e-3 | 1e-3 | 误差超阈元素占比 ≤ 1e-3 |
| float32 | 浮点计算类·双万分之一 | 1e-4 | 1e-4 | 1e-4 | 误差超阈元素占比 ≤ 1e-4 |

- 相对误差 = `|actual - golden| / (|golden| + 1e-7)`。
- golden 口径：`clamp(predict - label, -sigma, sigma) / sigma * dout`（独立于 kernel，先 float64 计算再降 dtype）。
- 零通过风险：算子仅 clamp + 缩放 + 乘法，无舍入放大链路，各 dtype 误差超阈占比预期为 0。

## 参考资源

- [需求分析文档](docs/REQUIREMENTS.md)
- [详细设计文档](docs/DESIGN.md)
- [算子规格 spec.yaml](docs/spec.yaml)
- [aclnnAPI 接口文档](docs/aclnnSmoothL1LossGrad.md)
