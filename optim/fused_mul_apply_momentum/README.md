# FusedMulApplyMomentum

## 产品支持情况

| 产品 | 是否支持 |
|:-----|:-------:|
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

产品支持表描述CANN软件栈中该算子的支持情况；本目录的Ascend C实现面向Ascend 950PR/950DT系列产品。A2/A3本轮仅完成旧CANN源码及算子注册配置对照，未进行上板验证。

## 功能说明

- 算子功能：实现 SGD with Momentum 优化器的参数更新，融合梯度乘法（`grad = x1 * x2`），用于深度学习训练中反向传播后的参数更新阶段，适用于混合精度训练场景下的梯度缩放（Loss Scaling）。
- 计算公式：

  **标准模式**（use_nesterov = false）：

  $$
  \text{accum}_{t} = \text{accum}_{t-1} \cdot m + x_1 \cdot x_2
  $$

  $$
  \text{var}_{t} = \text{var}_{t-1} - \text{accum}_{t} \cdot \eta
  $$

  **Nesterov 模式**（use_nesterov = true）：

  $$
  \text{accum}_{t} = \text{accum}_{t-1} \cdot m + x_1 \cdot x_2
  $$

  $$
  \text{var}_{t} = \text{var}_{t-1} - x_1 \cdot x_2 \cdot \eta - \text{accum}_{t} \cdot m \cdot \eta
  $$

  其中 $var$ 为模型参数，$accum$ 为动量累积器，$x_1$ 为梯度张量，$x_2$ 为梯度缩放因子，$m$ 为动量系数，$\eta$ 为学习率。

## 参数说明

以下参数和约束适用于Ascend 950PR/950DT系列产品。

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
|:-------|:--------------|:-----|:--------|:--------|
| var | 输入 | 待更新的模型参数，对应公式中 var<sub>t-1</sub>。 | FLOAT、FLOAT16 | ND |
| accum | 输入 | 动量累积器，对应公式中 accum<sub>t-1</sub>。shape 与 var 相同。 | FLOAT、FLOAT16 | ND |
| lr | 输入 | 学习率，对应公式中 η，标量。 | FLOAT、FLOAT16 | ND |
| x1 | 输入 | 梯度张量，对应公式中 x<sub>1</sub>。shape 与 var 相同。 | FLOAT、FLOAT16 | ND |
| momentum | 输入 | 动量系数，对应公式中 m，标量，典型值 0.9。 | FLOAT、FLOAT16 | ND |
| x2 | 输入 | 梯度缩放因子，对应公式中 x<sub>2</sub>，标量。 | FLOAT、FLOAT16 | ND |
| var | 输出 | 更新后的模型参数，对应公式中 var<sub>t</sub>。inplace 复用输入 var 端口（输出端口名与输入相同）。shape 和 dtype 与 var 相同。 | FLOAT、FLOAT16 | ND |
| accum | 输出 | 更新后的动量累积器，对应公式中 accum<sub>t</sub>。inplace 复用输入 accum 端口（输出端口名与输入相同）。shape 和 dtype 与 var 相同。 | FLOAT、FLOAT16 | ND |
| use_nesterov | 属性 | <ul><li>Nesterov模式开关。</li><li>默认值为false。</li></ul> | 布尔型 | - |
| use_locking | 属性 | <ul><li>锁控制（TensorFlow兼容保留，不使用）。</li><li>默认值为false。</li></ul> | 布尔型 | - |

## 约束说明

- var、accum、x1 三个 Tensor 的 shape 和数据类型必须完全一致。
- lr、momentum、x2 为单元素Tensor（可为0维或其他元素数为1的shape），数据类型必须与 Tensor 的数据类型一致。
- 仅 lr、momentum、x2 三个标量支持广播参与计算；var、accum、x1 之间不支持广播，shape 必须完全一致。
- 仅支持ND数据格式（不支持NC1HWC0/NCHW/NHWC/C1HWNCoC0/FRACTAL_Z等其他format，非ND输入/输出在Host侧报错）。
- use_locking 属性为 TensorFlow 兼容保留，Ascend C 实现中不使用。
- 算子默认确定性实现，相同输入产生相同输出。
- 支持空 Tensor（0 元素）输入：Host 侧 Tiling 短路直接返回，输出为同 shape 空 Tensor（自动处理）。
- Tensor rank 范围 0~8。
- Kernel直接处理具体shape。图模式可用-1描述动态维度、-2描述未知rank，执行时需具体化并满足上述输入约束。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
|:--------|:--------|:-----|
| GE图模式 | [test_geir_fused_mul_apply_momentum](examples/test_geir_fused_mul_apply_momentum.cpp) | 通过[算子IR](op_graph/fused_mul_apply_momentum_proto.h)构图方式调用FusedMulApplyMomentum算子。 |

### 示例编译与运行

示例 `examples/test_geir_fused_mul_apply_momentum.cpp` 演示通过 GE 图模式构图调用本算子。

- 依赖来源：
  - GE 图模式公开头文件（`ge_api.h`、`graph.h`、`tensor.h`、`ge_ir_build.h`、`array_ops.h` 等）由 CANN 开发环境提供，位于 CANN 安装目录的 `include/`（及其子目录）下，无需单独下载。
  - 算子原型头 `fused_mul_apply_momentum_proto.h` 位于本算子目录 `op_graph/` 下，示例以相对路径引用，无需额外安装。
  - 链接依赖 GE 图模式运行库（如 `libge_runner` 等），随 CANN 开发环境安装在 `lib64/` 下，具体库名以所用 CANN 版本为准。
- 编译步骤（以已配置 CANN 环境变量 `${ASCEND_HOME_PATH}` 为例）：

  ```bash
  g++ -std=c++17 examples/test_geir_fused_mul_apply_momentum.cpp \
      -I${ASCEND_HOME_PATH}/include \
      -I${ASCEND_HOME_PATH}/include/ops/op_proto \
      -L${ASCEND_HOME_PATH}/lib64 \
      -lge_runner -o fused_mul_apply_momentum_demo
  ```

  不同 CANN 版本下 GE 头文件所在子目录与链接库名可能不同，请以实际安装的 CANN 开发环境为准。
- 运行步骤：示例在源码内设置设备（`ge.exec.deviceId=0`）并完成 `GEInitialize` → 构图 → `AddGraph` → `RunGraph` → `GEFinalize` 全流程，无需外部输入文件，直接执行生成的二进制即可：

  ```bash
  ./fused_mul_apply_momentum_demo
  ```

- 输入说明：示例的 6 个输入数据均在源码内生成——`var`、`accum`、`x1` 为 shape `{8, 16}` 的全 2.0 常量张量，`lr`、`momentum`、`x2` 为 shape `{1}` 的全 2.0 常量标量，输入 dtype 为 FP16（`CreateOppInGraph(DT_FLOAT16, ...)`）；运行成功时打印输出 shape 与 dtype。
