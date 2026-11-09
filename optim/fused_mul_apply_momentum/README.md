# FusedMulApplyMomentum

## 产品支持情况

下表的“√”表示 CANN 软件栈支持该算子。**本目录的 Ascend C 实现仅面向 Ascend 950PR/950DT 系列产品**。

| 产品 | 是否支持 |
|:-----|:-------:|
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |
| <term>Atlas 200I/500 A2推理产品</term> | √ |
| <term>Atlas推理系列产品</term> | √ |
| <term>Atlas训练系列产品</term> | √ |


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

- 精度（Ascend 950PR/950DT）：FP16 路径的中间张量结果按 FP16 舍入，最终输出数据类型与输入一致。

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

- Kernel直接调用要求连续存储的ND Tensor；ACLNN接口支持非连续输入视图，并将更新结果写回var和accum视图。

- var、accum、x1 三个 Tensor 的 shape 和数据类型必须完全一致。
- lr、momentum、x2 为单元素Tensor（可为0维或其他元素数为1的shape），数据类型必须与 Tensor 的数据类型一致。
- 仅 lr、momentum、x2 三个标量支持广播参与计算；var、accum、x1 之间不支持广播，shape 必须完全一致。
- 对外支持ND数据格式。
- use_locking 属性为接口兼容保留，默认false；当前Ascend C实现不提供跨调用或跨stream的额外互斥保护。
- 算子默认确定性实现，相同输入产生相同输出。
- 输入的 shape、dtype、format 及标量参数均合法时，支持主张量为空 Tensor，输出为同 shape 的空 Tensor。
- 算子不额外限制输入rank；具体维数受调用框架的张量表示能力约束。高维输入在Tiling内部折叠执行，输入/输出shape保持原接口语义。
- Kernel直接处理具体shape。图模式可用-1描述动态维度、-2描述未知rank，执行时需具体化并满足上述输入约束。

- 不额外限制浮点输入值域；NaN、Inf及非规格化数按目标产品的浮点运算行为处理。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
|:--------|:--------|:-----|
| ACLNN | [调用示例](examples/test_aclnn_fused_mul_apply_momentum.cpp) | 支持非连续视图输入及var/accum回写，约束见[接口说明](docs/aclnnFusedMulApplyMomentum.md)。 |
| GE图模式 | [test_geir_fused_mul_apply_momentum](examples/test_geir_fused_mul_apply_momentum.cpp) | 通过[算子IR](op_graph/fused_mul_apply_momentum_proto.h)构图方式调用FusedMulApplyMomentum算子。 |

### 示例编译与运行

在算子目录下执行。编译命令兼容 `compiler/` 子目录与平铺的 CANN 安装布局。先加载已安装CANN和算子包的环境，并激活已安装CANN所需Python依赖的环境。`CANN_HOME`为CANN安装目录，`CUSTOM_OPP_PATH`为本算子包的vendor目录。

```bash
source "${CANN_HOME}/set_env.sh"
source "${CUSTOM_OPP_PATH}/bin/set_env.bash"
export PYTHONHOME="$(python3 -c 'import sys; print(sys.prefix)')"
export LD_LIBRARY_PATH="${PYTHONHOME}/lib:${LD_LIBRARY_PATH}"
CANN_COMPILER_ROOT="${CANN_HOME}/compiler"
if [ ! -d "${CANN_COMPILER_ROOT}/include" ]; then
    CANN_COMPILER_ROOT="${CANN_HOME}"
fi
g++ -std=c++17 -D_GLIBCXX_USE_CXX11_ABI=0 examples/test_geir_fused_mul_apply_momentum.cpp \
    -I"${CANN_COMPILER_ROOT}/include" -I"${CANN_COMPILER_ROOT}/include/graph" -I"${CANN_COMPILER_ROOT}/include/ge" \
    -I"${CANN_HOME}/opp/built-in/op_graph/inc" -L"${CANN_COMPILER_ROOT}/lib64" -L"${CANN_COMPILER_ROOT}/lib64/stub" \
    -lge_runner -lgraph -lgraph_base -o fused_mul_apply_momentum_demo
./fused_mul_apply_momentum_demo
```

示例默认使用设备0。独立C++程序会加载Python运行时；应使其Python库与依赖环境一致。若GE初始化提示缺少Python模块，应先修正该环境，再运行示例。

示例使用FP16输入：var、accum、x1为shape {8,16}的全2.0张量，lr、momentum、x2为shape {1}的全2.0单元素张量，use_nesterov=false；运行后输出两个更新结果的元素总数和dtype。
