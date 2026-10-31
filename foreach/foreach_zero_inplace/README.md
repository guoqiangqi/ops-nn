# ForeachZeroInplace

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>   |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>    |     ×    |
|  <term>Atlas训练系列产品</term>    |     ×    |
|  <term>Kirin X90处理器系列产品</term> | √ |
|  <term>Kirin 9030处理器系列产品</term> | √ |

## 功能说明

- 算子功能：原地更新输入张量列表，输入张量列表的每个张量置为0。

- 计算公式：

  $$
  x = [{x_0}, {x_1}, ... {x_{n-1}}]\\
  $$

  $$
  x_i = 0 (i=0,1,...n-1)
  $$

- 特殊值语义：浮点输入中的`-0.0`、`NaN`、`+Inf`和`-Inf`均被覆盖为`+0.0`；整数输入（包括最小值和最大值）被覆盖为整数`0`。算子不读取输入值，结果按数据类型精确为零。

## 参数说明

<table style="table-layout: fixed; width: 1005px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 352px">
  <col style="width: 213px">
  <col style="width: 100px">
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
      <td>x</td>
      <td>输入/输出</td>
      <td>表示进行置0运算的动态张量列表，对应公式中的`x`。GEIR同名动态输出`x`是输入的ref镜像，复用更新后的storage，不分配独立结果；输入输出的成员数量、顺序、数据类型、数据格式、origin shape和storage shape逐项一致。</td>
      <td>FLOAT32、FLOAT16、INT32、INT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Kirin X90处理器系列产品</term>、<term>Kirin 9030处理器系列产品</term>的注册支持数据类型为FLOAT32、FLOAT16、INT32、INT16，不支持BFLOAT16。

## 约束说明

- ACLNN接口在Atlas A2/A3以及Ascend 950PR/950DT系列产品上支持非连续Tensor的原地清零，仅更新各Tensor逻辑view对应的元素，shape、stride和offset保持不变，view范围之外的storage数据保持不变。公开format合同仍为ND；为保持原有兼容行为，ACLNN参数校验仅拒绝私有storage format，接受非私有非ND不表示扩展公开format合同。Kernel和GEIR公开描述符为连续ND成员，arch35 Tiling不重复校验format。普通Tensor的origin shape必须等于storage shape，rank-0标量允许GE规范表示`origin shape=()`、`storage shape=(1,)`，不扩展ACLNN包装层的view回写语义。
- 支持空Tensor；空Tensor不写入数据。
- ACLNN接口支持空TensorList并将其作为成功的空操作；该语义不延伸为PyTorch或TorchAir支持。
- GEIR和direct Kernel/Tiling通路要求至少包含一个动态输入实例；空TensorList不属于这两条通路的公开契约。当前arch35实现单次接收1-256个动态输入实例，超过该容量时Tiling明确失败且不会静默处理前缀；该容量是当前实现边界，不是算子的数学语义最大值。
- 本算子包不提供PyTorch eager或TorchAir Aten通路；`torch._foreach_zero_`仅作为竞品语义和独立Golden参考，不属于本包公开调用接口。
- ACLNN调用方为每个成员提供具体shape；GEIR动态输入可使用动态shape/dynamic rank声明，具体实例化后仍须满足成员rank 0-8、列表内dtype一致和ND格式。

GEIR同时注册动态输入`x`和同名动态ref输出`x`。该输出用于表达并观察原地更新后的同一批Tensor storage，不表示存在独立结果storage。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn接口  | [test_aclnn_foreach_zero_inplace](examples/test_aclnn_foreach_zero_inplace.cpp) | 通过[aclnnForeachZeroInplace](docs/aclnnForeachZeroInplace.md)接口方式调用ForeachZeroInplace算子。 |
| 图模式 | [ForeachZeroInplace IR](op_graph/foreach_zero_inplace_proto.h) | 通过[算子IR](op_graph/foreach_zero_inplace_proto.h)构图；同名动态ref输出`x`返回原地更新后的数据。 |
| Kernel验证 | [Ascend C Kernel](op_kernel/arch35/foreach_zero_inplace.cpp) | 通过TTK Kernel模式直接验证动态、静态和二进制Kernel；direct Kernel/Tiling输入包含1-256个成员。 |
| PyTorch eager / TorchAir | - | 本算子包不提供该通路；PyTorch接口仅作为竞品语义参考。 |

## 编译与运行样例

运行前准备匹配的CANN、驱动和可用设备，并在当前shell加载CANN环境：

```bash
source /path/to/cann/set_env.sh
cd <ops-nn-repo>
```

`op_host/CMakeLists.txt`通过`DEPENDENCIES foreach_utils`使用共享foreach host实现。构建前请确认共享源码仍在仓库中；无需单独复制或安装：

```bash
test -d foreach/foreach_utils
test -f foreach/foreach_utils/op_host/foreach_tiling_func.cpp
test -f foreach/foreach_utils/op_host/foreach_proto_utils.h
```

编译、安装算子包并运行本目录的ACLNN样例：

```bash
bash build.sh --pkg --soc=ascend950 --vendor_name=custom --ops=foreach_zero_inplace -j8
./build_out/cann-ops-nn-custom_linux-*.run --force
bash build.sh --run_example foreach_zero_inplace eager cust --vendor_name=custom --soc=ascend950
```

最后一条命令会编译并运行[样例源码](examples/test_aclnn_foreach_zero_inplace.cpp)，非零输入的两个TensorList成员应打印为零。

### Kernel与GEIR验证

Kernel和GEIR验证需要安装ops-test-kit，并加载上一步安装的自定义算子包环境：

```bash
source <install-root>/vendors/<vendor-name>_nn/bin/set_env.bash
cd <ops-test-kit-repo>
```

算子包不内置验证CSV和Golden插件。请从[ops-test-kit仓库](https://gitcode.com/cann/ops-test-kit)获取框架，并按仓内`.claude/skills/ttk-how-write-case/SKILL.md`和`.claude/skills/ttk-how-write-plugin/SKILL.md`生成用例与TestSpec插件。Kernel与GEIR共用一份CSV；动态输出的origin shape、storage shape、dtype和format应逐项镜像输入，`output_inplace_indexes`按成员顺序声明输出与输入storage的ref关系。Golden为每个成员返回同shape、同dtype的精确正零结果，生成后先分别执行`ttk kernel --validate`和`ttk geir --validate`，再进行上板测试。

Kernel CSV将1-256个动态TensorList成员展开为输入，并通过`output_inplace_indexes`观察原地后状态；空列表和超过256个成员的输入由direct Kernel/Tiling明确拒绝。以下命令分别执行动态Shape、静态Shape和二进制匹配：

```bash
python3 -m ttk kernel -i <kernel-cases.csv> --plugin <golden.py> \
  -c=true -d=true -b=release --seed 42
```

GEIR CSV按输入成员逐项声明同名动态输出，并用`output_inplace_indexes`描述输出与输入storage的ref关系。构图、编译和执行入口为：

```bash
python3 -m ttk geir -i <geir-cases.csv> --plugin <golden.py> \
  -c=true -d=true -b=release --seed 42
```

`ForeachZeroInplace`的动态输入与动态输出数量必须一致；输出origin shape、storage shape和dtype由对应输入逐项推导。GEIR精度与性能验证应消费该ref输出，不再依赖测试工具额外读取零输出节点的输入后状态。
