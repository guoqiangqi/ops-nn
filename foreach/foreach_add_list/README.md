# ForeachAddList

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     √    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     ×    |
|  <term>Atlas 推理系列产品</term>    |     ×    |
|  <term>Atlas 训练系列产品</term>    |     ×    |
|  <term>Kirin X90 处理器系列产品</term> | √ |
|  <term>Kirin 9030 处理器系列产品</term> | √ |

## 功能说明

- 算子功能：两个Tensor列表中的元素逐个相加，并可以通过alpha参数调整相加系数。

- 计算公式：

  $$
  x1 = [{x1_0}, {x1_1}, ... {x1_{n-1}}], x2 = [{x2_0}, {x2_1}, ... {x2_{n-1}}]\\
  y = [{y_0}, {y_1}, ... {y_{n-1}}]\\
  $$

  $$
  y_i = x1_i + x2_i * alpha (i=0,1,...n-1)
  $$

## 参数说明

<table style="undefined;table-layout: fixed; width: 1005px"><colgroup>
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
      <td>x1</td>
      <td>输入</td>
      <td>表示加法运算的第一个输入张量列表，对应公式中的`x1`。该参数中所有Tensor的数据类型保持一致。</td>
      <td>FLOAT32、FLOAT16、INT32、BFLOAT16、INT16、INT8、UINT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>输入</td>
      <td>表示加法运算的第二个输入张量列表，对应公式中的`x2`。数据类型、数据格式和shape与入参`x1`的数据类型、数据格式和shape一致，该参数中所有Tensor的数据类型保持一致。</td>
      <td>FLOAT32、FLOAT16、INT32、BFLOAT16、INT16、INT8、UINT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>alpha</td>
      <td>输入</td>
      <td>表示加法运算中第二个输入的系数，对应公式中的`alpha`。元素个数为1。数据类型与入参`x1`的数据类型具有一定对应关系：当`x1`的数据类型为FLOAT32、FLOAT16、INT32时，数据类型与`x1`的数据类型保持一致；当`x1`的数据类型为BFLOAT16时，数据类型支持FLOAT32。当`x1`的数据类型为INT16、INT8、UINT8时，数据类型支持INT32。</td>
      <td>FLOAT32、FLOAT16、INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>表示加法运算的输出张量列表，对应公式中的`y`。数据类型和数据格式与入参`x1`的数据类型和数据格式一致，shape size大于等于入参`x1`的shape size。该参数中所有Tensor的数据类型保持一致。</td>
      <td>FLOAT32、FLOAT16、INT32、BFLOAT16、INT16、INT8、UINT8</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- Kirin X90/Kirin 9030处理器系列产品：不支持BFLOAT16、INT16、INT8、UINT8。
- Ascend 950PR/Ascend 950DT：支持 INT16/INT8/UINT8（整数溢出按二补码回绕，对齐 torch._foreach_add，与 910B 实现一致）。

## 约束说明

- 输出不支持非连续Tensor。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn接口  | [test_aclnn_foreach_add_list](examples/test_aclnn_foreach_add_list.cpp) | 通过[aclnnForeachAddList](docs/aclnnForeachAddList.md)接口方式调用ForeachAddList算子。 |
| aclnn接口  | [test_aclnn_foreach_add_list_v2](examples/test_aclnn_foreach_add_list_v2.cpp) | 通过[aclnnForeachAddListV2](docs/aclnnForeachAddListV2.md)接口方式调用ForeachAddList算子。 |
| 图模式 | -  | 通过[算子IR](op_graph/foreach_add_list_proto.h)构图方式调用ForeachAddList算子。         |

## INT16/INT8/UINT8 回绕语义与测试

ascend950(arch35) 对 int16/int8/uint8 的整数溢出采用**二补码回绕**（与 torch `_foreach_add`、910B 实现一致；非饱和截断）。
kernel 用 lo-hi 收口：int8 `(r & 0x7F) - (r & 0x80)`、uint8 `r & 0xFF`、int16 `(r & 0x7FFF) - (r & 0x8000)`。

### 测试

```bash
# UT（tilingKey 映射用例见 tests/ut/op_host/arch35/，SIMT kernel 用例见 tests/ut/op_kernel/arch35/）
bash build.sh -u --ophost --ops=foreach_add_list --soc=ascend950
bash build.sh -u --opkernel --ops=foreach_add_list --soc=ascend950

# 950 黄区机：build + install + ophost UT 一键执行
source <cann>/set_env.sh
bash scripts/run_950_test.sh

# ttk ST（声明式用例 + golden 插件，int8/int16/uint8 回绕与精度回归）
bash scripts/ci/ops_st_test.sh --soc_version=ascend950 --ops=foreach_add_list --test_type=kernel
```

### ttk 边界用例

`tests/st/arch35/ttk_kernel_foreach_add_list_st.csv` 声明 int8/int16/uint8 共 27 个用例：
数值等价类（dtype 全范围/小值/中值/零值）× alpha 等价类（小值/中值/零/INT32 全范围）组合，
shape 覆盖 31/32/33（非 32B 对齐）、多 tensor list、10000 大 tensor。
回归用例 `alpha2p24`（alpha=16777217，期望回绕为 1）与 `alphamax`（alpha=INT32_MAX）
用于防止 alpha 转 float 的精度丢失。golden 见 `tests/assets/golden.py`
（alpha 折减到目标位宽后委托 torch `_foreach_add`，与 int64 整数乘加 + 截断逐位一致）。
