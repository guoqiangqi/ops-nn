# ApplyGradientDescent

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>  |     ×    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>     |     ×    |
|  <term>Atlas训练系列产品</term>    |     ×    |

注：本仓（cann/ops-nn）中本算子注册与编包的SoC形态为ascend950、ascend350、ascend960dt（内核目录arch35，见`op_host/apply_gradient_descent_def.cpp`的`AddConfig`注册），其中仅ascend950对应上表中的Ascend 950PR&950DT系列产品；ascend350、ascend960dt暂无公开产品系列名映射。Atlas A2系列产品的支持由本仓`experimental/optim/apply_gradient_descent`目录（ascend910b）交付提供。上表按本仓可核验证据填写，未标记支持的产品系列不在本仓交付范围，其支持情况以CANN商用软件包的算子支持列表为准。

## 功能说明

- 算子功能：用于在梯度下降训练过程中更新模型参数。

- 计算公式：

$$
var = var - alpha \times delta
$$

其中：

- var：待更新的模型参数（张量）
- alpha：学习率（标量）
- delta：参数var对应的梯度（张量）

- 精度说明：FLOAT16、BFLOAT16输入先转换到FLOAT32完成中间计算，再转换回原数据类型输出；输入含NaN/Inf时，输出按IEEE 754语义传播。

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
      <td>var</td>
      <td>输入</td>
      <td>待更新的模型参数，公式中的var。与delta及输出var的shape必须完全一致；不支持空Tensor（见约束说明）。</td>
      <td>FLOAT、FLOAT16、BFLOAT16（须与alpha、delta及输出var一致）</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>alpha</td>
      <td>输入</td>
      <td>学习率，控制参数更新的步长，公式中的alpha。须为标量：0维张量或元素数为1的张量，计算时取其唯一元素值参与计算；数据类型须与var一致。</td>
      <td>FLOAT、FLOAT16、BFLOAT16（须与var一致）</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>delta</td>
      <td>输入</td>
      <td>对应参数var的梯度值，公式中的delta。与var及输出var的shape必须完全一致；不支持空Tensor（见约束说明）；数据类型须与var一致。</td>
      <td>FLOAT、FLOAT16、BFLOAT16（须与var一致）</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>use_locking</td>
      <td>属性</td>
      <td>是否使用锁机制保护var的更新，默认为False。该属性在算子IR中注册且有默认值；当前Ascend实现不读取该属性（更新不加锁），设置True与False的数值结果一致。</td>
      <td>Bool</td>
      <td>-</td>
    </tr>
    <tr>
      <td>var</td>
      <td>输出</td>
      <td>更新后的模型参数，公式中的var。输出端口与输入var同名，按GE inplace约定输出内存别名到输入var内存，即原地更新：调用后输入var的内容即为更新结果，不保留更新前的输入值；shape与数据类型与输入var一致。</td>
      <td>FLOAT、FLOAT16、BFLOAT16（与输入var一致）</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- 输入var、delta与输出var三者的shape必须完全一致（rank与各维度值均相同；0维标量与shape为`(1,)`的输入按`{1}`归一化后等价比较）。
- var、alpha、delta及输出var的数据类型必须一致，且仅支持FLOAT（float32）、FLOAT16（float16）、BFLOAT16（bfloat16）。
- alpha必须为标量：0维张量，或元素数为1的张量；计算时取其唯一元素值。
- 维度与格式：输入与输出均为ND格式，rank支持0~8维；rank大于8的输入不在支持域内。
- 空Tensor（任一维度为0、元素数为0）不支持：Tiling阶段校验失败、图执行报错终止，不产生有效输出。
- 动态shape：支持动态维度标记`-1`（表示该维长度未知）与动态rank标记`-2`（表示rank未知）；执行期shape具体化后仍须满足上述全部约束。
- 输入须为连续稠密张量：算子按线性偏移读写内存、不读取stride，非连续输入须由调用方先转换为连续内存再构图传入。
- 原地更新：输出var与输入var共享内存（GE inplace约定），调用后输入var的内容被更新结果覆盖。
- 精度行为：FLOAT16、BFLOAT16路径的中间计算在FLOAT32精度下完成后再转回原数据类型；次正规（subnormal）输入按硬件转换语义处理。
- use_locking属性：当前实现不读取该属性，仅作为接口兼容性声明保留。
- 上述约束在Tiling（图编译）阶段校验，违反时图执行报错终止、不产生输出。已定义的错误码如下：

| 错误码 | 拒绝场景 | 拒绝阶段 |
|---|---|---|
| EZ0019 | var数据类型不在float32/float16/bfloat16支持域内 | Tiling |
| EZ0021 | alpha或delta的数据类型与var不一致 | Tiling |
| EZ0020 | 输出var的数据类型与输入var不一致 | Tiling |
| EZ0010 | var、delta与输出var的shape不一致 | Tiling |
| EZ9999 | 公共ElewiseTiling校验的非法输入（如alpha形状与输出shape不匹配）、Tiling切分失败 | Tiling |
| E80001 | 必选输入/输出缺失 | 图编译 |
| E80012 | 输入秩超出[0, 8]支持域 | 图编译 |

  其余未在上表定义的失败场景不承诺公开错误码（未定义），具体失败原因以GE运行日志（plog）或`GEGetErrorMsgV2`返回的信息为准。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
|---|---|---|
| GE图模式 | [test_geir_apply_gradient_descent.cpp](examples/test_geir_apply_gradient_descent.cpp) | 通过[算子IR](op_graph/apply_gradient_descent_proto.h)构图方式调用ApplyGradientDescent算子。 |

本算子op_host为`ACLNNTYPE aclnn_exclude`且`DISABLE_IN_OPP TRUE`，不对外提供aclnn单算子接口，仅支持GE图模式调用。
