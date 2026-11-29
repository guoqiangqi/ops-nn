# DeformableOffsetsGrad\r
\r
## 产品支持情况\r
\r
| 产品                                                         | 是否支持 |\r
| :----------------------------------------------------------- | :------: |\r
| <term>Ascend 950PR&950DT系列产品</term>                       |    √     |\r
| <term>Atlas A3系列产品</term>      |    √     |\r
| <term>Atlas A2系列产品</term>       |    √     |\r
\r
## 功能说明\r
\r
- 算子功能：DeformableOffsets算子的目的是根据offsets（kernel采样点的偏移值）来收集用于卷积的特征采样点，并对其进行重组，方便Conv2d算子进行卷积计算。而DeformableOffsetsGrad即为这一过程的反向：以卷积反向传播得到的、相对于DeformableOffsets前向输出y的梯度`grad`为输入，结合前向的输入特征`x`与偏移值`offsets`，计算并输出`x`的梯度`grad_x`与`offsets`的梯度`grad_offsets`。\r
\r
## 参数说明\r
\r
<table style="undefined;table-layout: fixed; width: 980px"><colgroup>\r
  <col style="width: 100px">\r
  <col style="width: 150px">\r
  <col style="width: 280px">\r
  <col style="width: 330px">\r
  <col style="width: 120px">\r
  </colgroup>\r
  <thead>\r
    <tr>\r
      <th>参数名</th>\r
      <th>输入/输出/属性</th>\r
      <th>描述</th>\r
      <th>数据类型</th>\r
      <th>数据格式</th>\r
    </tr></thead>\r
  <tbody>\r
    <tr>\r
      <td>grad</td>\r
      <td>输入</td>\r
      <td>相对于DeformableOffsets前向输出y的梯度。shape为[N, outH*K_H, outW*K_W, C]，其中outH/outW由约束说明中的输出尺寸公式计算，C与x的通道数一致。</td>\r
      <td>DT_FLOAT16, DT_FLOAT, DT_BF16</td>\r
      <td>NHWC</td>\r
    </tr>\r
    <tr>\r
      <td>x</td>\r
      <td>输入</td>\r
      <td>DeformableOffsets前向的输入特征（原始输入数据）。shape为[N, inH, inW, C]。</td>\r
      <td>DT_FLOAT16, DT_FLOAT, DT_BF16</td>\r
      <td>NHWC</td>\r
    </tr>\r
    <tr>\r
      <td>offsets</td>\r
      <td>输入</td>\r
      <td>kernel采样点的偏移值。shape为[N, outH, outW, deformable_groups*K_H*K_W*3]，每个采样点含x/y偏移与mask共3个分量（modulated=true时），outH/outW由约束说明中的输出尺寸公式计算。</td>\r
      <td>DT_FLOAT16, DT_FLOAT, DT_BF16</td>\r
      <td>NHWC</td>\r
    </tr>\r
    <tr>\r
      <td>grad_x</td>\r
      <td>输出</td>\r
      <td>x的梯度。shape与x相同：[N, inH, inW, C]。</td>\r
      <td>DT_FLOAT16, DT_FLOAT, DT_BF16</td>\r
      <td>NHWC</td>\r
    </tr>\r
    <tr>\r
      <td>grad_offsets</td>\r
      <td>输出</td>\r
      <td>相对于输入offsets的梯度。shape与offsets相同：[N, outH, outW, deformable_groups*K_H*K_W*3]。</td>\r
      <td>DT_FLOAT16, DT_FLOAT, DT_BF16</td>\r
      <td>NHWC</td>\r
    </tr>\r
    <tr>\r
      <td>strides</td>\r
      <td>必填属性</td>\r
      <td>滑动窗口的步长，包含4个整数的列表。data_format为"NHWC"时取值为(1, stridesH, stridesW, 1)，为"NCHW"时为(1, 1, stridesH, stridesW)；stridesH/stridesW不可为0，N维strides[0]必须为1。</td>\r
      <td>INT64</td>\r
      <td>-</td>\r
    </tr>\r
    <tr>\r
      <td>pads</td>\r
      <td>必填属性</td>\r
      <td>填充维度，包含4个整数的列表，[padTop, padBottom, padLeft, padRight]。</td>\r
      <td>INT64</td>\r
      <td>-</td>\r
    </tr>\r
    <tr>\r
      <td>ksize</td>\r
      <td>必填属性</td>\r
      <td>卷积核的大小，包含2个整数的列表，(K_H, K_W)。</td>\r
      <td>INT64</td>\r
      <td>-</td>\r
    </tr>\r
    <tr>\r
      <td>dilations</td>\r
      <td>可选属性</td>\r
      <td>每个维度的伸缩因子，包含4个整数的列表。默认值[1, 1, 1, 1]。N维dilations[0]必须为1。</td>\r
      <td>INT64</td>\r
      <td>-</td>\r
    </tr>\r
    <tr>\r
      <td>data_format</td>\r
      <td>可选属性</td>\r
    <td>数据格式，仅支持"NHWC"，默认值为"NHWC"。OpDef注册的默认值与算子IR（proto）注册的默认值均为"NHWC"，两者已对齐。该属性仅决定strides/dilations列表的下标解释顺序，输入张量的存储格式固定为NHWC。</td>\r
      <td>STRING</td>\r
      <td>-</td>\r
    </tr>\r
    <tr>\r
      <td>deformable_groups</td>\r
      <td>可选属性</td>\r
      <td>C轴上的分组数，默认值1。必须大于0，且必须等于offsets通道数/(K_H*K_W*3)（modulated=true时每个采样点含3个偏移分量）。</td>\r
      <td>INT32</td>\r
      <td>-</td>\r
    </tr>\r
    <tr>\r
      <td>modulated</td>\r
      <td>可选属性</td>\r
      <td>布尔值，指定DeformableConv2D的版本，true表示v2，false表示v1，默认值true。当前仅支持true。</td>\r
      <td>BOOL</td>\r
      <td>-</td>\r
    </tr>\r
  </tbody></table>\r
\r
## 约束说明\r
\r
- 输入`grad`、`x`、`offsets`的shape必须为4D。\r
- **不支持空tensor**：`grad`、`x`、`offsets`任一输入的元素总数为0（任一维度为0）时，算子在Tiling阶段直接拒绝执行并通过日志上抛报错，不会得到空输出。\r
- 输入张量的存储格式固定为NHWC。\r
- `strides`、`pads`、`dilations`的长度必须为4，`ksize`的长度必须为2。\r
- `offsets`的H/W分别等于按输出尺寸公式计算出的outH/outW。\r
- `grad`的H/W必须分别等于`offsets`的H/W乘以`ksize`的对应元素；输出`grad_offsets`的H/W必须与`offsets`的H/W一致。\r
- `grad`、`x`、`offsets`、`grad_offsets`的batch维N必须一致。\r
- 按下方输出尺寸公式计算得到的outH/outW必须大于0；`x`的通道维C必须大于0。\r
- 索引路径与容量说明：`grad`/`x`/`offsets`任一张量元素总数不超过INT32上限（2147483647）时走int32索引内核；任一超过该上限时自动切换int64索引内核。单张量最大元素数受设备内存约束。\r
- 违反上述任一约束的输入在图编译/Tiling阶段被拒绝并经错误日志上抛；本算子无独立公开错误码。\r
\r
**输出尺寸公式**（与[算子IR](./op_graph/deformable_offsets_grad_proto.h)定义一致，`//`表示整除）：\r
\r
$$\r
outH = (inH + pads[0] + pads[1] - (dilationsH * (K_H - 1) + 1)) // stridesH + 1\r
$$\r
\r
$$\r
outW = (inW + pads[2] + pads[3] - (dilationsW * (K_W - 1) + 1)) // stridesW + 1\r
$$\r
\r
## 调用说明\r
\r
| 调用方式 | 样例代码                                                                   | 说明                                                           |\r
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|\r
| GE图模式 | [test_geir_deformable_offsets_grad](./examples/arch35/test_geir_deformable_offsets_grad.cpp)   | 通过[算子IR](./op_graph/deformable_offsets_grad_proto.h)构图方式调用DeformableOffsetsGrad算子。 |\r
\r
- 算子已注册InferShape/InferDataType推导回调（`grad_x`的shape/dtype跟随`x`，`grad_offsets`跟随`offsets`），并开启动态shape/动态rank支持，可在GE中动态构图调用。\r
- 本算子无公开aclnnAPI入口（构建配置为`ACLNNTYPE aclnn_exclude`）；`op_api/`目录交付的L0级接口仅供算子内部级联复用，不对外承诺。\r
