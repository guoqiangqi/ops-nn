# ChamferDistance

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT系列产品</term>                       |    √     |
| <term>Atlas A3系列产品</term>    |    √     |
| <term>Atlas A2系列产品</term>     |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                              |    ×     |
| <term>Atlas训练系列产品</term>                              |    ×     |

## 功能说明

- 算子功能：计算两组二维点集之间的倒角距离（Chamfer Distance）。对第一组中的每个点，在第二组中找到距它最近的点，输出该最近距离与最近点的下标；再对称地对第二组做一遍。距离为平方欧氏距离，不开根。

- 计算公式：

  设点集按坐标平面分离存放，$xyz[0]$为全部x坐标、$xyz[1]$为全部y坐标，$B$为batch数、$N$为每个点集的点数。记第$b$个batch中第$i$个点为$p_{b,i}=(x_{b,i}, y_{b,i})$，则：

  $$
  d(b, i, j) = (x^1_{b,i} - x^2_{b,j})^2 + (y^1_{b,i} - y^2_{b,j})^2
  $$

  $$
  \text{dist1}_{b,i} = \min_{j} d(b, i, j), \quad \text{idx1}_{b,i} = \arg\min_{j} d(b, i, j)
  $$

  $$
  \text{dist2}_{b,j} = \min_{i} d(b, i, j), \quad \text{idx2}_{b,j} = \arg\min_{i} d(b, i, j)
  $$

  其中：

  - batch之间相互独立，两组点集的点数$N$必须相同。
  - 存在并列最小值时，取下标最小者。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述                                                         | 数据类型        | 数据格式 |
| ------ | -------------- | ------------------------------------------------------------ | --------------- | -------- |
| xyz1   | 输入           | 第一组二维点集，shape为$(2, B, N)$：xyz1[0]为全部x坐标、xyz1[1]为全部y坐标。 | FLOAT16、FLOAT、BFLOAT16 | ND       |
| xyz2   | 输入           | 第二组二维点集，shape与数据类型均与xyz1一致。                 | FLOAT16、FLOAT、BFLOAT16 | ND       |
| dist1  | 输出           | xyz1中每个点到xyz2的最小平方距离，shape为$(B, N)$，数据类型与xyz1一致。 | FLOAT16、FLOAT、BFLOAT16 | ND       |
| dist2  | 输出           | xyz2中每个点到xyz1的最小平方距离，shape为$(B, N)$，数据类型与xyz1一致。 | FLOAT16、FLOAT、BFLOAT16 | ND       |
| idx1   | 输出           | dist1对应的最近点下标，取值范围为$[0, N)$，shape为$(B, N)$。   | INT32           | ND       |
| idx2   | 输出           | dist2对应的最近点下标，取值范围为$[0, N)$，shape为$(B, N)$。   | INT32           | ND       |

## 约束说明

- xyz1的shape固定为3维且首维为2，首维是x、y两个坐标平面，不是点的坐标维度。
- xyz2的shape与数据类型必须与xyz1一致，即两组点集的batch数与点数相同。
- dist1、dist2的数据类型与xyz1一致；idx1、idx2的数据类型固定为INT32。
- 输出的shape由xyz1的第1、2维决定，即$(B, N)$。
- GE图模式的输入描述符中，`-1`表示未知维。例如`(2, -1, N)`的输出shape为`(-1, N)`。`(-2,)`表示未知秩，当xyz1为未知秩时，四个输出也推导为未知秩。执行时输入必须满足实际的shape约束。
- 输入和输出按连续ND布局存放。设备端接口按连续坐标平面寻址，非连续视图需要先转为连续张量。
- BFLOAT16仅<term>Ascend 950PR&950DT系列产品</term>支持，其余产品的数据类型支持FLOAT16、FLOAT。
- xyz1的$B$或$N$为0时（两组点集同时为空），dist1、dist2、idx1、idx2输出对应的空Tensor，算子正常返回。
- 坐标取值含inf或nan时，按IEEE规则参与比较与传播，不做拦截。
- <term>Ascend 950PR&950DT系列产品</term>：非空输入的点数`N`至多为`INT32_MAX + 1`，使最大下标`N - 1`可用INT32表示。输入`2 × B × N × 每元素字节数`必须能由INT64表示，实际可执行规模还取决于设备内存和框架限制。

### Ascend 950PR/950DT校验诊断

算子Host回调在参数校验失败时返回`ge::GRAPH_FAILED`。下表列出回调上报的诊断码。GE也可能在进入算子回调前拒绝不符合原型的输入，应用应按实际调用接口和日志检查返回值。

| 参数问题 | 诊断码 |
| --- | --- |
| 输入秩不是3 | `EZ0011` |
| 首维不是2或实际维度为负 | `EZ0009` |
| 两输入的已知维度不一致 | 推导阶段 `EZ0010`，Tiling 阶段 `EZ0009` |
| 点数下标或输入字节数超出可表示范围 | `EZ0015` |
| 输入类型不受支持 | `EZ0019` |
| 两输入类型不同 | 推导阶段 `EZ0021`，Tiling 阶段 `EZ0019` |

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| -------- | -------- | ---- |
| GE图模式 | [test_geir_chamfer_distance.cpp](examples/test_geir_chamfer_distance.cpp) | 通过[算子IR](./op_graph/chamfer_distance_proto.h)构图方式调用ChamferDistance算子。 |

### 编译运行GE示例

在Linux上安装CANN开发套件和与设备匹配的算子包。自定义算子包安装后，将其OPP目录（例如安装路径下的`opp/vendors/<vendor>`）加入`ASCEND_CUSTOM_OPP_PATH`。从本目录执行以下命令，并按环境替换安装路径和设备号。

```bash
source /usr/local/Ascend/cann/bin/setenv.bash
c++ -std=c++17 \
  -I"${ASCEND_HOME_PATH}/include" \
  -I"${ASCEND_HOME_PATH}/include/ge" \
  -I"${ASCEND_HOME_PATH}/include/graph" \
  -I"${ASCEND_HOME_PATH}/opp/built-in/op_proto/inc" \
  examples/test_geir_chamfer_distance.cpp \
  -L"${ASCEND_HOME_PATH}/lib64" -lge_runner -lgraph -lgraph_base \
  -o test_geir_chamfer_distance
./test_geir_chamfer_distance 0
```

样例默认使用设备0，构造两个shape为`(2, 4, 64)`的FLOAT点集，成功时打印四个输出的秩。Kernel和GEIR的验证方式及第三方比对前置条件见[测试说明](tests/st/arch35/README.md)。
