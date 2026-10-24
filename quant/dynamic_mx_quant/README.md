# DynamicMxQuant

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT系列产品</term>                             |    √     |
| <term>Atlas A3系列产品</term>     |    ×     |
| <term>Atlas A2系列产品</term> |    ×     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                             |    ×     |
| <term>Atlas训练系列产品</term>                              |    ×     |

## 功能说明

- 算子功能：在给定的轴axis上，根据每blocksize个数，计算出这组数对应的量化尺度mxscale，然后对这组数每一个除以mxscale，根据round_mode转换到对应的dst_type，得到量化结果y。scale_alg选择量化算法；V3新增的scale_alg=3支持NVFP4，使用block16的FLOAT4_E2M1输出和FLOAT8_E4M3FN scale，原scale_alg=0/1/2继续使用FLOAT8_E8M0 scale。

## 参数说明

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 280px">
  <col style="width: 330px">
  <col style="width: 120px">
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
      <td>输入</td>
      <td>待量化数据。</td>
      <td>FLOAT16、BFLOAT16；V3的旧算法另支持FLOAT，NVFP4仅支持前两种</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>axis</td>
      <td>输入</td>
      <td>量化发生的轴</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>round_mode</td>
      <td>可选属性</td>
      <td>数据转换的模式</td>
      <td>STRING</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dst_type</td>
      <td>输入</td>
      <td>指定数据转换后y的类型</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>blocksize</td>
      <td>输入</td>
      <td>每次量化的元素个数</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scale_alg</td>
      <td>输入</td>
      <td>mxscale的计算方法</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dst_type_max</td>
      <td>可选属性（V2起）</td>
      <td>量化目标幅值上限；NVFP4必须为0，使用E2M1最大幅值6</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>max_low_bound</td>
      <td>可选属性（V3）</td>
      <td>scale_alg=1/3的块最大绝对值下限；NVFP4仅作用于非零有限amax，取值非负且转FP32后有限</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>输入x量化后的对应结果</td>
      <td>FLOAT4_E2M1、FLOAT4_E1M2、FLOAT8_E4M3FN、FLOAT8_E5M2</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>mxscale</td>
      <td>输出</td>
      <td>每个分组对应的量化尺度</td>
      <td>scale_alg=3为FLOAT8_E4M3FN；其他算法为FLOAT8_E8M0</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- 关于x、mxscale的shape约束说明如下：
  - rank(mxscale) = rank(x) + 1。
  - axis_change = axis if axis >= 0 else axis + rank(x)。
  - mxscale.shape[axis_change] = ceil(ceil(x.shape[axis_change] / blocksize) / 2)。
  - mxscale.shape[-1] = 2。
  - 其他维度与输入x一致。
- V3 NVFP4要求`scale_alg=3, dst_type=40, blocksize=16, dst_type_max=0`，仅量化尾轴，尾轴长度K为偶数，允许有效尾块不足16。y逻辑shape与x相同，每两元素打包为1字节；scale按块顺序存储、无两行交织，块数为奇数时末字节pad为0。
- NVFP4在源dtype内忽略NaN求max后Cast FP32，scale、倒数和元素乘法均为FP32，最终FP32预舍入→BF16 Cast→E2M1 Cast。有效元素全NaN时scale为`0x7F`、y每对为`0x77`；部分NaN位置输出+6。普通有限E2M1允许最多1相邻可表示ULP，scale、特殊值、符号和pad精确。完整的零、Inf、下溢、maxLowBound及roundMode合同见[V3接口文档](./docs/aclnnDynamicMxQuantV3.md)。

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_dynamic_mx_quant](./examples/arch35/test_aclnn_dynamic_mx_quant.cpp) | 通过[aclnnDynamicMxQuant](./docs/aclnnDynamicMxQuant.md)接口方式调用DynamicMxQuant算子。 |
| aclnn V3 NVFP4调用 | [test_aclnn_dynamic_mx_quant_nvfp4](./examples/arch35/test_aclnn_dynamic_mx_quant_nvfp4.cpp) | 使用[aclnnDynamicMxQuantV3](./docs/aclnnDynamicMxQuantV3.md)原符号，显式加载本地opapi；FP16短块示例输出`packed y=f7 scale=38,0`。 |

NVFP4正式功能回归已于2026-10-23在Ascend950PR_957b物理4号卡完成274/274项（271项ACLNN、3项图推导，含94项白盒），独立验收通过。实际测试使用CANN 9.2.0，未测性能、其他芯片或外部CI；测试入口、来源校验与证据位置见[ST说明](./tests/st/arch35/README.nvfp4.md)。
