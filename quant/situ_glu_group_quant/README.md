# SituGluGroupQuant

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT系列产品</term>                       |    √     |
| <term>Atlas A3系列产品</term>                                 |    ×     |
| <term>Atlas A2系列产品</term>                                 |    ×     |
| <term>Atlas 200I/500 A2推理产品</term>                        |    ×     |
| <term>Atlas推理系列产品</term>                                 |    ×     |
| <term>Atlas训练系列产品</term>                                 |    ×     |

## 功能说明

- 算子功能：面向 MoE 分组场景，将稀疏 SiTU 门控激活与 MXFP8（e4m3fn，blocksize=32）尾轴动态量化融合为一个算子。输入 `x` 最后一维为拼接的 gate/up 两半（2\*EPR）；激活结果驻留片上不回写 GM，随后按 MX 算法量化为 `y`(FLOAT8_E4M3FN) + `y_scale`(FLOAT8_E8M0)。激活部分与两个小算子串联 `npu_situ_and_mul_sparse -> npu_dynamic_mx_quant(dst=e4m3fn)` 在有效行内逐位一致。
- 激活公式（gate/up 的选取方向由属性 `activate_left` 决定）：

  $$
  g = \beta \cdot \tanh\left(\frac{gate}{\beta}\right) \cdot \frac{1}{1+e^{-gate}},\qquad
  u = linear\_beta \cdot \tanh\left(\frac{up}{linear\_beta}\right)
  $$

  $$
  act = g \times u
  $$

  全程在 fp32 域计算（单次退出舍入），无中间低精度回退；可选输入 `weight` 存在时按行缩放：$act = fp32(act) \times w[row]$。

- 量化说明：沿 `axis`（当前仅 -1 轴）每 32 个元素为一个 MX block，从 block 内最大绝对值 Amax 的指数域导出 FLOAT8_E8M0 缩放因子 s（OCP MX 语义），block 内每个元素除以 s 后按 `round_mode` 舍入并饱和到 FLOAT8_E4M3FN 范围，得到 y。Amax 非有限值（NaN）的 block 整组置零（y=+0、y_scale=0），Inf 按符号保留。
- 分组语义（`group_index` 存在时）：group_index 第 i 个元素为专家 i 分到的 token 行数（count 模式），kernel 逐元素累加得到有效行数 validRows = min(sum(group_index), totalRows)，仅处理前 validRows 行，其余 padding 行不写出；`group_index` 不传时为全行模式（所有行参与计算）。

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
      <td>待激活量化的数据，最后一维为拼接的 gate/up 两半（2*EPR），最后一维必须为正偶数。零长维度退化为 0 行计算，不拒收。</td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>weight</td>
      <td>可选输入</td>
      <td>每个 token（行）的缩放因子，元素个数与 x 展开后的总行数一致，按全局行号索引。存在时激活结果在 fp32 域按行缩放后再量化；不传则不缩放。</td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>group_index</td>
      <td>可选输入</td>
      <td>每个专家分到的 token 行数。不传 = 全行模式；传入 = 分组稀疏语义（validRows = min(sum, totalRows)，padding 行不写出）。</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>beta</td>
      <td>属性</td>
      <td>gate 支路的 SiTU 激活参数，必须大于 0。</td>
      <td>double</td>
      <td>-</td>
    </tr>
    <tr>
      <td>linear_beta</td>
      <td>属性</td>
      <td>up 支路软限幅参数：≤0 禁用（up 直通），>0 启用（幅度钳位 ±linear_beta）。默认 0.0（禁用）。</td>
      <td>double</td>
      <td>-</td>
    </tr>
    <tr>
      <td>activate_left</td>
      <td>属性</td>
      <td>gate/up 方向选择：true 时 gate 取 x 前半部分（移植前原始方向）；false（默认）时 gate 取 x 后半部分。</td>
      <td>bool</td>
      <td>-</td>
    </tr>
    <tr>
      <td>axis</td>
      <td>属性</td>
      <td>量化轴，当前仅支持 -1（尾轴）。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>quant_mode</td>
      <td>属性</td>
      <td>量化模式，当前仅支持 0（MX 量化）。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dst_type</td>
      <td>属性</td>
      <td>目标量化数据类型，当前仅支持 36（FLOAT8_E4M3FN）。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dst_type_max</td>
      <td>属性</td>
      <td>目标数据类型数值上限，取值 >= 0，当前不参与计算。</td>
      <td>double</td>
      <td>-</td>
    </tr>
    <tr>
      <td>round_mode</td>
      <td>属性</td>
      <td>舍入模式，当前仅支持 rint。</td>
      <td>String</td>
      <td>-</td>
    </tr>
    <tr>
      <td>group_list_type</td>
      <td>属性</td>
      <td>group_index 语义模式：0 = cumsum 模式（预留，传入会被拒收）；1 = count 模式（当前语义，必须显式传入）。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>量化结果，shape = x.shape[:-1] + [EPR]。</td>
      <td>FLOAT8_E4M3FN</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y_scale</td>
      <td>输出</td>
      <td>MX 量化缩放因子，shape = x.shape[:-1] + [ceil(ceil(EPR/32)/2), 2]，按每 32 个元素一组与 y 对应。</td>
      <td>FLOAT8_E8M0</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- x.shape[-1] 必须为正偶数；EPR = x.shape[-1] / 2 必须为 32 的倍数且在 [128, 3072] 区间内（tiling 防呆校验拒收，越界场景对应原算子已知缺陷：EPR &lt; 128 时 y_scale 静默丢失、EPR % 32 != 0 时尾组垃圾）。
- beta > 0。linear_beta ≤ 0 禁用 up 支路软限幅（up 直通），> 0 启用，任意取值合法。
- x 支持 1 维及以上（无 8 维上限校验），不拒空 Tensor（零长维度退化为 0 行，与移植前原算子口径一致）；数据格式支持 ND/NCL/NCHW/NCDHW（连续存储视同 ND）。
- group_list_type 当前必须显式传 1（count 模式），传 0（cumsum 预留模式）会被拒收。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|----------|----------|------|
| aclnn调用 | [test_aclnn_situ_glu_group_quant](./examples/arch35/test_aclnn_situ_glu_group_quant.cpp) | 通过 aclnnSituGluGroupQuant 接口方式调用 SituGluGroupQuant 算子，接口签名与参数详见 [aclnn_situ_glu_group_quant.h](./op_host/op_api/aclnn_situ_glu_group_quant.h)。 |
| 图模式（C++ GE API） | [test_geir_situ_glu_group_quant](./examples/arch35/test_geir_situ_glu_group_quant.cpp) | 通过 op_graph proto 建图 + GE 图编译执行，覆盖分组/zero-token/padding 场景。 |
| torch.ops 调用 | [test_situ_glu_group_quant](./tests/torch/test_situ_glu_group_quant.py) | 通过 torch.ops.cann_ops_nn.situ_glu_group_quant 接口调用，安装 torch 扩展 whl 后可直接运行，使用说明见 [torchapi_situ_glu_group_quant](./docs/torchapi_situ_glu_group_quant.md)。 |
| torchair 图模式 | [graph_convert_situ_glu_group_quant](./torch_extension/graph_convert_situ_glu_group_quant.py) | converter 代码就绪，需具备 torchair 的环境验证图模式转换。 |

构建 / 测试 / TTK golden 命令：

```bash
bash build.sh -u --ophost   --ops=situ_glu_group_quant --soc=ascend950   # host UT
bash build.sh -u --opkernel --ops=situ_glu_group_quant --soc=ascend950   # kernel UT
bash build.sh --opkernel    --ops=situ_glu_group_quant --soc=ascend950   # kernel binary
bash build.sh --pkg         --ops=situ_glu_group_quant --soc=ascend950   # 出包
bash build.sh --run_example situ_glu_group_quant eager cust --soc=ascend950  # 上板 example（aclnn eager）
bash build.sh --run_example situ_glu_group_quant graph --soc=ascend950       # 上板 example（C++ GE 图模式）
bash build.sh --torch_extension --ops=situ_glu_group_quant                   # torch 扩展 whl

# TTK golden 测试（在 ops-test-kit 仓目录，需先 source CANN 与算子 opp 包环境）：
# 用例表位于 tests/st/arch35/（kernel/aclnn/geir 三表同矩阵 47 例，覆盖奇 gc、
# weight、lb 开关、K 批边界、行数极值、rank-3）；geir 表需 GE 执行路径可用的
# CANN 版本（如 9.1.0）运行。
# 注意：不要传 --compare mixed——该判据会把 golden 输入升精度（Promote），fp16 用例
# 会因参考口径改变而误报 FAIL；默认判据按 golden spec 的 binary_equal 逐字节比对。
python3 -m ttk aclnn \
    -i <本仓>/quant/situ_glu_group_quant/tests/st/arch35/ttk_aclnn_situ_glu_group_quant_st.csv \
    --plugin <本仓>/quant/situ_glu_group_quant/tests \
    --pc=1 --seed=42 -o result.csv
# kernel 表（CI 口径）: python3 -m ttk kernel -d=false -b=release -i .../ttk_kernel_situ_glu_group_quant_st.csv ...
# geir 表:              python3 -m ttk geir -i .../ttk_geir_situ_glu_group_quant_st.csv ...
```
