# ProdVirialSeA

## 贡献说明

| 贡献者      | 贡献算子 | 贡献时间   | 贡献内容     |
|----------|------|------------|----------|
| CANN-BOT SIMT | prod_virial_se_a | 2026/07/11 | 新增prod_virial_se_a算子 |

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                     |     √    |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>    |    ×     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>    |    ×     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×     |
| <term>Atlas 推理系列产品</term>                               |    ×     |
| <term>Atlas 训练系列产品</term>                               |    ×     |

## 功能说明

- 算子功能：计算 DeepPot-SE-A 模型的维里张量（Virial Tensor）和原子维里张量（Atomic Virial Tensor）。通过神经网络导数（net_deriv）、环境导数（in_deriv）和邻居相对坐标（rij）的三元乘积累加，得到系统的应力张量。

- 计算公式：

$$
virial[dd0 \times 3 + dd1] = \sum_{ii, jj, aa} net\_deriv[ii \times ndescrpt + aa] \times rij[ii \times nnei \times 3 + jj \times 3 + dd1] \times in\_deriv[ii \times ndescrpt \times 3 + aa \times 3 + dd0]
$$

$$
atom\_virial[j\_idx \times 9 + dd0 \times 3 + dd1] = \text{同上，按 } j\_idx \text{ 分组累加}
$$

其中 $ndescrpt = 4 \times nnei$，$nnei = n\_a\_sel + n\_r\_sel$。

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
      <td>net_deriv</td>
      <td>输入</td>
      <td>网络输出对描述符的偏导数，shape=(nframes, nloc*nnei*4)。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>in_deriv</td>
      <td>输入</td>
      <td>描述符对原子坐标的偏导数，shape=(nframes, nloc*nnei*4*3)。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>rij</td>
      <td>输入</td>
      <td>邻居相对坐标向量，shape=(nframes, nloc*nnei*3)。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>nlist</td>
      <td>输入</td>
      <td>邻居列表索引，shape=(nframes, nloc*nnei)，负值表示无效邻居。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>natoms</td>
      <td>输入</td>
      <td>原子数信息 [nloc, nall, ntypes, ...]，size >= 3。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>virial</td>
      <td>输出</td>
      <td>维里张量（3x3 展平），shape=(nframes, 9)。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>atom_virial</td>
      <td>输出</td>
      <td>原子维里张量（每个原子 3x3 展平），shape=(nframes, nall*9)。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>n_a_sel</td>
      <td>属性</td>
      <td>SE-A 选择的邻居数，必须 >= 0。</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>n_r_sel</td>
      <td>属性</td>
      <td>SE-R 选择的邻居数，必须 >= 0 且 n_a_sel + n_r_sel > 0。</td>
      <td>INT</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

- 仅支持 float32 数据类型（net_deriv, in_deriv, rij, virial, atom_virial）和 int32 数据类型（nlist, natoms）。
- 输入 net_deriv, in_deriv, rij, nlist 必须为 2D 张量，natoms 必须为 1D 张量且 size >= 3。
- n_a_sel >= 0 且 n_r_sel >= 0 且 n_a_sel + n_r_sel > 0。
- nlist 中的负值表示无效邻居，跳过不参与计算。
- 累加使用原子操作（atomic_add），结果为非确定性，与竞品 GPU/CPU 实现一致。
- 兼容 DeepMD-kit 框架的 ProdVirialSeA 算子。

## 调用说明

<table><thead>
  <tr>
    <th>调用方式</th>
    <th>调用样例</th>
    <th>说明</th>
  </tr></thead>
<tbody>
  <tr>
    <td>图模式调用</td>
    <td><a href="./examples/test_geir_prod_virial_se_a.cpp">test_geir_prod_virial_se_a</a></td>
    <td>参见<a href="../../docs/zh/invocation/quick_op_invocation.md">算子调用</a>完成算子编译和验证。</td>
  </tr>
</tbody>
</table>
