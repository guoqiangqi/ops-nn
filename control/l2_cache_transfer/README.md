# L2CacheTransfer

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT系列产品</term>   |    √    |
|  <term>Atlas A3系列产品</term>  |     ×    |
|  <term>Atlas A2系列产品</term>     |     ×    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>    |     ×    |
|  <term>Atlas训练系列产品</term>    |     ×    |

## 功能说明

- 接口功能：面向一批 GM（Global Memory）地址执行 L2 cache 数据搬运的副作用型算子。逐条目处理 `addr`/`len` 张量，
  根据 `action` 属性在 GM 与 L2 之间搬运数据，并设置对应的 L2 cache hint。该算子无输出张量。

- 计算逻辑：

  对于第 `i` 个条目，实际搬运长度按 uint64 元素个数计：

  $$
  curLen_i = \min(len_i,\ max)
  $$

   1. `action == 0`（常驻）：从 GM 地址 `addr[i]` 读取 `curLen_i` 个 uint64 元素，L2 cache hint 置为
      `PERSISTENT`，数据经 MTE 搬入 UB 时驻留 L2。

   2. `action == 1`（解除常驻）：**同样是从 GM 地址 `addr[i]` 读取** `curLen_i` 个元素，但 L2 cache hint
      置为 `LAST`（最后一次访问，之后可淘汰），读入的数据丢弃。

      ★ 这里不是「把 UB 写回 GM」。前置与后置是两次独立的 kernel launch，UB 是 per-AI-Core
      片上 SRAM、跨 launch 不保留，中间的业务算子会把它覆写掉；写回将把业务算子的 UB 残留
      覆盖进目标缓冲，且因为地址和长度都合法而**不报错**，属于静默数据破坏。解除常驻只需要
      把 `LAST` hint 送达 L2，一次读即可做到，无需修改 GM。


  当 `curLen_i <= 0` 时该条目跳过。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
|--------|--------------|------|---------|---------|
| addr | 输入 | 每个元素为一个待搬运数据所在的 GM 地址。 | UINT64 | ND |
| len | 输入 | 每个元素为对应地址待搬运的 uint64 元素个数，元素个数须与 addr 一致。 | UINT64 | ND |
| action | 属性 | 0：常驻（读 GM，hint=PERSISTENT）；1：解除常驻（同样读 GM，hint=LAST）。两个方向都是读，均不修改 GM。 | INT | - |
| max | 属性 | 单条目搬运长度上限，`len[i] > max` 时截断为 max。 | INT | - |

## 约束说明

- `addr` 与 `len` 的元素个数（shape size）必须一致，否则 tiling 阶段报错。
- `action` 取值必须为 0 或 1。
- `addr` 中保存的是设备侧原始 GM 地址，调用方须保证其有效且按 uint64 对齐。
- 单条目搬运长度受 `max` 及 UB 容量约束，超出 UB 的部分在 kernel 内按 UB 分块循环搬运。

## 调用说明

| 调用方式 | 说明 |
|--------------|----------------------------------------------------------------|
| GE图模式 | 通过 GE IR 接口在图中调用 L2CacheTransfer 算子。 |
