# Conv3DBackpropInputV2 1D W-tile dense FullK B1 跳零设计

## 1. 目标与落点

目标是在既有 1D W-tile 模板中支持大通道 dense+bias 场景，并在 B1 被完整覆盖时
跳过清零开销。实现位于以下共享文件：

- `op_host/op_tiling/arch35/conv3d_backprop_input_v2_1d_w_tile_tiling.{h,cpp}`
- `op_kernel/arch35/conv3d_backprop_input_v2/conv3d_dx_1d_w_tile.h`

`Conv3DTransposeV2OneDimWTileTiling` 只负责像 SmallKernel、FullLoad 等模板一样继承并注册
共享实现，不复制 kernel。

## 2. 准入与回退

新增 dense FullK 子分支要求：

- BF16 输入、filter、输出，FP32 bias；
- NCDHW 输入/输出/filter；
- `group=1`，一维几何 `D=H=Kd=Kh=1`；
- `dilationW=1`，六方向 pad 为 0；
- `Wi=(Wo-1)*strideW+Wk`；
- `FullK=Align16(Cout)*Wk <= 4095`；
- L1、L0A、L0B、双 L0C 和 BT 均满足容量与字段约束。

任一条件不满足时返回原模板链。既有 group/no-bias W-tile 准入和执行逻辑保持不变。

## 3. Tiling

### 3.1 切分维度

- K：`Align16(Cout)*Wk` 全载，不切 K；
- N：按 `baseN` 切 Cin；
- W：按 `wL1Tile` 切输出宽度，tile 间只重复读取 halo；
- work owner：`(batch, N tile, W tile)`，输出区间互不重叠；
- 核数：`min(workItems, cubeCoreNum)`。

### 3.2 资源模型

候选必须同时满足：

```text
A1 bank = (wL1Tile + Wk - 1) * Align16(Cout) * sizeof(BF16)
B1      = FullK * baseN * sizeof(BF16)
L0A     = baseM * FullK * sizeof(BF16)
L0B     = FullK * baseN * sizeof(BF16)
L0C     = 2 * baseM * baseN * sizeof(FP32)
bias C1 = Align64(baseN * sizeof(FP32))
```

搜索按波次数、核间尾块、inner-M 次数、重复搬运量、A1 bank 数和 tile 体积依次择优。
任务超过一波且 L1 足够时使用双 A1，否则使用单 A1。

### 3.3 ABI 与 key

继续使用既有 1D W-tile key `0x0B000002` 和公共 tiling data，不增加 ABI。
`isBiasFullLoad=1`、FullK/baseN、双 L0C 等既有字段共同标识 dense 子分支。

## 4. Kernel 数据流

1. 按 `(batch,Ntile,Wtile)` 解码 work，计算有效 W、N 和 halo。
2. A1 先清零，再用 Dn2Nz 将插零后的 out_backprop 有效列搬入 A1。
3. filter 当前 N tile 通过 Dn2Nz 搬入 B1，保持完整 `[Cout,Wk]` K 维。
4. 仅 N/Cout 尾块清零 B1；完整覆盖块直接跳过 `ZeroL1Tensor(b1)`。
5. B1→B2 时反转 Wk；B2 和 biasBT 在 inner-M 循环外只装载一次。
6. 四操作数 `Mmad` 用 biasBT 初始化 C0；FullK 一次完成，不使用 split-K/workspace。
7. 两个 C0 bank 交替 MMAD/Fixpipe，结果按 NCDHW 连续写回。
8. A1/B1、L0A/B2、双 C0 使用独立事件闭环，并在 kernel 末尾 drain。

## 5. 验收

- 48/48 冻结功能、精度和 OOB 通过；
- 全量几何平均加速比 3.268x；
- dense FullK 12 例几何平均 15.863x；
- host 编译通过，high-performance kernel 40/40 通过；
- 严格同步扫描 1 file / 0 findings。

详细逐例数据见 `../REPORT.md` 和 `../full48/comparison.csv`。
