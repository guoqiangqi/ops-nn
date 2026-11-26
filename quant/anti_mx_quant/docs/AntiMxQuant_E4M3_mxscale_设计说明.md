# AntiMxQuant E4M3 mxscale（NVFP4）设计说明

## 1. 背景与目标

AntiMxQuant 是 DynamicMxQuant 的逆运算，原实现只覆盖 OCP MX 产物：mxscale 固定为
FLOAT8_E8M0、每 32 个元素一个 scale（block32）。DynamicMxQuant 的 NVFP4 路径
（`scale_alg=3`）输出 E2M1 数据与 FLOAT8_E4M3FN mxscale，每 16 个元素一个 scale
（block16），现有 AntiMxQuant 无法反量化该产物。

本次修改为 AntiMxQuant 增加 E4M3 mxscale 支持，使
`quant(x) -> y(E2M1) + mxscale(E4M3FN)` 可以被本算子还原为 FP16/BF16/FP32。
原有 E8M0/block32 路径的行为、接口和精度保持不变。

## 2. 能力边界

| 项目 | E8M0（原有） | E4M3FN（新增） |
| ---- | ------------ | -------------- |
| 量化块大小 | 32 | 16 |
| mxscale 解码 | `2^(sf-127)`（E8M0→BF16 硬件 Cast） | E4M3FN 浮点数值（fp8→fp32 Cast） |
| x dtype | E2M1 / E1M2 / E4M3FN / E5M2 | 仅 E2M1 |
| y dtype | FP16 / BF16 / FP32 | FP16 / BF16 / FP32 |
| 轴 | 仅尾轴 | 仅尾轴 |
| 非连续 x | FP8 自动转连续；FP4 拒绝 | FP4 拒绝（与原有约束一致） |

允许组合之外的 dtype 组合（例如 FP8 x + E4M3FN mxscale、E1M2 x + E4M3FN mxscale）
在 op_api、tiling、OpDef 三层均被拒绝，返回 161002/GRAPH_FAILED。

## 3. 接口与数据契约

E4M3 mxscale 沿用 DynamicMxQuant NVFP4 的形状契约：

```
axis_change = axis >= 0 ? axis : axis + rank(x)
blocks      = ceil(x.shape[axis] / 16)
mxscale.shape[axis_change] = ceil(blocks / 2)      # 块数向上偶对齐
mxscale.shape[-1]          = 2
rank(mxscale)              = rank(x) + 1
```

奇块行尾部补 0x00（E4M3FN 的 +0），读取端按 `ceil(blocks/2)*2` 字节读取，
尾部 pad 参与计算但对应输出被 CopyOut 丢弃，与量化侧布局闭环。

`op_host/config/*/anti_mx_quant_binary.json` 由 12 组扩展为 15 组：
新增 `E2M1 x + E4M3FN mxscale` 与 FP16/BF16/FP32 输出的 3 个 binary。

## 4. Host 设计

### 4.1 dtype 与属性

- `CheckDtype`：mxscale 白名单增加 `DT_FLOAT8_E4M3FN`；当 mxscale 为 E4M3FN 时
  强制 x 为 `DT_FLOAT4_E2M1`。
- `GetAttr`：根据 mxscale dtype 决定 `blockSize`（E8M0=32，E4M3=16）。
- `CheckShape`：mxscale 期望形状改用 `tilingParam.blockSize` 计算，其余校验不变。

### 4.2 tilingKey

`anti_mx_quant_struct.h` 的模板参数由 `axisMode(1 bit)` 扩展为
`axisMode + scaleMode(1 bit)`：

| axisMode | scaleMode | key | 语义 |
| -------- | --------- | --- | ---- |
| 0 | 0 | 0 | 尾轴 + E8M0/block32 |
| 0 | 1 | 2 | 尾轴 + E4M3/block16 |

`CalcTilingKey` 根据 mxscale dtype 生成 key；kernel 入口模板参数同步为
`<axisMode, scaleMode>`。TilingData 结构未增加字段，保持 13 个字段兼容。

### 4.3 UB 记账

`CalcBytesPerBlock` 按 blockSize 推导每 512 元素切片的 scale 字节数：

```
slotsPerSlice   = 512 / blockSize          // 16 或 32
scaleBytes      = slotsPerSlice            // scale 恒 1B/块
extraBytes      = slotsPerSlice * sizeof(computeType)
bytesPerBlock   = 2 * (inputBytes + outputBytes + scaleBytes) + extraBytes
maxUbBlockNum   = (ubBudget / bytesPerBlock) * slotsPerSlice
```

E4M3/block16 路径额外预留 `E4M3_UB_RESERVE = 16KB`：除队列本身外，TPipe /
vector-scope 记账需要余量，避免把 UB 用满后在真机上溢出。E8M0 路径预算公式
与结果保持不变。

## 5. Kernel 设计

### 5.1 编译期常量

`AntiMxQuantTailAxis<T, U, scaleMode>` 中：

```
isE4M3Scale    = (scaleMode == SCALE_MODE_E4M3)
blockSize      = 16 (E4M3) / 32 (E8M0)
blocksPerSlice = 512 / blockSize
```

`GetGmParams/GetUbParams/CopyIn/CopyOut/Compute` 中所有 block 数、scale 行宽、
512 切片块数均由上述常量替换硬编码的 32/16。

### 5.2 E4M3 scale 解码

E4M3 不是 2 的幂，不能用 E8M0→BF16 的硬件语义，改为 `fp8_e4m3fn_t -> float`：

1. 每次读取 256 字节 scale；
2. 用 `RegLayout::{ZERO,ONE,TWO,THREE}` 做 4 次 `fp8_e4m3fn_t -> float`；
3. 两级 `Interleave` 恢复元素序；
4. 再 `DeInterleave` 拆分两个 128 字节半区，得到 `[0..127]`、`[128..255]`
   连续顺序；
5. FP8 x 路径直接存 FP32；FP4 x 路径 `fp32 -> bf16`（ZERO/ONE + Add）后存
   BF16 scale buffer。

第 4 步是本次实现的关键：8→32 的四个 layout 输出会交错两个 128 字节半区，
缺少 DeInterleave 时 scale 行首会混入后半区或未初始化字节。

### 5.3 block16 数据计算

FP4 数据仍按 512 元素（256 字节）一次解包，`DIST_UNPACK4_B8` 每次得到 128 个值
= 8 个 block16。scale 广播使用 4 次 `DIST_E2B_B16`：

```
scaleReg0 -> 元素 0..127   (block 0..7)
scaleReg1 -> 元素 128..255 (block 8..15)
scaleReg2 -> 元素 256..383 (block 16..23)
scaleReg3 -> 元素 384..511 (block 24..31)
```

每个 scale 被复制 16 份，恰好对应 16 元素块；与 E8M0/block32 需要
`Interleave` 把 16 份扩成 32 份不同，block16 路径直接乘即可。

### 5.4 列尾块与行对齐

FP4 的 `DataCopyPad` 会把每行打包字节数向上补到 32B，因此多行共用 UB 时，
"UB 行距"不一定等于 "block 对齐行距"。E4M3 路径处理：

- 正常列块：`ubFactorColNormalBlockNum` 向上对齐到 4 的倍数（64 元素），
  保证行距 = 64*m 元素、行字节数 32B 对齐，多行可连续处理；
- 最后一个列尾块：逐行执行 CopyIn/Compute/CopyOut，避免行错位；单行时
  补零区域只影响被丢弃的尾部输出。

### 5.5 原有 E8M0 路径

E8M0 的 Process、CopyIn/CopyOut、scale 解码和 FP8 数据路径保持原逻辑，
仅将 `BLOCK_SIZE/16` 等硬编码替换为按 scaleMode 推导的常量。
`scaleMode=0` 时生成与修改前一致的 tilingKey 0 与计算行为。

## 6. 精度分析

- E2M1 有效位数 ≤2 bit，E4M3FN 有效位数 ≤4 bit，乘积 ≤6 bit，BF16 有 8 bit
  有效位，因此 `FP4 × E4M3 scale` 在 BF16 中可精确表示；
- FP32 输出是对 BF16 精确乘积的精确拓宽，不引入额外舍入；
- FP16 输出沿用原有 `CAST_RINT + SAT`；
- 全 0 块（scale=0）与 NaN scale（0x7F）的传播路径与 E8M0 路径一致。

## 7. 测试与验证

已在本机完成：

| 项目 | 结果 |
| ---- | ---- |
| Kernel UT（CPU 仿真，逐比特） | 7/7 通过：FP8/E8M0 回归 + NVFP4 FP32/BF16、列尾、行切分 |
| Host UT（tiling + infershape） | 26/26 通过，含 E4M3 组合、错误组合、block16 形状用例 |
| Op API UT | 20/20 通过，含 E4M3 scale 成功/失败用例 |
| AICore binary 编译 | 15/15 成功，含 3 个 `e2m1nvfp4to*` |

未执行真实 TTK / 上板用例；当前结论是编译与 CPU 仿真通过。

## 8. 风险与后续

1. **上板验证缺失**：尚未在真实 950 设备上执行 TTK 精度/覆盖用例，需后续补齐
   随机形状、奇数块、尾块、NaN/零 scale 等场景。
2. **UB 余量**：E4M3 路径新增 16KB 预留，会略微降低最大 UB 分块数；如后续
   需要提升吞吐，应在真机确认 TPipe 实际开销后收紧。
3. **组合限制**：E4M3 mxscale 仅支持 E2M1，不覆盖“E4M3 scale + FP8 x”等非
   NVFP4 组合；若后续出现新产物格式，需要扩展 dtype 矩阵与 kernel 广播路径。
4. **多行正常块的假设**：E4M3 正常列块要求 64 元素对齐，尾块逐行处理；修改
   tiling 分块策略时需保持该不变量。
