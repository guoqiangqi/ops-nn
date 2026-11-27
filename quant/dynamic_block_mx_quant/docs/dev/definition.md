# DynamicBlockMxQuant 定义（增量：alg=1 / FP32 / alg=2 精度）

## 1. 语义（不变部分）

x: [B, M, N] 或 [M, N]，fp16 / bf16 / **fp32**（本次新增）。
以 32×32 二维块为基本块（不足补 0）。每块求 `amax = max|x|`，得到 `scale = 2^E`（E8M0 编码为 `E+127`），
并输出：

- `scale1[..., ceil(N/64), 2]`：块 scale 沿 -1 轴按 32 广播后，两人一组交织
- `scale2[..., ceil(M/64), N, 2]`：块 scale 沿 -2 轴按 32 广播后，两行一组交织
- `y`: `y = round_mode(x * 2^-E)` 转 `dst_type`

两个 scale 输出的数值相同（同一个 32×32 块的 scale），只是布局不同（现有实现如此，本次不改）。

## 2. 三种 scale 算法

记 `e = floor(log2(amax))`（amax 的无偏指数），`d = E + 127` 为 E8M0 字节。

### alg=0（OCP，已有）
```
E = e - emax,  emax = {e2m1:2, e1m2:0, e4m3:8, e5m2:15}
d = clamp(E + 127, 0, 255)，amax=0 → d=0，amax=inf/nan → d=255
```
只依赖指数，与尾数无关。

### alg=1（cuBLAS ceil，新增，仅 FP8）
```
S = amax * (1 / Amax(DType)),  Amax = {e4m3fn:448, e5m2:57344}
exp = biased_exp(S), man = mantissa(S)
cond = (exp>0 && exp<254 && man>0) || (exp==0 && man>0x400000)
d = min(exp + cond, 255)；amax==0 → d=0
```
与 DynamicMxQuant 的 `ComputeScaleCeilAlg` 逐位一致（含 S 为 fp32 非正规数时 `man>0.5` 才进位的规则）。
`448 = 1.75*2^8`，`57344 = 1.75*2^15`，故该算法等价于"真 ceil"，与 golden 的除法口径一致（避免乘 1/448 的 1ulp 边界差）。

### alg=2（Dynamic Dtype Range，仅 e2m1；本次改精度）
```
S = amax * (1/dstTypeMax)，dstTypeMax ∈ {0(=6), 6, 7}
d = exp + cond  （cond 规则同 alg1）
```
- **BF16 输入**：保持现有 bf16 位域快路（abs bf16 bits - 0x00c1 / 0x00e1 后取指数域），结果与"amax/6、amax/7 ceil"等价，逐位不变。
- **FP16 / FP32 输入**：amax 以 fp32 精度求得，`S = amax * invDstTypeMax`（fp32），再按 fp32 的 exp/man 做 ceil —— 对齐 DynamicMxQuant 非尾轴模板 `MODE_THREE`（`calcType = half→float / bf16→bf16 / float→float`）。
  - FP16 的二进制定点值在 fp32 中精确可表示，因此这是纯精度提升；**FP16+alg2 的结果会变**（预期内），BF16 不变。

## 3. 1/scale 表示（不变）

所有 dtype 统一以 bf16 指数域 uint16 存储 `2^-E`：`bits = (254 - d) << 7`。
- `d == 255`（amax inf/nan）→ recip = `0x7f81`（nan）
- `d == 0`（amax == 0）→ recip = 0
- `d == 254` → 现有特殊值 `0x0040`（沿用，保证 fp16/bf16 老路径逐位不变）

y 的计算阶段按 dtype 分：
- bf16：bf16 域乘（不变）
- fp16 / fp32：cast 到 fp32 乘（fp16 已是这样；fp32 新增原生路）

## 4. dtype × 算法矩阵（对齐 DynamicMxQuant）

| x | alg0 | alg1 | alg2 |
|---|---|---|---|
| fp16 / bf16 / fp32 | e2m1 / e1m2 / e4m3fn / e5m2 | e4m3fn / e5m2 | e2m1 |

其他组合在 tiling 报错。DynamicMxQuant 的 "fp32 时 blocksize=32 / 量化轴≥32" 属其 1D 切片实现约束，本算子（32×32 块 + 补零）不采用。

## 5. 边界场景

| 场景 | 期望 |
|---|---|
| 块内全 0 | scale=0（E8M0 byte 0），y=0 |
| 块内含 inf/nan | scale=0xff（E8M0 nan），y 按 cast 饱和/nan |
| 块内极小（fp32 非正规 amax） | alg0 钳到 d=0；alg1/alg2 因 S 非正规，d ∈ {0,1} |
| M 或 N 非 32 倍数 | 补 0 后仍按整块计算；y/scale 输出按原始 shape |
| N 为奇数（FP8） | 允许，列方向尾块 `Duplicate` 补 0（现有逻辑） |
| N 为奇数（FP4） | tiling 报错（现有约束） |

## 6. CPU 参考伪代码

```python
def block_scale(block, dst_type, alg, dst_type_max):
    amax = abs(block).max()
    if alg == 0:
        E = floor(log2(amax)) - emax(dst_type) if amax > 0 else -127
    else:
        S = float32(amax) * float32(1.0 / (dst_type_max or 448 or 57344 ...))   # by alg/dtype
        e, m = exp_bits(S), man_bits(S)
        cond = (0 < e < 254 and m > 0) or (e == 0 and m > 2**22)
        E = (e + cond) - 127
        if amax == 0: d = 0
    return 2.0 ** E

def quant(x, dst_type, round_mode, scale):
    return cast(round_mode, x / scale, dst_type)
```

golden 侧：alg=2 时 **bf16 输入**用现有 bf16 位域规则（等价于除法 ceil），**fp16/fp32** 走 fp32 除法口径；alg=1 走 fp32 除法口径。
