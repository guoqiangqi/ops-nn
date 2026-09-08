# MaxPool3dGrad NDHWC 大 Kernel——ST 用例与 Tiling 对照手册

> 用途：供其他 AI / 评审者构造用例、解读 tiling dump。与《max_pool3d_grad_ndhwc_big_kernel_review.md》配套。
> 算子：`max_pool3d_grad`（ops-nn/pooling/max_pool3d_grad），大 kernel 模板 Tiling Key = **513**（0x201）。

## 1. 走大 kernel 的判定条件（按序检查，全过才选 513）

设输入 x 形状 (N, D, H, W, C)（NDHWC），ksize=(kd,kh,kw)，strides=(sd,sh,sw)：

| # | 条件 | 不满足时 |
|---|---|---|
| 1 | data_format = NDHWC | 其他模板 |
| 2 | dilation == 1 | SIMT |
| 3 | N·C·D·H·W ≤ 2³¹−1 | SIMT |
| 4 | C ≤ 128（= vRegSize/2）**且** kv = kd·kh·kw ≥ 128 | SIMT |
| 5 | kv < 4096 | SIMT |
| 6 | overlap：至少一轴 ksize > stride | SIMT（phase-1 仅支持 overlap） |
| 7 | UB 装得下整输入 fp32 累加区 | SIMT |

**条件 7 经验公式（最快判别）**：`D·H·W·CeilAlign(C, 16/8) ≤ ~24000`（即 outputBufferSize ≈ 该值×4 ≤ ~95KB）。
反例：16³·32 → 512KB ✗；6³·32 = 216·32 ✓。**注意输出 y 形状与该约束无关，约束只看输入空间体积。**

快速形状参考：6³/8³ × C≤32 ✓；12³ × C≥32 ✗；16³ 全部 ✗。

## 2. 推荐 ST 用例（CSV 格式，可直接粘贴）

覆盖点：基础 / 多核 / 非对齐 C / pad>0 / stride>1 / fp32 / SAME。

```csv
testcase_name,op_name,stc_input_dtypes,other_compilation_params,stc_inputs,output_dtypes,stc_outputs,stc_input_formats,output_formats,dyn_inputs,dyn_input_dtypes,dyn_outputs,dyn_input_formats,input_data_ranges,precision_tolerances,absolute_precision
max_pool3d_grad_big_n1_c32,max_pool3d_grad,"('float16', 'float16', 'float16')","{'ksize': [1, 6, 6, 6, 1], 'strides': [1, 1, 1, 1, 1], 'padding': 'VALID', 'pads': [0, 0, 0, 0, 0, 0], 'data_format': 'NDHWC'}","((1, 6, 6, 6, 32), (1, 1, 1, 1, 32), (1, 1, 1, 1, 32))","('float16',)","((1, 6, 6, 6, 32),)","('NDHWC', 'NDHWC', 'NDHWC')","('NDHWC',)","((-1, -1, -1, -1, -1), (-1, -1, -1, -1, -1), (-1, -1, -1, -1, -1))","('float16', 'float16', 'float16')","((-1, -1, -1, -1, -1),)","('NDHWC', 'NDHWC', 'NDHWC')","((-1, 1), (-1, 1), (-1, 1))","((0.001, 0.001),)",1.00E-08
max_pool3d_grad_big_n8_c32,max_pool3d_grad,"('float16', 'float16', 'float16')","{'ksize': [1, 6, 6, 6, 1], 'strides': [1, 1, 1, 1, 1], 'padding': 'VALID', 'pads': [0, 0, 0, 0, 0, 0], 'data_format': 'NDHWC'}","((8, 6, 6, 6, 32), (8, 1, 1, 1, 32), (8, 1, 1, 1, 32))","('float16',)","((8, 6, 6, 6, 32),)","('NDHWC', 'NDHWC', 'NDHWC')","('NDHWC',)","((-1, -1, -1, -1, -1), (-1, -1, -1, -1, -1), (-1, -1, -1, -1, -1))","('float16', 'float16', 'float16')","((-1, -1, -1, -1, -1),)","('NDHWC', 'NDHWC', 'NDHWC')","((-1, 1), (-1, 1), (-1, 1))","((0.001, 0.001),)",1.00E-08
max_pool3d_grad_big_c40_unaligned,max_pool3d_grad,"('float16', 'float16', 'float16')","{'ksize': [1, 6, 6, 6, 1], 'strides': [1, 1, 1, 1, 1], 'padding': 'VALID', 'pads': [0, 0, 0, 0, 0, 0], 'data_format': 'NDHWC'}","((1, 6, 6, 6, 40), (1, 1, 1, 1, 40), (1, 1, 1, 1, 40))","('float16',)","((1, 6, 6, 6, 40),)","('NDHWC', 'NDHWC', 'NDHWC')","('NDHWC',)","((-1, -1, -1, -1, -1), (-1, -1, -1, -1, -1), (-1, -1, -1, -1, -1))","('float16', 'float16', 'float16')","((-1, -1, -1, -1, -1),)","('NDHWC', 'NDHWC', 'NDHWC')","((-1, 1), (-1, 1), (-1, 1))","((0.001, 0.001),)",1.00E-08
max_pool3d_grad_big_c33_pad,max_pool3d_grad,"('float16', 'float16', 'float16')","{'ksize': [1, 6, 6, 6, 1], 'strides': [1, 5, 5, 5, 1], 'padding': 'CALCULATED', 'pads': [1, 1, 1, 1, 1, 1], 'data_format': 'NDHWC'}","((1, 6, 6, 6, 33), (1, 1, 1, 1, 33), (1, 1, 1, 1, 33))","('float16',)","((1, 6, 6, 6, 33),)","('NDHWC', 'NDHWC', 'NDHWC')","('NDHWC',)","((-1, -1, -1, -1, -1), (-1, -1, -1, -1, -1), (-1, -1, -1, -1, -1))","('float16', 'float16', 'float16')","((-1, -1, -1, -1, -1),)","('NDHWC', 'NDHWC', 'NDHWC')","((-1, 1), (-1, 1), (-1, 1))","((0.001, 0.001),)",1.00E-08
max_pool3d_grad_big_stride2,max_pool3d_grad,"('float16', 'float16', 'float16')","{'ksize': [1, 6, 6, 6, 1], 'strides': [1, 2, 2, 2, 1], 'padding': 'VALID', 'pads': [0, 0, 0, 0, 0, 0], 'data_format': 'NDHWC'}","((1, 8, 8, 8, 16), (1, 2, 2, 2, 16), (1, 2, 2, 2, 16))","('float16',)","((1, 8, 8, 8, 16),)","('NDHWC', 'NDHWC', 'NDHWC')","('NDHWC',)","((-1, -1, -1, -1, -1), (-1, -1, -1, -1, -1), (-1, -1, -1, -1, -1))","('float16', 'float16', 'float16')","((-1, -1, -1, -1, -1),)","('NDHWC', 'NDHWC', 'NDHWC')","((-1, 1), (-1, 1), (-1, 1))","((0.001, 0.001),)",1.00E-08
max_pool3d_grad_big_fp32,max_pool3d_grad,"('float32', 'float32', 'float32')","{'ksize': [1, 6, 6, 6, 1], 'strides': [1, 1, 1, 1, 1], 'padding': 'VALID', 'pads': [0, 0, 0, 0, 0, 0], 'data_format': 'NDHWC'}","((1, 6, 6, 6, 16), (1, 1, 1, 1, 16), (1, 1, 1, 1, 16))","('float32',)","((1, 6, 6, 6, 16),)","('NDHWC', 'NDHWC', 'NDHWC')","('NDHWC',)","((-1, -1, -1, -1, -1), (-1, -1, -1, -1, -1), (-1, -1, -1, -1, -1))","('float32', 'float32', 'float32')","((-1, -1, -1, -1, -1),)","('NDHWC', 'NDHWC', 'NDHWC')","((-1, 1), (-1, 1), (-1, 1))","((0.0001, 0.0001),)",1.00E-08
max_pool3d_grad_big_same,max_pool3d_grad,"('float16', 'float16', 'float16')","{'ksize': [1, 6, 6, 6, 1], 'strides': [1, 1, 1, 1, 1], 'padding': 'SAME', 'pads': [0, 0, 0, 0, 0, 0], 'data_format': 'NDHWC'}","((1, 6, 6, 6, 32), (1, 6, 6, 6, 32), (1, 6, 6, 6, 32))","('float16',)","((1, 6, 6, 6, 32),)","('NDHWC', 'NDHWC', 'NDHWC')","('NDHWC',)","((-1, -1, -1, -1, -1), (-1, -1, -1, -1, -1), (-1, -1, -1, -1, -1))","('float16', 'float16', 'float16')","((-1, -1, -1, -1, -1),)","('NDHWC', 'NDHWC', 'NDHWC')","((-1, 1), (-1, 1), (-1, 1))","((0.001, 0.001),)",1.00E-08
```

各用例覆盖点与门控核验：

| 用例 | 覆盖点 | 关键核验 |
|---|---|---|
| big_n1_c32 | 基础单核 | kv=216 ✓ overlap ✓ outBuf=216·32·4=27KB ✓ |
| big_n8_c32 | 多核块调度（8 核各 1 个 N） | 每 tile 预算同上 ✓ |
| big_c40_unaligned | **C 非 32 对齐**（cAligned=48）——CopyIn/Compute 槽位一致性与 P0-9 回归 | outBuf=216·48·4≈41KB ✓ |
| big_c33_pad | **非对齐 C + pad>0 + stride>1**——P1-3/PStart/PEnd 回归 | out = floor((6+2−6)/5)+1=1 ✓ |
| big_stride2 | **stride>1**（s=2，窗口覆盖公式） | out=floor((8−6)/2)+1=2 ✓ outBuf=32KB ✓ |
| big_fp32 | fp32 全链路（无 cast 收尾路径） | ✓ |
| big_same | SAME pad（框架计算 pads） | ✓ |

预期：以上用例 Tiling Key 全部 = **513**，BlockDim = N（big_n8_c32 为 8）。若得到 769 说明被某条门控拒绝，对照第 1 节定位。

## 3. TilingData 字段对照表（权威版，与源码 `pool3d_grad_struct_common.h` 一致，共 50 个 int64）

序列化按结构体声明序，小端 int64。**ST 日志的 "Parsed Tuple" 以 int32 对展示（每个 int64 拆成 low,high 两项，high 恒 0）。**

### 3.1 命名陷阱（先读这个）

- **`*Argmax` 字段 = 池化输出空间**（= grads / orig_y 的形状）——argmax 张量和 grads 长这样
- **`*Output` 字段 = 输入空间**（= orig_x 和本算子输出 y/grad_input 的形状）——"Output" 指反向算子的输出
- 两者正好与直觉相反，读 dump 时务必先换算

### 3.2 字段表

| # | 字段 | 含义 | 大 kernel 路径典型值 |
|---|---|---|---|
| 1-3 | dArgmax / hArgmax / wArgmax | 池化输出 D/H/W（grads 形状） | y 的 D/H/W |
| 4-6 | dOutput / hOutput / wOutput | 输入 D/H/W（x 与 y 输出形状） | x 的 D/H/W |
| 7-9 | dKernel / hKernel / wKernel | ksize 三维 | attr |
| 10-12 | dStride / hStride / wStride | strides 三维 | attr |
| 13-15 | padD / padH / padW | 前侧 pad | attr（SAME 时框架计算） |
| 16-18 | dilationD / dilationH / dilationW | 膨胀率 | 恒 1（门控保证） |
| 19-21 | highAxisInner / Tail / Outer | **N 维切分**（inner=每 tile N 数） | 1 / 1 / N |
| 22-24 | dOutputInner / Tail / Outer | y 空间 D 切分 | dX / dX / 1（整 D 归核） |
| 25-27 | hOutputInner / Tail / Outer | y 空间 H 切分 | hX / hX / 1 |
| 28-30 | wOutputInner / Tail / Outer | y 空间 W 切分 | wX / wX / 1 |
| 31-33 | normalCoreProcessNum / tailCoreProcessNum / usedCoreNum | 块调度：每核 normal 个 N，末核 tail 个；Σ覆盖 = N | CeilDiv(N,40) 等；BlockDim = usedCoreNum |
| 34 | inputBufferSize | 前向单窗口 UB 暂存字节数 = kv·cAligned·sizeof(T) | |
| 35 | outputBufferSize | fp32 y tile = N_inner·dX·hX·wX·cAligned·4 | **UB 门控的约束项** |
| 36 | gradBufferSize | grads tile = N_inner·dGrad·hGrad·wGrad·cAligned·sizeof(T) | |
| 37 | argmaxBufferSize | N_inner·dGrad·hGrad·wGrad·C·indexBytes（每窗口 C 个 int32） | |
| 38-40 | dProBatchSize / hProBatchSize / wProBatchSize | NCDHW 遗留，大 kernel 不使用 | 通常 2 |
| 41-43 | padDBack / padHBack / padWBack | 后侧 pad | attr |
| 44 | isBigKernel（base 内） | 遗留字段 | — |
| 45 | totalBufferSize | 遗留字段 | — |
| 46 | cDim | C | attr |
| 47-49 | cOutputInner / Tail / Outer | C 切分 | cX / cX / 1 |
| 50 | isBigKernel（ext） | kernel 侧读取的判别位 | **1** |

其中 `cAligned = CeilAlign(cOutputInner, maxDataNumInOneBlock)`（fp16=16 元素、fp32=8 元素的 32B 块）。

### 3.3 实测解码示例（max_pool3d_grad_1：x=(4,8,8,8,16), k=8, s=7, key=513）

```
dArgmax=1,1,1          ← 池化输出 (1,1,1) ✓
dOutput=8,8,8          ← 输入 (8,8,8) ✓
kernel=8,8,8  stride=7,7,7  pad=0,0,0  dilation=1,1,1
highAxis=1,1,4         ← N=4，每核 1 个 N ✓
dOutInner/Tail/Outer = 8,8,1；h、w 同
normal=1, tail=1, used=4   ← BlockDim=4 ✓
inBuf=16384(=512·16·2)  outBuf=32768(=512·16·4)  gradBuf=32  argmaxBuf=64(=1·16·4)
dPro/hPro/wPro=2,2,2  padBack=0,0,0
cDim=16, cOutInner/Tail/Outer=16,16,1, isBigKernel=1
```

## 4. 已知坑（给复核 AI）

1. **Parsed Tuple 可能多于 50 个值**：实测出现过 55 个值——安装包（`~/Ascend97/cann-9.2.0/opp/built-in/...`）内编译用的 struct 头与仓库源码存在字段差异（观察到 pad 之后多 3 个 0、highAxis 前多 1 个值、padBack 区多 1 个 0）。解读时**从尾部锚定**（cDim/cOutputInner/Tail/Outer/isBigKernel 五项特征明显），或核对安装包内的头文件。建议：同步 `pool_grad_common` 头文件到安装包后重编译，消除差异。
2. **门控拒绝链**：513 被拒后依次尝试 small 模板（NDHWC small 恒拒）→ SIMT（key=769）。769 ≠ 异常，是 SIMT NDHWC 的正常回落。
3. SIMT NDHWC 的 key = `GET_TPL_TILING_KEY(TPL_INT32, 1, 1, 0, 0)` = **769**；NCDHW small = 1/1025；SIMT NCDHW = 257。
4. golden 的 argmax 平局语义为**首次出现**；kernel 侧当前实现同为首次出现（全 `-inf` 窗口取窗口原点）。
