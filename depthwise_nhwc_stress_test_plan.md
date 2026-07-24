# Depthwise Conv2d_v2 NHWC 压测扩充计划

| 项目 | 内容 |
|------|------|
| 分支 | `feat/depthwise-nhwc` |
| 目标芯片 | ascend950 (A5 / arch35) |
| 文档日期 | 2026-07-23 |
| 前置状态 | 4 个基础 depthwise 用例已在 950 上 TTK kernel 模式全部 PASS |

---

## 一、当前覆盖盲区

现有 4 个 depthwise 用例参数单一:`batch=1, ci=16/32, hi=wi=16, kh=kw=3, stride=1, pad=1, dilation=1, bias=on`。

| 维度 | 未覆盖值 | 风险 |
|------|---------|------|
| dtype | bf16(NCHW+NHWC)、fp32 NCHW | bf16 走简化核但 0 覆盖 |
| kh×kw | 1×1, 5×5, 7×7, 非对称 1×3/3×1 | kernel 的 kh/kw 独立路径未验证 |
| Hi×Wi | 8×8, 32×32, 非对称 16×32, 7×7 | 尾行/虚拟宽度逻辑未验证 |
| ci/co | 8, 64, 128 | 多 group 迭代未验证 |
| pad | pad=0, 非对称 [1,0,1,0], [2,2,2,2] | padTopL1/padBottomL1 逻辑 |
| bias | bias=None | `enableBias_=false` 路径未验证 |
| batch | 2, 3 | batchCount 循环 + stride 未验证 |
| pad_mode | SAME, VALID | 非 SPECIFIC 路径 |
| stride | 2×2, 2×1, 1×2 | stride>1 的 Load3D 编码 |
| dilation | 2×2, 2×1 | dilation>1 的 dilatedKH 计算 |

---

## 二、golden.py 的 4 个 Bug(阻塞部分扩充)

| Bug | 文件:行 | 问题 | 影响 | 阻塞的扩充 |
|-----|---------|------|------|-----------|
| Bug1 | `golden.py:244` | NHWC stride 按 NCHW 顺序解析 `strides[2],[3]`,但 NHWC 应取 `[1],[2]` | NHWC + stride>1 golden 算错 | NHWC stride 扩充 |
| Bug2 | `golden.py:252` | NHWC dilation 同上 | NHWC + dilation>1 golden 算错 | NHWC dilation 扩充 |
| Bug3 | `golden.py:77` | bf16 用了 fp16 的溢出截断(±65504) | bf16 大值 golden 截断 | bf16 大值扩充(小值不受影响) |
| Bug4 | `golden.py:55` vs `input.py:22` | HF32 input.py 截断 vs golden.py 四舍五入不一致 | HF32 fp32 精度比对失败 | HF32 扩充 |

### 修复方案

| Bug | 修复方案 |
|-----|---------|
| Bug1 | 按 `input_format`/`data_format` 分支: NHWC 取 `strides[1],[2]`, NCHW 取 `strides[2],[3]` |
| Bug2 | 同 Bug1 |
| Bug3 | bf16 的 `need_overflow` 改为 `False` |
| Bug4 | golden.py 的 `simulate_hf32_precision` 改为与 input.py 一致的截断方式(无四舍五入) |

---

## 三、kernel 硬限制(不可超越)

| 参数 | 上限 | 原因 |
|------|------|------|
| stride | < 64 | Load3D 6-bit 编码 |
| dilation | < 256 | Load3D 8-bit 编码 |
| kh/kw | < 512 | Load3D 9-bit 编码 |
| pad | < 256 | uint8 编码 |
| dtype | fp16/bf16/fp32 | hifloat8/int8 会 fallback 到通用路径 |
| format | NCHW+NCHW 或 NHWC+HWCN | 其他组合 fallback |

---

## 四、执行计划

### 阶段 1:修复 golden.py 4 个 Bug

| 修复项 | 文件:行 | 改动 |
|--------|---------|------|
| Bug1: NHWC stride | `golden.py:242-250` | 按 `data_format` 分支解析 stride 位置 |
| Bug2: NHWC dilation | `golden.py:252-260` | 同上 |
| Bug3: bf16 溢出 | `golden.py:77` | bf16 的 `need_overflow` 改为 False |
| Bug4: HF32 一致性 | `golden.py:55-70` | 改为与 input.py 一致的截断(无四舍五入) |

### 阶段 2:扩充 TTK kernel CSV 用例(44 个)

#### P0 — 安全扩充(30 个,golden 正确)

| 分类 | 数量 | 具体用例 |
|------|------|---------|
| bf16 depthwise | 4 | NCHW/NHWC × ci=16/32,值范围 `(-1,1)` 避开 Bug3 |
| kh×kw 变化 | 6 | 1×1(pad=0)、5×5(pad=2)、1×3、3×1、3×5、1×7 |
| bias=None | 4 | fp16/fp32 × NCHW/NHWC,去掉 bias |
| batch>1 | 4 | batch=2/3 × NCHW/NHWC |
| Hi×Wi 变化 | 4 | 8×8、32×32、16×32(非对称)、7×7(小于 kernel) |
| ci/co 变化 | 3 | ci=8、ci=64、ci=128 |
| pad 非对称 | 3 | [1,0,1,0]、[0,1,0,1]、[2,2,2,2]+5×5 |
| pad_mode | 2 | SAME(非整除 shape)、VALID(=pad0) |

#### P1 — NCHW stride/dilation(5 个,golden 对 NCHW 正确)

| 分类 | 数量 | 具体用例 |
|------|------|---------|
| NCHW stride>1 | 3 | stride=2×2、2×1、1×2(strides=[1,1,sH,sW]) |
| NCHW dilation>1 | 2 | dilation=2×2、2×1(dilations=[1,1,dH,dW]) |

#### P2 — NHWC stride/dilation(5 个,依赖 Bug1/2 修复)

| 分类 | 数量 | 具体用例 |
|------|------|---------|
| NHWC stride>1 | 3 | stride=2×2、2×1、1×2(strides=[1,sH,sW,1]) |
| NHWC dilation>1 | 2 | dilation=2×2、2×1(dilations=[1,dH,dW,1]) |

#### P3 — HF32 fp32(4 个,依赖 Bug4 修复)

| 分类 | 数量 | 具体用例 |
|------|------|---------|
| HF32 fp32 | 4 | NCHW/NHWC × ci=16/32,enable_hf32=True |

### 阶段 3:本地验证

- `python3 -m ttk list -i <CSV>` 验证 CSV 格式正确(本机可做,不需 NPU)
- 确认 44 个新用例 + 9 个原有用例 = 53 个用例全部解析通过

### 阶段 4:950 服务器执行

```bash
# 全部 depthwise 用例
python3 -m ttk kernel -i <CSV> \
  -t <全部44个新用例名> \
  --plugin <assets> \
  -c -d false --single-log --dump-on-fail

# 或按 P0→P1→P2→P3 分批跑
```

### 阶段 5:git 提交

- golden.py 修复 + CSV 扩充一起提交

---

## 五、注意事项

1. **不触碰 UT** — 只扩充 TTK kernel CSV
2. **kernel 硬限制不超越** — stride<64, dilation<256, kh/kw<512, pad<256
3. **bf16 值范围** — 用 `(-1,1)` 避开 Bug3(修复后也安全)
4. **HF32** — Bug4 修复后,golden 和 input.py 使用相同的截断策略
5. **NHWC strides/dilations** — CSV 中用 `[1,sH,sW,1]` 格式(NHWC 原生顺序)

---

## 六、预期结果

| 阶段 | 用例数 | 预期 |
|------|--------|------|
| P0 | 30 | 全部 PASS(golden 正确,kernel 支持) |
| P1 | 5 | 全部 PASS(NCHW stride/dilation golden 正确) |
| P2 | 5 | 全部 PASS(Bug1/2 修复后 golden 正确) |
| P3 | 4 | 全部 PASS(Bug4 修复后 golden 一致) |
| **总计** | **44** | **全部 PASS** |

若有用例 FAIL,根据 `--dump-on-fail` 输出定位是 kernel bug 还是 golden bug。
