# SwigluGroupQuant 算子

SwiGLU 激活 + 分组量化融合算子 (Ascend C Kernel 直调)。

## 功能

- 输入: x [b,s,d] BF16/FP16, ND
- 计算: SwiGLU(Swish(A)×B) → 分组量化 (per-group max → scale → Cast to fp8)
- 输出: y [b,s,d/2] fp8_e4m3fn, scale [b*s, d/(2*group_size)] float32, yOrigin [b,s,d/2] BF16 (可选)

## API 映射

当前因 CANN 9.1.0 DAV-3510 上 SwiGLU/Cast API 存在已知 Bug，采用 Manual SwiGLU + float32 全路径：

| Kernel 操作 | API 调用链 | 说明 |
|------------|-----------|------|
| Swish(A) | Muls(-1)→Exp→Adds(1)→Reciprocal→Mul | A × σ(A)：绕过 SwiGLU API Bug |
| SwiGLU | Mul(Swish(A), B) | Swish(A)×B |
| yOrigin 输出 | Adds(yo, ab, 0.0f) + Host 侧 bf16 转换 | Cast<float→bf16> Bug 规避 |
| | | |
| Abs | Abs<float>(yt, ab, cc) | |
| ReduceMax | ReduceMax<float, AR>(st, yt, ...) | dst≠src 保证正确 |
| Scale | Reciprocal(sc, st) → Muls(st, sc, dts) | sc = 1/maxAbs, st = dstTypeScale/maxAbs |
| AscendQuant | AscendQuant<fp8_e4m3fn_t, float, float, PER_GROUP> | fp8_e4m3fn 硬件编码 |

## DAV-3510 已知限制

| API | 问题 | 规避方案 |
|-----|------|---------|
| SwiGLU<float> / SwiGLU<half> | 输出垃圾值 (NaN/Inf) | Manual SwiGLU: 7×基础API |
| Cast<bf16→float> | 输出错误值 (3e+18) | Host 侧 BF16→F32 转换 |
| Cast<float→bf16> | 交替零值模式 | Host 侧 F32→BF16 截断 |
| Muls(dst==src) | 不生效 | 使用 dst≠src |
| __gm__ scalar in Muls | 不生效 | 复制到 local 变量 |

## 构建

```bash
cd build && cmake .. && make -j4
```

## 运行

```bash
# 生成测试数据
ASCEND_VISIBLE_DEVICES=3 python3 scripts/gen_data.py

# 运行 Kernel
ASCEND_VISIBLE_DEVICES=3 ./swiglu_group_quant
```

## 当前状态

| 阶段 | 状态 |
|------|------|
| 编译 | ✅ |
| yOrigin (bf16) | ✅ 验证通过 (Host 侧 float32→bf16 转换, 核内 Manual SwiGLU) |
| y (fp8) | ✅ 数值正确 (AscendQuant fp8_e4m3fn 硬件编码, 与 golden 差异仅 ±1 舍入) |
| scale (float32) | ✅ 精度验证通过 (avg rel diff 3.1e-8, max 2.3e-7) |
| PyTorch 接入 | ✅ 编译通过, 基础调用验证 |
| 性能 | 🔴 SCALAR-bound (DAV-3510 workaround 导致, 待 CANN 修复后回退 half 路径) |

详见 `docs/PLAN.md`。
