import sys, numpy
sys.path.insert(0, '.')
import golden

def run(dtype, amax, dst, alg, dtmax=0.0, rows=64, cols=64):
    x = numpy.full((rows, cols), amax, dtype=dtype)
    y, s1, s2 = golden.dynamic_block_mx_quant_golden(
        x, round_mode="rint", dst_type=dst, scale_alg=alg, dst_type_max=dtmax)
    # 取 scale 的 uint8 编码
    b1 = int(numpy.array([s1.ravel()[0]]).view(numpy.uint8)[0]) if hasattr(s1, 'view') else None
    return y, numpy.asarray(s1).view(numpy.uint8).ravel(), numpy.asarray(s2).view(numpy.uint8).ravel()

def first_byte(arr):
    a = numpy.asarray(arr)
    return int(a.view(numpy.uint8).ravel()[0])

bf = golden.numpy_bfloat16()
f16 = numpy.float16
f32 = numpy.float32

cases = [
    ("bf16 alg2 max0 amax1.5", bf, 1.5, 40, 2, 0.0, 125),
    ("bf16 alg2 max7 amax1.5", bf, 1.5, 40, 2, 7.0, 125),
    ("f16 alg2 max0 amax1.502", f16, 1.502, 40, 2, 0.0, 126),
    ("f16 alg2 max0 amax1.5", f16, 1.5, 40, 2, 0.0, 125),
    ("f32 alg2 max0 amax1.0", f32, 1.0, 40, 2, 0.0, 125),
    ("f32 alg2 max6 amax1.5", f32, 1.5, 40, 2, 6.0, 125),
    ("f32 alg2 max7 amax1.0", f32, 1.0, 40, 2, 7.0, 125),
    ("f32 alg0 e5m2 amax1.0", f32, 1.0, 35, 0, 0.0, 112),
    ("f32 alg0 e4m3 amax1.0", f32, 1.0, 36, 0, 0.0, 119),
    ("f32 alg1 e5m2 amax1.0", f32, 1.0, 35, 1, 0.0, 112),
    ("f32 alg1 e4m3 amax1.0", f32, 1.0, 36, 1, 0.0, 119),
    ("f16 alg1 e5m2 amax1.0", f16, 1.0, 35, 1, 0.0, 112),
    ("bf16 alg1 e4m3 amax1.0", bf, 1.0, 36, 1, 0.0, 119),
    ("f32 alg1 e5m2 amax1.9", f32, 1.9, 35, 1, 0.0, 113),
]
ok = True
for name, dt, amax, dst, alg, dtmax, expect in cases:
    y, s1, s2 = run(dt, amax, dst, alg, dtmax)
    b1 = first_byte(s1); b2 = first_byte(s2)
    status = "OK " if (b1 == expect and b2 == expect) else "BAD"
    if status == "BAD":
        ok = False
    print(f"{status} {name}: scale1={b1} scale2={b2} expect={expect}")

# 反例：bf16 与 fp16 在精度敏感点应给出不同结果（fp16 走 fp32 路径）
y16, s16, _ = run(f16, 1.502, 40, 2, 0.0)
yb, sb, _ = run(bf, 1.502, 40, 2, 0.0)
print("fp16(1.502) byte:", first_byte(s16), " bf16(1.502) byte:", first_byte(sb), "(应分别为 126 / 125)")
print("ALL OK" if ok else "SOME FAILED")
