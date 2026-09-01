#!/bin/bash
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Verify torch._foreach_add wraparound (bit-exact vs numpy int64 golden) on CPU/CUDA.
# One-click: bash scripts/verify_torch_wrap.sh
# Confirms torch integer add = wraparound (not saturation), so the 950 lo-hi
# kernel aligns with torch. Red-line reference for the migration.
# ----------------------------------------------------------------------------
set -e
python3 -c "import torch" 2>/dev/null || { echo "ERROR: torch not installed. pip install torch numpy"; exit 1; }
python3 - <<'PYEOF'
import torch, numpy as np, time
d = "cuda" if torch.cuda.is_available() else "cpu"
print(f"== backend={d}  torch={torch.__version__}  numpy={np.__version__} ==")
ok = True
def case(dt, lo, hi, alp):
    global ok
    T = {"int8": torch.int8, "uint8": torch.uint8, "int16": torch.int16}[dt]
    N = {"int8": np.int8, "uint8": np.uint8, "int16": np.int16}[dt]
    a = torch.randint(lo, hi + 1, (1 << 20,), dtype=T).to(d)
    b = torch.randint(lo, hi + 1, (1 << 20,), dtype=T).to(d)
    o = torch._foreach_add([a], [b], alpha=alp)[0]
    g = (a.cpu().numpy().astype(np.int64) + b.cpu().numpy().astype(np.int64) * alp).astype(N)
    e = bool((o.cpu().numpy() == g).all())
    ok &= e
    torch._foreach_add([a], [b], alpha=alp)
    if d == "cuda": torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(50): torch._foreach_add([a], [b], alpha=alp)
    if d == "cuda": torch.cuda.synchronize()
    us = (time.perf_counter() - t0) / 50 * 1e6
    print(f"  {dt} alpha={alp}: wrap&bit-exact={e}  {us:.1f}us/iter")
for dt, lo, hi in [("int8", -128, 127), ("uint8", 0, 255), ("int16", -32768, 32767)]:
    case(dt, lo, hi, 2); case(dt, lo, hi, -2)
x = torch.tensor([100, 127, -128, 0], dtype=torch.int8).to(d)
y = torch.tensor([100, 1, 0, 100], dtype=torch.int8).to(d)
print("  100+100*2 ->", torch._foreach_add([x], [y], alpha=2)[0].cpu().tolist(), "(expect 44)")
print("  add      :", torch.add(x, y, alpha=2).cpu().tolist(), "(wrap)")
print("  add_relu :", torch.relu(torch.add(x, y, alpha=2)).cpu().tolist(), "(saturate, only relu)")
print("== RESULT:", "PASS (torch=wrap, bit-exact)" if ok else "FAIL", "==")
raise SystemExit(0 if ok else 1)
PYEOF
