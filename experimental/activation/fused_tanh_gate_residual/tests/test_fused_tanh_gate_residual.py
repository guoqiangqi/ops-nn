"""TGR 跨模型算子级对拍：FLUX-2-klein / MOSS-Image 的门控残差链 vs TGR 核。

TGR 语义：y = x + tanh(gate) * val（gate 广播）
两模型门控公式各不相同（TGR 是 Qwen 式），本对拍验证的是【算子在两模型真实
激活分布下的数值正确性与提速比】——即"TGR 不依赖 Qwen 布局/权重"，通用性证据。
"""
import statistics, time, torch, torch_npu, sys, os

A = "/root/zhouweihua/SLAI-AscendBridge2/adaptations/qwen-image-2.1"
sys.path.insert(0, A)
os.environ.setdefault("ASCEND_RT_VISIBLE_DEVICES", "1")
from torch.utils.cpp_extension import load
mod = load(name="pta_fused_tgr", sources=[f"{A}/ascend_c_ops/FusedTanhGateResidual/pta_fused_tgr.cpp"],
    extra_include_paths=["/usr/local/Ascend/cann-9.1.0/include",
                         f"{A}/ascend_c_ops/FusedTanhGateResidual/installed/vendors/qwenop/op_api/include",
                         f"{A}/.venv/lib/python3.12/site-packages/torch_npu/include"],
    extra_ldflags=["-L/usr/local/Ascend/cann-9.1.0/lib64", "-lascendcl",
                   f"-L{A}/ascend_c_ops/FusedTanhGateResidual/installed/vendors/qwenop/op_api/lib", "-lcust_opapi",
                   f"-L{A}/.venv/lib/python3.12/site-packages/torch_npu/lib", "-ltorch_npu"], verbose=False)

DEV = "npu:0"

def bench(fn, warmup=5, reps=30):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); torch.npu.synchronize()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts) * 1000

def run_case(tag, S, D, gate_scale, x_scale, val_scale):
    """gate/val 用各模型真实量级模拟（FLUX/MOSS 的调制输出分布）"""
    torch.manual_seed(42)
    x   = (torch.randn(S, D, device=DEV) * x_scale).to(torch.bfloat16)
    val = (torch.randn(S, D, device=DEV) * val_scale).to(torch.bfloat16)
    gate = (torch.randn(1, D, device=DEV) * gate_scale).to(torch.bfloat16)
    y = torch.empty(S, D, dtype=torch.bfloat16, device=DEV)
    mod.fused_tanh_gate_residual(x, gate, val, y)
    ref = x + torch.tanh(gate) * val
    torch.npu.synchronize()
    eq = torch.equal(y, ref)
    d = (y.float() - ref.float()).abs()
    t_ref = bench(lambda: y.copy_(x + torch.tanh(gate) * val))
    t_tgr = bench(lambda: mod.fused_tanh_gate_residual(x, gate, val, y))
    print(f"[{tag}] S={S} D={D}: torch.equal={eq} max={float(d.max()):.3g} "
          f"| torch {t_ref:.3f}ms → TGR {t_tgr:.3f}ms = {t_ref/t_tgr:.2f}×")
    return eq

results = []
# Qwen 原始形状（回归验证）
results.append(run_case("Qwen  (S=4096,D=4096)", 4096, 4096, 0.7, 0.8, 0.8))
# FLUX-2-klein 量级（DiT 层 hidden=3072，S=1024 token/token-pair 级）
results.append(run_case("FLUX  (S=2048,D=3072)", 2048, 3072, 1.2, 1.0, 0.9))
# MOSS-Image 量级（DiT hidden=2048，S=1024）
results.append(run_case("MOSS  (S=1024,D=2048)", 1024, 2048, 1.5, 1.1, 0.8))
# 极端形状
results.append(run_case("通用  (S=128, D=64) ", 128, 64, 0.5, 0.5, 0.5))
results.append(run_case("通用  (S=8192,D=2048)", 8192, 2048, 1.0, 1.0, 1.0))

print(f"\n=== 对拍结论: {'全部 torch.equal ✓ (通用性成立)' if all(results) else '存在不一致 ✗'} ===")
