import torch
import torch_npu
import sys
import random
import math

def cpu_ref(logits, p, k):
    """CPU reference: supports p=None (top-k only), k=None (top-p only), both (combined)"""
    logits_sort, logits_idx = logits.sort(dim=-1, descending=False, stable=True)
    batch, vocab = logits_sort.shape

    if k is not None:
        kth_idx = logits_sort.size(1) - k.to(torch.long)
        kth_value = logits_sort.gather(1, kth_idx.unsqueeze(dim=1))
        logits_sort = logits_sort.masked_fill(logits_sort < kth_value, -float("inf"))

    if p is not None:
        probs = logits_sort.to(torch.float32).softmax(dim=-1)
        cumsum = probs.cumsum(dim=-1)
        mask = cumsum <= 1 - p.unsqueeze(dim=1)
        mask[:, -1] = False
        logits_sort = logits_sort.masked_fill(mask, -float("inf"))

    out = torch.empty_like(logits_sort).scatter_(1, logits_idx, logits_sort)
    return out

def run_test(batch, vocab, dtype_str, mode, device="npu"):
    """
    mode: 0=combined(p,k), 1=top-k only(p=None), 2=top-p only(k=None)
    """
    if dtype_str == "fp32":
        dtype = torch.float32
    else:
        dtype = torch.float16

    mode_name = ["combined", "top-k only", "top-p only"][mode]

    torch.manual_seed(42)
    logits = (torch.rand(batch, vocab) * 10 - 5).to(dtype)
    p_val = (0.1 + torch.rand(batch) * 0.8).to(dtype)
    kmax = min(vocab, 1024)
    k_val = torch.randint(1, max(2, kmax + 1), (batch,)).to(torch.int32)

    logits_npu = logits.npu()
    p_npu = p_val.npu() if mode != 1 else None
    k_npu = k_val.npu() if mode != 2 else None

    try:
        out_npu = torch_npu.npu_top_k_top_p(logits_npu, p_npu, k_npu).cpu()
    except Exception as e:
        print(f"  [{dtype_str}/{mode_name}] batch={batch} vocab={vocab} FAILED: {e}")
        return False

    p_ref = p_val if mode != 1 else None
    k_ref = k_val if mode != 2 else None
    out_ref = cpu_ref(logits, p_ref, k_ref)

    batch_mismatch = 0
    total_diff = 0
    max_val_diff = 0.0
    for b in range(batch):
        dev = out_npu[b].float()
        ref = out_ref[b].float()
        dev_kept = dev > -1e30
        ref_kept = ref > -1e30
        set_diff = (dev_kept != ref_kept).sum().item()
        total_diff += set_diff
        common = dev_kept & ref_kept
        if common.any():
            vd = (dev[common] - ref[common]).abs().max().item()
            if vd > max_val_diff:
                max_val_diff = vd
        if set_diff > 1:
            batch_mismatch += 1

    passed = (batch_mismatch == 0)
    status = "PASS" if passed else "FAIL"
    print(f"  [{dtype_str}/{mode_name}] batch={batch} vocab={vocab} | batchMismatch={batch_mismatch}/{batch} totalKeptDiff={total_diff} maxValDiff={max_val_diff:.3e} => {status}")
    return passed

def main():
    shapes = [
        (4, 1024), (128, 1024), (121, 836), (178, 147), (66, 667),
        (8, 100), (16, 1001), (48, 500),
        (1, 1), (1, 1024), (7, 16), (15, 17), (17, 100),
    ]

    if len(sys.argv) > 2:
        b = int(sys.argv[1])
        v = int(sys.argv[2])
        shapes = [(b, v)]

    torch.npu.set_compile_mode(jit_compile=False)

    total_pass = 0
    total_fail = 0
    for batch, vocab in shapes:
        for dt in ["fp32", "fp16"]:
            for mode in [0, 1, 2]:
                if run_test(batch, vocab, dt, mode):
                    total_pass += 1
                else:
                    total_fail += 1

    print(f"\n=== Summary: {total_pass} passed, {total_fail} failed ===")
    return 0 if total_fail == 0 else 1

if __name__ == "__main__":
    sys.exit(main())
