import sys
import torch

if len(sys.argv) < 3:
    print("用法: python compare_pt.py <pyaclnn(device).pt> <npu(reference).pt>")
    sys.exit(1)

dev_path = sys.argv[1]
ref_path = sys.argv[2]


def to_tensor(x):
    if isinstance(x, dict):
        for k in ("output", "result", "data", "tensor"):
            if k in x:
                return to_tensor(x[k])
        return to_tensor(list(x.values())[0])
    if isinstance(x, (list, tuple)):
        return to_tensor(x[0])
    return x


dev = torch.load(dev_path, map_location="cpu", weights_only=False)
ref = torch.load(ref_path, map_location="cpu", weights_only=False)
dev = to_tensor(dev)
ref = to_tensor(ref)

print("dev:", dev.shape, dev.dtype)
print("ref:", ref.shape, ref.dtype)

dev_f = dev.float()
ref_f = ref.float()

diff = dev_f != ref_f
naninf_dev = torch.isinf(dev_f) | torch.isnan(dev_f)
naninf_ref = torch.isinf(ref_f) | torch.isnan(ref_f)
naninf_diff = naninf_dev != naninf_ref

print("\n=== 总览 ===")
print("值差异总数:", int(diff.sum().item()))
print("nan/inf 不一致数:", int(naninf_diff.sum().item()))

print("\n=== 每 batch 差异数 ===")
for b in range(dev.shape[0]):
    n = int(diff[b].sum().item())
    if n > 0:
        ni = int(naninf_diff[b].sum().item())
        print(f"  batch {b}: {n} 个差异 (其中 nan/inf 不一致 {ni})")

print("\n=== 前 30 个差异位置 ===")
idx = diff.nonzero()[:30]
for i in idx:
    b, v = i[0].item(), i[1].item()
    dv = dev[b, v].item()
    rv = ref[b, v].item()
    flag = ""
    if torch.isinf(torch.tensor(dv)) or torch.isinf(torch.tensor(rv)):
        flag = "  <- inf 差异"
    print(f"  [{b},{v}] dev={dv}  ref={rv}{flag}")

print("\n=== 差异位置在行内的分布(前20个差异的 vocab_idx) ===")
print([i[1].item() for i in idx])
print("行尾 vocab-20..vocab:", list(range(dev.shape[1] - 20, dev.shape[1])))
