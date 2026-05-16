"""
torch-npu E2E verify for SoftsignGrad (aclnnSoftsignBackward)
Benchmark: tf.raw_ops.SoftsignGrad

SoftsignGrad formula: output = gradients / (1 + |features|)^2
Triggered via torch.nn.Softsign backward pass.
"""
import os
os.environ.setdefault("ASCEND_GLOBAL_LOG_LEVEL", "1")
os.environ.setdefault("ASCEND_SLOG_PRINT_TO_STDOUT", "1")
os.environ.setdefault("TASK_QUEUE_ENABLE", "0")

import subprocess
import tempfile
import numpy as np
import torch
import torch_npu  # noqa: F401

torch.npu.set_device(0)
torch.manual_seed(42)


def tf_softsign_grad(gradients_np, features_np):
    """Call tf.raw_ops.SoftsignGrad in a subprocess to avoid CANN library conflicts."""
    with tempfile.TemporaryDirectory() as tmpdir:
        grad_path = os.path.join(tmpdir, "grad.npy")
        feat_path = os.path.join(tmpdir, "feat.npy")
        out_path = os.path.join(tmpdir, "out.npy")
        np.save(grad_path, gradients_np.astype(np.float32))
        np.save(feat_path, features_np.astype(np.float32))

        script = f"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import tensorflow as tf
grad = np.load("{grad_path}")
feat = np.load("{feat_path}")
with tf.device("/cpu:0"):
    result = tf.raw_ops.SoftsignGrad(
        gradients=tf.constant(grad, dtype=tf.float32),
        features=tf.constant(feat, dtype=tf.float32),
    )
np.save("{out_path}", result.numpy())
"""
        python = os.path.expanduser("~/miniconda3/envs/ttk/bin/python")
        env = {"PATH": os.environ.get("PATH", ""), "HOME": os.environ.get("HOME", "")}
        proc = subprocess.run([python, "-c", script], env=env,
                              capture_output=True, text=True, timeout=60)
        if proc.returncode != 0:
            raise RuntimeError(f"TF subprocess failed: {proc.stderr}")
        return np.load(out_path)


def run_one(dtype, shape=(8, 16)):
    dtype_name = {torch.float32: "fp32", torch.float16: "fp16", torch.bfloat16: "bf16"}[dtype]
    print(f"\n{'='*60}")
    print(f"[TEST] dtype={dtype_name}, shape={shape}")
    print(f"{'='*60}")

    x_npu = torch.randn(*shape, dtype=dtype, device="npu", requires_grad=True)
    softsign = torch.nn.Softsign()
    y_npu = softsign(x_npu)
    loss = y_npu.sum()
    loss.backward()
    torch.npu.synchronize()

    grad_npu = x_npu.grad.cpu()

    # TF golden (via subprocess)
    features_np = x_npu.detach().cpu().float().numpy()
    gradients_np = np.ones_like(features_np)  # sum().backward() gives all-ones grad
    tf_result = tf_softsign_grad(gradients_np, features_np)
    golden = torch.from_numpy(tf_result).to(dtype)

    diff = (grad_npu.float() - golden.float()).abs().max().item()
    # BF16 tolerance is higher for e2e (forward+backward chain accumulates error)
    rtol = {torch.float32: 1e-4, torch.float16: 1e-3, torch.bfloat16: 1e-2}[dtype]

    print(f"  NPU grad[:5]   = {grad_npu.flatten()[:5].tolist()}")
    print(f"  TF golden[:5]  = {golden.flatten()[:5].tolist()}")
    print(f"  max_diff       = {diff:.6e}")
    print(f"  tolerance      = {rtol:.6e}")

    if diff < rtol:
        print(f"  [PASS] {dtype_name} precision OK")
    else:
        print(f"  [FAIL] {dtype_name} precision exceeds tolerance!")
    return diff < rtol


def main():
    results = {}
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        results[dtype] = run_one(dtype, shape=(8, 16))

    print(f"\n{'='*60}")
    print("[SUMMARY]")
    all_pass = True
    for dtype, passed in results.items():
        name = {torch.float32: "fp32", torch.float16: "fp16", torch.bfloat16: "bf16"}[dtype]
        status = "PASS" if passed else "FAIL"
        print(f"  {name}: {status}")
        if not passed:
            all_pass = False

    if all_pass:
        print("[DONE] All dtypes passed")
    else:
        print("[FAIL] Some dtypes failed")
        exit(1)


if __name__ == "__main__":
    main()
