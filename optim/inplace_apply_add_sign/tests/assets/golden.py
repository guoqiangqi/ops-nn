"""InplaceApplyAddSign 独立 Golden：Kernel/GEIR、Torch、TensorFlow。"""

import numpy as np

try:
    import torch
except ImportError:  # e2e worker 环境可能无 torch；kernel/GEIR 通路必需
    torch = None

__spec__ = {
    "inplace_apply_add_sign": "InplaceApplyAddSignKernelSpec",
    "tf.raw.ops.ResourceApplyAddSign": "InplaceApplyAddSignTfSpec",
}


__golden__ = {
    "e2e": {
        "tf.raw_ops.ApplyAddSign": "inplace_apply_add_sign_e2e_ref_golden",
        "tf.raw_ops.ResourceApplyAddSign": "inplace_apply_add_sign_e2e_resource_golden",
    }
}

_L2 = {
    "float16": {"standard": "cross_check", "level": "L2"},
    "bfloat16": {"standard": "cross_check", "level": "L2"},
    "float32": {"standard": "cross_check", "level": "L2"},
}

_L1 = {
    "float16": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
    "float32": {"standard": "cross_check", "level": "L1"},
}


def _to_torch(x):
    """torch.Tensor / numpy 数组 / python 标量统一转 torch.float32。"""
    if isinstance(x, torch.Tensor):
        return x.to(torch.float32)
    import numpy as np
    if isinstance(x, np.ndarray):
        from ttk.utilities.dtypes import numpy_to_torch_tensor
        return numpy_to_torch_tensor(x).to(torch.float32)
    return torch.as_tensor(x, dtype=torch.float32)


def _tf_sign(x):
    """TF 语义 sign: sign(NaN)=0, 其余同 torch.sign。"""
    result = torch.sign(x)
    return torch.where(torch.isnan(result), torch.zeros_like(result), result)


def _compute(var, m, lr, alpha, sign_decay, beta, grad):
    """核心公式（统一转 float32 域计算）。

    m_out   = beta * m + (1 - beta) * grad
    var_out = var - lr * (alpha + sign_decay * sign(grad) * sign(m_out)) * grad
    """
    v = _to_torch(var)
    mm = _to_torch(m)
    g = _to_torch(grad)
    lr_s = _to_torch(lr)
    alpha_s = _to_torch(alpha)
    sd_s = _to_torch(sign_decay)
    beta_s = _to_torch(beta)

    m_out = beta_s * mm + (1.0 - beta_s) * g
    sign_term = _tf_sign(g) * _tf_sign(m_out)
    update = alpha_s + sd_s * sign_term
    var_out = v - lr_s * update * g
    return var_out, m_out


def kernel_golden(var, m, lr, alpha, sign_decay, beta, grad, **kwargs):
    """Kernel/GEIR 流程 — numpy 入参，按原 dtype 舍入后转回 numpy。"""
    from ttk.utilities.dtypes import torch_to_numpy_tensor

    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    ori_dtype = kwargs.get("input_dtypes", ["float32"])[0]
    tdt = dtype_map.get(str(ori_dtype), torch.float32)

    var_out, m_out = _compute(var, m, lr, alpha, sign_decay, beta, grad)
    var_out = var_out.to(tdt).to(torch.float32)
    m_out = m_out.to(tdt).to(torch.float32)
    return [torch_to_numpy_tensor(var_out.detach().cpu()),
            torch_to_numpy_tensor(m_out.detach().cpu())]


def tf_golden(var, m, lr, alpha, sign_decay, beta, grad, use_locking=False, **kwargs):
    """TF 流程 — torch.Tensor 入参，用 torch 小算子拼接。"""
    del use_locking, kwargs

    var_out, m_out = _compute(var, m, lr, alpha, sign_decay, beta, grad)
    return [var_out.to(var.dtype), m_out.to(m.dtype)]


def _get_args(args, kwargs):
    """从位置参数或 kwargs 中按别名取 7 个入参。"""
    names = ("var", "m", "lr", "alpha", "sign_decay", "beta", "grad")
    vals = []
    for i, name in enumerate(names):
        if i < len(args):
            vals.append(args[i])
        elif name in kwargs:
            vals.append(kwargs[name])
        else:
            raise ValueError(f"Missing argument: {name}")
    return vals


class _TorchComposeAddSign:
    """torch 小算子拼接的 third_party 实现。"""

    def __call__(instance, *args, **kwargs):
        var, m, lr, alpha, sign_decay, beta, grad = _get_args(args, kwargs)
        var_out, m_out = _compute(var, m, lr, alpha, sign_decay, beta, grad)
        return [var_out.to(var.dtype), m_out.to(m.dtype)]


class _TfRawAddSign:
    """TF raw_ops 竞品实现 — TTK 在独立子进程执行。"""

    def __call__(instance, *args, **kwargs):
        import tensorflow as tf

        var, m, lr, alpha, sign_decay, beta, grad = _get_args(args, kwargs)

        v_np = var.detach().cpu().numpy() if hasattr(var, "detach") else var
        m_np = m.detach().cpu().numpy() if hasattr(m, "detach") else m
        g_np = grad.detach().cpu().numpy() if hasattr(grad, "detach") else grad
        lr_np = float(lr.detach().cpu().numpy()) if hasattr(lr, "detach") else float(lr)
        alpha_np = float(alpha.detach().cpu().numpy()) if hasattr(alpha, "detach") else float(alpha)
        sd_np = float(sign_decay.detach().cpu().numpy()) if hasattr(sign_decay, "detach") else float(sign_decay)
        beta_np = float(beta.detach().cpu().numpy()) if hasattr(beta, "detach") else float(beta)

        var_var = tf.Variable(v_np, dtype=tf.float32)
        m_var = tf.Variable(m_np, dtype=tf.float32)

        tf.raw.ops.ResourceApplyAddSign(
            var=var_var.handle,
            m=m_var.handle,
            lr=tf.constant(lr_np, dtype=tf.float32),
            alpha=tf.constant(alpha_np, dtype=tf.float32),
            sign_decay=tf.constant(sd_np, dtype=tf.float32),
            beta=tf.constant(beta_np, dtype=tf.float32),
            grad=tf.constant(g_np, dtype=tf.float32),
            use_locking=False,
        )

        return [torch.from_numpy(var_var.numpy()).to(var.dtype),
                torch.from_numpy(m_var.numpy()).to(m.dtype)]


class InplaceApplyAddSignKernelSpec:
    golden = staticmethod(kernel_golden)
    third_party = {
        "torch": _TorchComposeAddSign,
        "tf": _TfRawAddSign,
    }
    tolerance = _L2


class InplaceApplyAddSignTfSpec:
    golden = staticmethod(tf_golden)
    third_party = {
        "tf": _TfRawAddSign,
        "torch": _TorchComposeAddSign,
    }
    tolerance = _L1


# ---------------------------------------------------------------------------
# e2e 通路 golden（TF 插件通路：TTK custom plugin，子进程 TF eager CPU worker）
# ---------------------------------------------------------------------------
_E2E_WORKER_ENV = "INPLACE_APPLY_ADD_SIGN_E2E_GOLDEN_PYTHON"


def _e2e_to_numpy(x):
    if hasattr(x, "numpy"):
        return np.asarray(x.numpy())
    return np.asarray(x)


def _e2e_promote(arr):
    a = np.asarray(arr)
    if a.dtype == np.dtype(np.float16):
        return a.astype(np.float32)
    try:
        from ml_dtypes import bfloat16 as _bf16

        if a.dtype == np.dtype(_bf16):
            return a.astype(np.float32)
    except ImportError:
        pass
    return a


def _run_e2e_tf_worker(input_path, output_path):
    with np.load(input_path) as d:
        var = np.ascontiguousarray(d["var"])
        m = np.ascontiguousarray(d["m"])
        grad = np.ascontiguousarray(d["grad"])
        dtype = var.dtype
        lr = np.asarray(d["lr"], dtype=dtype).reshape(())
        alpha = np.asarray(d["alpha"], dtype=dtype).reshape(())
        sign_decay = np.asarray(d["sign_decay"], dtype=dtype).reshape(())
        beta = np.asarray(d["beta"], dtype=dtype).reshape(())
        use_locking = bool(d["use_locking"].item())

    import tensorflow as tf

    tf_dtype = tf.as_dtype(dtype)
    var_v = tf.Variable(var, dtype=tf_dtype)
    m_v = tf.Variable(m, dtype=tf_dtype)
    tf.raw_ops.ResourceApplyAddSign(
        var=var_v.handle,
        m=m_v.handle,
        grad=tf.convert_to_tensor(grad, dtype=tf_dtype),
        lr=tf.convert_to_tensor(lr, dtype=tf_dtype),
        alpha=tf.convert_to_tensor(alpha, dtype=tf_dtype),
        sign_decay=tf.convert_to_tensor(sign_decay, dtype=tf_dtype),
        beta=tf.convert_to_tensor(beta, dtype=tf_dtype),
        use_locking=use_locking,
    )
    np.savez(
        output_path,
        var=var_v.numpy(),
        m=m_v.numpy(),
    )


def _inplace_apply_add_sign_e2e_golden(var, m, lr, alpha, sign_decay, beta, grad, use_locking=False, **kwargs):
    del kwargs
    import os
    import subprocess
    import sys
    import tempfile
    from pathlib import Path

    var_in = _e2e_to_numpy(var)
    out_dtype = var_in.dtype
    var_a = _e2e_promote(_e2e_to_numpy(var))
    m_a = _e2e_promote(_e2e_to_numpy(m))
    lr_a = _e2e_promote(_e2e_to_numpy(lr))
    alpha_a = _e2e_promote(_e2e_to_numpy(alpha))
    sign_decay_a = _e2e_promote(_e2e_to_numpy(sign_decay))
    beta_a = _e2e_promote(_e2e_to_numpy(beta))
    grad_a = _e2e_promote(_e2e_to_numpy(grad))

    with tempfile.TemporaryDirectory(prefix="inplace_apply_add_sign_e2e_") as temp_dir:
        input_path = Path(temp_dir) / "input.npz"
        output_path = Path(temp_dir) / "output.npz"
        np.savez(
            input_path,
            var=var_a,
            m=m_a,
            lr=lr_a,
            alpha=alpha_a,
            sign_decay=sign_decay_a,
            beta=beta_a,
            grad=grad_a,
            use_locking=np.asarray(use_locking, dtype=np.bool_),
        )
        worker_env = os.environ.copy()
        worker_env.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        worker_env.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
        python_executable = worker_env.get(_E2E_WORKER_ENV, sys.executable)
        subprocess.run(
            [
                python_executable,
                str(Path(__file__).resolve()),
                "--e2e-tf-worker",
                str(input_path),
                str(output_path),
            ],
            check=True,
            env=worker_env,
        )
        with np.load(output_path) as out:
            return [
                out["var"].astype(out_dtype, copy=True),
                out["m"].astype(out_dtype, copy=True),
            ]


def inplace_apply_add_sign_e2e_ref_golden(var, m, lr, alpha, sign_decay, beta, grad, use_locking=False, **kwargs):
    return _inplace_apply_add_sign_e2e_golden(var, m, lr, alpha, sign_decay, beta, grad, use_locking, **kwargs)


def inplace_apply_add_sign_e2e_resource_golden(var, m, lr, alpha, sign_decay, beta, grad, use_locking=False, **kwargs):
    return _inplace_apply_add_sign_e2e_golden(var, m, lr, alpha, sign_decay, beta, grad, use_locking, **kwargs)


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 4 or sys.argv[1] != "--e2e-tf-worker":
        raise SystemExit(
            "golden is a TTK plugin; direct execution requires --e2e-tf-worker"
        )
    _run_e2e_tf_worker(sys.argv[2], sys.argv[3])
