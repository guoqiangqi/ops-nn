"""TTK kernel TestSpec for inplace_apply_ada_max.

AdaMax optimizer single-step inplace update, aligned with the CANN
InplaceApplyAdaMax operator (arch35, Ascend950).

Formula:
    m  = beta1 * m + (1 - beta1) * grad
    v  = max(beta2 * v, abs(grad))
    lr_adj = lr / (1 - beta1_power)
    var = var - lr_adj * (m / (v + epsilon))

Inputs (9): var, m, v, beta1_power, lr, beta1, beta2, epsilon, grad
Outputs (3): var, m, v  (inplace alias with inputs of the same name)
Attr (1): use_locking (bool, default=False, semantic placeholder)

Precision:
    When input dtype is FP16 or BF16, ALL inputs are upcast to FP32 BEFORE
    any computation (not interleaved). The result is cast back to the
    original dtype.  The ThirdPartyImpl does NOT upcast — it uses inputs
    as-is for cross-check comparison.
"""
import numpy as np
import numpy

__spec__ = {"inplace_apply_ada_max": "InplaceApplyAdaMaxTestSpec"}


__golden__ = {
    "e2e": {
        "tf.raw_ops.ApplyAdaMax": "inplace_apply_ada_max_e2e_ref_golden",
        "tf.raw_ops.ResourceApplyAdaMax": "inplace_apply_ada_max_e2e_resource_golden",
    }
}


def _is_low_precision(dtype_str):
    s = str(dtype_str).lower()
    return "float16" in s or "bfloat16" in s


def _is_bfloat16(dtype_str):
    return "bfloat16" in str(dtype_str).lower()


class InplaceApplyAdaMaxTestSpec:
    """InplaceApplyAdaMax 算子测试规范（kernel 流程，numpy 入参）。"""

    def golden(var, m, v, beta1_power, lr, beta1, beta2, epsilon, grad,
               use_locking=False, **kwargs):
        import torch

        input_dtypes = kwargs.get("input_dtypes", [])
        orig_dtype = str(input_dtypes[0]) if input_dtypes else "float32"
        need_upcast = _is_low_precision(orig_dtype)
        is_bf16 = _is_bfloat16(orig_dtype)

        def _np_to_torch(arr):
            """numpy -> torch; BF16 stored as int16 bits in numpy."""
            if is_bf16:
                return torch.from_numpy(
                    numpy.asarray(arr).view(numpy.int16)).view(torch.bfloat16)
            return torch.from_numpy(numpy.asarray(arr))

        # === Upcast ALL inputs to FP32 BEFORE any computation ===
        var = _np_to_torch(var)
        m = _np_to_torch(m)
        v = _np_to_torch(v)
        beta1_power = _np_to_torch(beta1_power)
        lr = _np_to_torch(lr)
        beta1 = _np_to_torch(beta1)
        beta2 = _np_to_torch(beta2)
        epsilon = _np_to_torch(epsilon)
        grad = _np_to_torch(grad)

        if need_upcast:
            var = var.to(torch.float32)
            m = m.to(torch.float32)
            v = v.to(torch.float32)
            beta1_power = beta1_power.to(torch.float32)
            lr = lr.to(torch.float32)
            beta1 = beta1.to(torch.float32)
            beta2 = beta2.to(torch.float32)
            epsilon = epsilon.to(torch.float32)
            grad = grad.to(torch.float32)

        # === Computation (all in FP32 when upcast) ===
        m_out = torch.add(
            torch.mul(beta1, m),
            torch.mul(torch.sub(1.0, beta1), grad))

        v_out = torch.maximum(
            torch.mul(beta2, v),
            torch.abs(grad))

        _lr_f64 = numpy.float64(lr.cpu().item())
        _b1p_f64 = numpy.float64(beta1_power.cpu().item())
        lr_adj = torch.tensor(numpy.float32(_lr_f64 / (numpy.float64(1.0) - _b1p_f64)), dtype=m_out.dtype)

        var_out = torch.sub(
            var,
            torch.mul(lr_adj, torch.div(m_out, torch.add(v_out, epsilon))))

        # === Cast back to original dtype for FP16/BF16 (matching kernel output) ===
        if is_bf16:
            var_out = var_out.to(torch.bfloat16)
            m_out = m_out.to(torch.bfloat16)
            v_out = v_out.to(torch.bfloat16)
        elif "float16" in orig_dtype.lower():
            var_out = var_out.to(torch.float16)
            m_out = m_out.to(torch.float16)
            v_out = v_out.to(torch.float16)

        # === torch -> numpy ===
        def _torch_to_np(t):
            if is_bf16:
                try:
                    import ml_dtypes
                    bf16_np = ml_dtypes.bfloat16
                except ImportError:
                    try:
                        import tensorflow as tf
                        bf16_np = tf.bfloat16.as_numpy_dtype
                    except ImportError:
                        bf16_np = numpy.int16
                return t.view(torch.int16).cpu().numpy().view(bf16_np)
            else:
                return t.cpu().numpy()

        return [_torch_to_np(var_out), _torch_to_np(m_out), _torch_to_np(v_out)]

    class ThirdPartyImpl:
        """Third-party torch reference for cross-check. NO precision upcast."""

        def __init__(self, use_locking=False, **kwargs):
            self.use_locking = bool(use_locking)

        def __call__(self, var, m, v, beta1_power, lr, beta1, beta2, epsilon,
                     grad, **kwargs):
            import torch

            m_out = torch.add(
                torch.mul(beta1, m),
                torch.mul(torch.sub(1.0, beta1), grad))

            v_out = torch.maximum(
                torch.mul(beta2, v),
                torch.abs(grad))

            lr_adj = torch.div(lr, torch.sub(1.0, beta1_power))

            var_out = torch.sub(
                var,
                torch.mul(lr_adj, torch.div(m_out, torch.add(v_out, epsilon))))

            return [var_out, m_out, v_out]

    third_party = {"torch": ThirdPartyImpl}

    tolerance = {
        "float32": {"standard": "cross_check", "level": "L0"},
        "float16": {"standard": "cross_check", "level": "L0"},
        "bfloat16": {"standard": "cross_check", "level": "L0"},
    }


# ---------------------------------------------------------------------------
# e2e 通路 golden（TF 插件通路：TTK custom plugin，子进程 TF eager CPU worker）
# ---------------------------------------------------------------------------
_E2E_WORKER_ENV = "INPLACE_APPLY_ADA_MAX_E2E_GOLDEN_PYTHON"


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
        v = np.ascontiguousarray(d["v"])
        grad = np.ascontiguousarray(d["grad"])
        dtype = var.dtype
        beta1_power = np.asarray(d["beta1_power"], dtype=dtype).reshape(())
        lr = np.asarray(d["lr"], dtype=dtype).reshape(())
        beta1 = np.asarray(d["beta1"], dtype=dtype).reshape(())
        beta2 = np.asarray(d["beta2"], dtype=dtype).reshape(())
        epsilon = np.asarray(d["epsilon"], dtype=dtype).reshape(())
        use_locking = bool(d["use_locking"].item())

    import tensorflow as tf

    tf_dtype = tf.as_dtype(dtype)
    var_v = tf.Variable(var, dtype=tf_dtype)
    m_v = tf.Variable(m, dtype=tf_dtype)
    v_v = tf.Variable(v, dtype=tf_dtype)
    tf.raw_ops.ResourceApplyAdaMax(
        var=var_v.handle,
        m=m_v.handle,
        v=v_v.handle,
        grad=tf.convert_to_tensor(grad, dtype=tf_dtype),
        beta1_power=tf.convert_to_tensor(beta1_power, dtype=tf_dtype),
        lr=tf.convert_to_tensor(lr, dtype=tf_dtype),
        beta1=tf.convert_to_tensor(beta1, dtype=tf_dtype),
        beta2=tf.convert_to_tensor(beta2, dtype=tf_dtype),
        epsilon=tf.convert_to_tensor(epsilon, dtype=tf_dtype),
        use_locking=use_locking,
    )
    np.savez(
        output_path,
        var=var_v.numpy(),
        m=m_v.numpy(),
        v=v_v.numpy(),
    )


def _inplace_apply_ada_max_e2e_golden(var, m, v, beta1_power, lr, beta1, beta2, epsilon, grad, use_locking=False, **kwargs):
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
    v_a = _e2e_promote(_e2e_to_numpy(v))
    beta1_power_a = _e2e_promote(_e2e_to_numpy(beta1_power))
    lr_a = _e2e_promote(_e2e_to_numpy(lr))
    beta1_a = _e2e_promote(_e2e_to_numpy(beta1))
    beta2_a = _e2e_promote(_e2e_to_numpy(beta2))
    epsilon_a = _e2e_promote(_e2e_to_numpy(epsilon))
    grad_a = _e2e_promote(_e2e_to_numpy(grad))

    with tempfile.TemporaryDirectory(prefix="inplace_apply_ada_max_e2e_") as temp_dir:
        input_path = Path(temp_dir) / "input.npz"
        output_path = Path(temp_dir) / "output.npz"
        np.savez(
            input_path,
            var=var_a,
            m=m_a,
            v=v_a,
            beta1_power=beta1_power_a,
            lr=lr_a,
            beta1=beta1_a,
            beta2=beta2_a,
            epsilon=epsilon_a,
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
                out["v"].astype(out_dtype, copy=True),
            ]


def inplace_apply_ada_max_e2e_ref_golden(var, m, v, beta1_power, lr, beta1, beta2, epsilon, grad, use_locking=False, **kwargs):
    return _inplace_apply_ada_max_e2e_golden(var, m, v, beta1_power, lr, beta1, beta2, epsilon, grad, use_locking, **kwargs)


def inplace_apply_ada_max_e2e_resource_golden(var, m, v, beta1_power, lr, beta1, beta2, epsilon, grad, use_locking=False, **kwargs):
    return _inplace_apply_ada_max_e2e_golden(var, m, v, beta1_power, lr, beta1, beta2, epsilon, grad, use_locking, **kwargs)


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 4 or sys.argv[1] != "--e2e-tf-worker":
        raise SystemExit(
            "golden is a TTK plugin; direct execution requires --e2e-tf-worker"
        )
    _run_e2e_tf_worker(sys.argv[2], sys.argv[3])
