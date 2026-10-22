"""InplaceApplyProximalGradientDescent independent Golden: TensorFlow raw op.

Performs one dense proximal-gradient update with L1/L2 regularization:
    prox_v  = var - alpha * delta
    var_out = sign(prox_v) * max(abs(prox_v) - alpha * l1, 0)
              / (1 + alpha * l2)                              (l1 > 0)
    var_out = prox_v / (1 + alpha * l2)                       (l1 <= 0)

The direct competitor is
`tf.raw_ops.ResourceApplyProximalGradientDescent`. The Golden creates a
`tf.Variable`, passes its resource handle to the raw op, and reads the variable
after the update. TensorFlow CPU only provides float32/float64 kernels for this
raw op, so float16 and bfloat16 inputs are promoted to float32 before the call
and the result is cast back to the input dtype.
"""

import numpy as np


__spec__ = {
    "inplace_apply_proximal_gradient_descent": "InplaceApplyProximalGradientDescentTestSpec"
}


__golden__ = {
    "e2e": {
        "tf.raw_ops.ApplyProximalGradientDescent": "inplace_apply_proximal_gradient_descent_e2e_ref_golden",
        "tf.raw_ops.ResourceApplyProximalGradientDescent": "inplace_apply_proximal_gradient_descent_e2e_resource_golden",
    }
}


def _compute(var, alpha, l1, l2, delta, use_locking=False):
    """Call the TensorFlow resource raw op and return a NumPy list."""
    import tensorflow as tf

    arrays = [np.asarray(value) for value in (var, alpha, l1, l2, delta)]
    output_dtype = arrays[0].dtype
    if output_dtype.name in ("float16", "bfloat16"):
        arrays = [value.astype(np.float32) for value in arrays]

    var_resource = tf.Variable(tf.convert_to_tensor(arrays[0]))
    tf.raw_ops.ResourceApplyProximalGradientDescent(
        var=var_resource.handle,
        alpha=tf.reshape(tf.convert_to_tensor(arrays[1]), []),
        l1=tf.reshape(tf.convert_to_tensor(arrays[2]), []),
        l2=tf.reshape(tf.convert_to_tensor(arrays[3]), []),
        delta=tf.convert_to_tensor(arrays[4]),
        use_locking=bool(use_locking),
    )
    result = var_resource.read_value().numpy().astype(output_dtype, copy=False)
    return [result]


def inplace_apply_proximal_gradient_descent_golden(
    var, alpha, l1, l2, delta, use_locking=False, **kwargs
):
    del kwargs
    return _compute(var, alpha, l1, l2, delta, use_locking)


class ThirdPartyImpl:
    """Direct TensorFlow competitor without explicit precision promotion.

    TensorFlow registers this raw op for GPU through XLA rather than a native
    eager GPU kernel, so the competitor call is XLA-compiled on the GPU.
    """

    def __init__(self, use_locking=False, **kwargs):
        del kwargs
        self.use_locking = bool(use_locking)

    def __call__(self, var, alpha, l1, l2, delta, **kwargs):
        del kwargs
        import tensorflow as tf

        var_resource = tf.Variable(tf.convert_to_tensor(var))

        @tf.function(jit_compile=True, autograph=False)
        def update():
            tf.raw_ops.ResourceApplyProximalGradientDescent(
                var=var_resource.handle,
                alpha=tf.reshape(tf.convert_to_tensor(alpha), []),
                l1=tf.reshape(tf.convert_to_tensor(l1), []),
                l2=tf.reshape(tf.convert_to_tensor(l2), []),
                delta=tf.convert_to_tensor(delta),
                use_locking=self.use_locking,
            )
            return var_resource.read_value()

        return [update()]


class InplaceApplyProximalGradientDescentTestSpec:
    golden = staticmethod(inplace_apply_proximal_gradient_descent_golden)
    third_party = {"tf": ThirdPartyImpl}
    tolerance = {
        "bfloat16": {"standard": "cross_check", "level": "L1"},
        "float16": {"standard": "cross_check", "level": "L1"},
        "float32": {"standard": "cross_check", "level": "L1"},
    }


# ---------------------------------------------------------------------------
# e2e 通路 golden（TF 插件通路：TTK custom plugin，子进程 TF eager CPU worker）
# ---------------------------------------------------------------------------
_E2E_WORKER_ENV = "INPLACE_APPLY_PROXIMAL_GRADIENT_DESCENT_E2E_GOLDEN_PYTHON"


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
        delta = np.ascontiguousarray(d["delta"])
        dtype = var.dtype
        alpha = np.asarray(d["alpha"], dtype=dtype).reshape(())
        l1 = np.asarray(d["l1"], dtype=dtype).reshape(())
        l2 = np.asarray(d["l2"], dtype=dtype).reshape(())
        use_locking = bool(d["use_locking"].item())

    import tensorflow as tf

    tf_dtype = tf.as_dtype(dtype)
    var_v = tf.Variable(var, dtype=tf_dtype)
    tf.raw_ops.ResourceApplyProximalGradientDescent(
        var=var_v.handle,
        delta=tf.convert_to_tensor(delta, dtype=tf_dtype),
        alpha=tf.convert_to_tensor(alpha, dtype=tf_dtype),
        l1=tf.convert_to_tensor(l1, dtype=tf_dtype),
        l2=tf.convert_to_tensor(l2, dtype=tf_dtype),
        use_locking=use_locking,
    )
    np.savez(
        output_path,
        var=var_v.numpy(),
    )


def _inplace_apply_proximal_gradient_descent_e2e_golden(var, alpha, l1, l2, delta, use_locking=False, **kwargs):
    del kwargs
    import os
    import subprocess
    import sys
    import tempfile
    from pathlib import Path

    var_in = _e2e_to_numpy(var)
    out_dtype = var_in.dtype
    var_a = _e2e_promote(_e2e_to_numpy(var))
    alpha_a = _e2e_promote(_e2e_to_numpy(alpha))
    l1_a = _e2e_promote(_e2e_to_numpy(l1))
    l2_a = _e2e_promote(_e2e_to_numpy(l2))
    delta_a = _e2e_promote(_e2e_to_numpy(delta))

    with tempfile.TemporaryDirectory(prefix="inplace_apply_proximal_gradient_descent_e2e_") as temp_dir:
        input_path = Path(temp_dir) / "input.npz"
        output_path = Path(temp_dir) / "output.npz"
        np.savez(
            input_path,
            var=var_a,
            alpha=alpha_a,
            l1=l1_a,
            l2=l2_a,
            delta=delta_a,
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
            ]


def inplace_apply_proximal_gradient_descent_e2e_ref_golden(var, alpha, l1, l2, delta, use_locking=False, **kwargs):
    return _inplace_apply_proximal_gradient_descent_e2e_golden(var, alpha, l1, l2, delta, use_locking, **kwargs)


def inplace_apply_proximal_gradient_descent_e2e_resource_golden(var, alpha, l1, l2, delta, use_locking=False, **kwargs):
    return _inplace_apply_proximal_gradient_descent_e2e_golden(var, alpha, l1, l2, delta, use_locking, **kwargs)


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 4 or sys.argv[1] != "--e2e-tf-worker":
        raise SystemExit(
            "golden is a TTK plugin; direct execution requires --e2e-tf-worker"
        )
    _run_e2e_tf_worker(sys.argv[2], sys.argv[3])
