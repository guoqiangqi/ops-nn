"""Export TF ApplyFtrl intermediate values to npy files."""

import os, sys, pickle, subprocess
import numpy as np

_PY = sys.executable
_ENV = dict(os.environ)
_ENV.pop("TTK_RUNTIME_SHAPE_AGNOSTIC_OPS", None)
_ENV.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
_ENV.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

_SUBPROC_SCRIPT = r'''
import sys, os, pickle, numpy as np
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
import tensorflow as tf; tf.compat.v1.disable_eager_execution()

def to_scalar(x):
    arr = np.asarray(x)
    return float(arr.item()) if arr.size == 1 else float(arr.flat[0])

raw = sys.stdin.buffer.read()
args, kwargs = pickle.loads(raw)
var, accum, linear, grad, lr, l1, l2, lr_power = args

# All inputs are already float32
lr_s = to_scalar(lr)
l1_s = to_scalar(l1)
l2_s = to_scalar(l2)
lr_power_s = to_scalar(lr_power)
neg_lr_power = -lr_power_s

# Step 1: accum_new = accum + grad^2
gs = grad * grad
accum_new = accum + gs

# Step 2: pow_new = accum_new ^ (-lr_power), pow_old = accum ^ (-lr_power)
pow_new = np.power(accum_new.astype(np.float32), np.float32(neg_lr_power)).astype(np.float32)
pow_old = np.power(accum.astype(np.float32), np.float32(neg_lr_power)).astype(np.float32)

# Step 3: delta = pow_new - pow_old
delta = (pow_new - pow_old).astype(np.float32)

# Step 4: sigma = delta / lr
sigma = (delta / np.float32(lr_s)).astype(np.float32)

# Step 5: sigma_var = sigma * var
sigma_var = (sigma * var).astype(np.float32)

# Step 6: tmp = grad - sigma_var
tmp = (grad - sigma_var).astype(np.float32)

# Step 7: linear_new = linear + tmp
linear_new = (linear + tmp).astype(np.float32)

# Step 8: quadratic
quad = (pow_new / np.float32(lr_s) + np.float32(2 * l2_s)).astype(np.float32)
eff_l1 = l1_s

# Step 9: var_out
sign_ln = np.sign(linear_new)
x = (np.float32(eff_l1) * sign_ln.astype(np.float32) - linear_new).astype(np.float32)
var_out = (x / quad).astype(np.float32)
mask = np.abs(linear_new) > np.float32(eff_l1)
var_out = np.where(mask, var_out, np.float32(0.0)).astype(np.float32)

# Also run TF ApplyFtrl to get the actual golden
g = tf.compat.v1.Graph()
with g.as_default():
    v = tf.compat.v1.Variable(var, dtype=tf.float32, use_resource=False)
    a = tf.compat.v1.Variable(accum, dtype=tf.float32, use_resource=False)
    l = tf.compat.v1.Variable(linear, dtype=tf.float32, use_resource=False)
    gd = tf.compat.v1.constant(grad, dtype=tf.float32)
    var_op = tf.raw_ops.ApplyFtrl(
        var=v, accum=a, linear=l, grad=gd,
        lr=tf.constant(lr_s, dtype=tf.float32),
        l1=tf.constant(l1_s, dtype=tf.float32),
        l2=tf.constant(l2_s, dtype=tf.float32),
        lr_power=tf.constant(lr_power_s, dtype=tf.float32),
        use_locking=False)
    init = tf.compat.v1.global_variables_initializer()
    with tf.compat.v1.Session() as sess:
        sess.run(init)
        tf_var = sess.run(var_op)
        tf_accum = sess.run(a)
        tf_linear = sess.run(l)

result = {
    'inputs': {'var': var, 'accum': accum, 'linear': linear, 'grad': grad,
               'lr': lr_s, 'l1': l1_s, 'l2': l2_s, 'lr_power': lr_power_s},
    'intermediates': {
        'accum_new': accum_new, 'pow_new': pow_new, 'pow_old': pow_old,
        'delta': delta, 'sigma': sigma, 'sigma_var': sigma_var,
        'tmp': tmp, 'linear_new': linear_new, 'quad': quad,
        'x': x, 'var_out': var_out
    },
    'tf_golden': {'var': tf_var, 'accum': tf_accum, 'linear': tf_linear},
}
sys.stdout.buffer.write(pickle.dumps(result))
sys.stdout.buffer.flush()
'''


def export_tf_intermediates(input_npy_dir, output_dir, prefix='aclnnInplaceApplyFtrl_L1_417'):
    inputs = [np.load(f'{input_npy_dir}/{prefix}_dyn_input_{i}.npy') for i in range(8)]
    var = inputs[0].astype(np.float32).reshape(-1)
    accum = inputs[1].astype(np.float32).reshape(-1)
    linear = inputs[2].astype(np.float32).reshape(-1)
    grad = inputs[3].astype(np.float32).reshape(-1)
    lr = np.asarray(inputs[4]).astype(np.float32)
    l1 = np.asarray(inputs[5]).astype(np.float32)
    l2 = np.asarray(inputs[6]).astype(np.float32)
    lr_power = np.asarray(inputs[7]).astype(np.float32)

    payload = pickle.dumps(
        ((var, accum, linear, grad, lr, l1, l2, lr_power),
         {}))
    proc = subprocess.run(
        [_PY, "-c", _SUBPROC_SCRIPT],
        input=payload, capture_output=True, env=_ENV, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(f"TF subprocess failed: {proc.stderr.decode('utf-8', errors='replace')[-500:]}")
    result = pickle.loads(proc.stdout)

    os.makedirs(output_dir, exist_ok=True)
    for name, arr in result['intermediates'].items():
        np.save(f'{output_dir}/tf_{name}.npy', arr)
    for name, arr in result['tf_golden'].items():
        np.save(f'{output_dir}/tf_golden_{name}.npy', arr)
    for name, val in result['inputs'].items():
        if isinstance(val, float):
            with open(f'{output_dir}/tf_input_{name}.txt', 'w') as f:
                f.write(f'{val}\n')

    print(f'TF intermediates saved to {output_dir}/')
    for name, arr in result['intermediates'].items():
        print(f'  tf_{name}: dtype={arr.dtype}, shape={arr.shape}')
    print(f'TF golden:')
    for name, arr in result['tf_golden'].items():
        print(f'  tf_golden_{name}: dtype={arr.dtype}, shape={arr.shape}')
    return result


if __name__ == '__main__':
    input_dir = sys.argv[1] if len(sys.argv) > 1 else '/tmp/l1_417_default_fixed'
    output_dir = sys.argv[2] if len(sys.argv) > 2 else '/tmp/l1_417_tf_intermediates'
    prefix = sys.argv[3] if len(sys.argv) > 3 else 'aclnnInplaceApplyFtrl_L1_417'
    export_tf_intermediates(input_dir, output_dir, prefix)
