#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS PROGRAM IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import os
import numpy as np

__golden__ = {
    "kernel": {"prod_virial_se_a": "prod_virial_se_a_golden"}
}

# DeepMD-kit TF op imports (lazy load to avoid import-time side effects)
_op_module = None
_dp_tf = None

def _ensure_deepmd_loaded():
    global _op_module, _dp_tf
    if _op_module is not None:
        return
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
    from deepmd.tf.env import op_module, tf as dp_tf
    _op_module = op_module
    _dp_tf = dp_tf


def prod_virial_se_a_golden(net_deriv, in_deriv, rij, nlist, natoms, *, n_a_sel, n_r_sel, **kwargs):
    '''
    Golden function for prod_virial_se_a.
    Uses DeepMD-kit TensorFlow ProdVirialSeA op (competitor interface).

    All the parameters (names and order) follow SE doc prototype definition without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        net_deriv:  np.ndarray, shape=(nframes, nloc * nnei * 4), dtype=float32
        in_deriv:   np.ndarray, shape=(nframes, nloc * nnei * 4 * 3), dtype=float32
        rij:        np.ndarray, shape=(nframes, nloc * nnei * 3), dtype=float32
        nlist:      np.ndarray, shape=(nframes, nloc * nnei), dtype=int32
        natoms:     np.ndarray, shape=(2+ntypes,), dtype=int32
        n_a_sel:    int, SE-A 选择的邻居数
        n_r_sel:    int, SE-R 选择的邻居数
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        virial:       np.ndarray, shape=(nframes, 9), dtype=float32
        atom_virial:  np.ndarray, shape=(nframes, nall * 9), dtype=float32
    '''
    _ensure_deepmd_loaded()

    with _dp_tf.compat.v1.Graph().as_default():
        net_deriv_t = _dp_tf.constant(net_deriv.astype(np.float32), dtype=_dp_tf.float32)
        in_deriv_t = _dp_tf.constant(in_deriv.astype(np.float32), dtype=_dp_tf.float32)
        rij_t = _dp_tf.constant(rij.astype(np.float32), dtype=_dp_tf.float32)
        nlist_t = _dp_tf.constant(nlist, dtype=_dp_tf.int32)
        natoms_t = _dp_tf.constant(natoms, dtype=_dp_tf.int32)

        virial_t, atom_virial_t = _op_module.prod_virial_se_a(
            net_deriv_t, in_deriv_t, rij_t, nlist_t, natoms_t,
            n_a_sel=n_a_sel, n_r_sel=n_r_sel
        )

        with _dp_tf.compat.v1.Session() as sess:
            virial, atom_virial = sess.run([virial_t, atom_virial_t])

    return virial.astype(np.float32), atom_virial.astype(np.float32)
