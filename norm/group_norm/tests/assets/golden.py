#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import numpy as np


__spec__ = {
    "group_norm": "GroupNormTestSpec",
    "aclnnGroupNorm": "AclnnGroupNormTestSpec",
}


def _numpy_group_norm(x, gamma, beta, num_groups, eps):
    input_dtype = x.dtype
    work = x.astype(np.float32)
    n, c = work.shape[:2]
    if work.size == 0:
        return [
            x.copy(),
            np.zeros((n, int(num_groups)), dtype=input_dtype),
            np.full((n, int(num_groups)), np.nan, dtype=input_dtype),
        ]
    grouped = work.reshape(n, int(num_groups), -1)
    mean = grouped.mean(axis=-1)
    variance = grouped.var(axis=-1)
    rstd = np.reciprocal(np.sqrt(variance + np.float32(eps)))
    normalized = ((grouped - mean[..., None]) * rstd[..., None]).reshape(work.shape)

    affine_shape = [1, c] + [1] * (work.ndim - 2)
    gamma_work = (
        np.ones((c,), dtype=np.float32) if gamma is None else gamma.astype(np.float32)
    )
    beta_work = (
        np.zeros((c,), dtype=np.float32) if beta is None else beta.astype(np.float32)
    )
    y = normalized * gamma_work.reshape(affine_shape)
    y += beta_work.reshape(affine_shape)
    return [
        y.astype(input_dtype, copy=False),
        mean.astype(input_dtype, copy=False),
        rstd.astype(input_dtype, copy=False),
    ]


class GroupNormTestSpec:
    @staticmethod
    def golden(
        x,
        gamma,
        beta,
        *,
        num_groups,
        data_format="NHWC",
        eps=1e-5,
        is_training=True,
        **kwargs,
    ):
        del data_format, is_training, kwargs
        return _numpy_group_norm(x, gamma, beta, num_groups, eps)


class AclnnGroupNormTestSpec:
    @staticmethod
    def golden(
        self, gamma, beta, N, C, HxW, group, eps, out, meanOut, rstdOut, **kwargs
    ):
        del C, HxW, out, meanOut, rstdOut, kwargs
        import torch

        if self.numel() == 0:
            y = self.clone()
            mean = torch.zeros((N, group), dtype=self.dtype, device=self.device)
            rstd = torch.full(
                (N, group), float("nan"), dtype=self.dtype, device=self.device
            )
            return [y, mean, rstd]

        work = self.to(torch.float32)
        grouped = work.reshape(N, group, -1)
        mean = grouped.mean(dim=-1)
        variance = grouped.var(dim=-1, unbiased=False)
        rstd = torch.rsqrt(variance + float(eps))
        normalized = ((grouped - mean.unsqueeze(-1)) * rstd.unsqueeze(-1)).reshape(
            self.shape
        )

        affine_shape = [1, self.shape[1]] + [1] * (self.dim() - 2)
        if gamma is None:
            gamma_work = torch.ones(
                self.shape[1], dtype=torch.float32, device=self.device
            )
        else:
            gamma_work = gamma.to(torch.float32)
        if beta is None:
            beta_work = torch.zeros(
                self.shape[1], dtype=torch.float32, device=self.device
            )
        else:
            beta_work = beta.to(torch.float32)

        y = normalized * gamma_work.reshape(affine_shape) + beta_work.reshape(
            affine_shape
        )
        return [y.to(self.dtype), mean.to(self.dtype), rstd.to(self.dtype)]
