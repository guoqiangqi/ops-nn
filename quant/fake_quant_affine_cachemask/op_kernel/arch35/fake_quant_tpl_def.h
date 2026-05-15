/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * CANN Open Software License Agreement Version 2.0
 */

/*!
 * \file fake_quant_tpl_def.h
 * \brief 本算子私有 TilingKey 常量。复用 quantize_tpl_def 的 mode 编号 (TPL_PER_TENSOR=0
 *        / TPL_PER_CHANNEL=1)，但因为 quantize_tpl_def 中没有 FP16 dtype，本工程在此引入
 *        TPL_FP16=10，避免污染 quantize 头。
 */

#ifndef OPS_FAKE_QUANT_AFFINE_CACHEMASK_OP_KERNEL_ARCH35_FAKE_QUANT_TPL_DEF_H_
#define OPS_FAKE_QUANT_AFFINE_CACHEMASK_OP_KERNEL_ARCH35_FAKE_QUANT_TPL_DEF_H_

// mode (4 bit)
#define FQ_TPL_PER_TENSOR  0
#define FQ_TPL_PER_CHANNEL 1

// dtype 编号（与 quantize_tpl_def 中 INT32=3 / FLOAT=9 兼容；新增 FP16=10）
#define FQ_TPL_INT32 3
#define FQ_TPL_FLOAT 9
#define FQ_TPL_FP16  10

#endif // OPS_FAKE_QUANT_AFFINE_CACHEMASK_OP_KERNEL_ARCH35_FAKE_QUANT_TPL_DEF_H_
