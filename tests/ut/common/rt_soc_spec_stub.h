/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details.
 * You should not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file rt_soc_spec_stub.h
 * \brief op_graph UT 的 rtGetSocSpec 确定性桩控制接口（实现位于 tests/ut/op_graph/stub/rt_soc_spec_stub.cpp，
 *        仅链接进 nn_op_graph_ut 可执行文件）。默认查询失败，与 UT 无设备环境一致；测试按需设置
 *        NpuArch 返回值，驱动经 IsDav3510Arch()/rtGetSocSpec 的平台门禁（融合规则 arch 判断）。
 */

#ifndef NN_TESTS_UT_COMMON_RT_SOC_SPEC_STUB_H_
#define NN_TESTS_UT_COMMON_RT_SOC_SPEC_STUB_H_

namespace ut {
/*
 * 设置 ("version", "NpuArch") 查询的返回值：非空（如 "3510"、"2201"）时查询成功并返回该值；
 * 传空串或 nullptr 表示查询失败。其他 label/key 一律按查询失败处理。
 */
void SetUtNpuArch(const char *arch);
} // namespace ut

#endif // NN_TESTS_UT_COMMON_RT_SOC_SPEC_STUB_H_
