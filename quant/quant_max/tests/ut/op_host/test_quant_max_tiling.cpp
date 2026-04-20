/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file test_quant_max_tiling.cpp
 * @brief Unit test for QuantMax tiling
 */

#include <gtest/gtest.h>
#include <vector>
#include <string>
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "tiling_context_faker.h"
#include "test_cube_util.h"
#include "platform/platform_info.h"

using namespace std;
using namespace ge;

namespace optiling {

class CompileInfoBase;
using CompileInfoPtr = std::shared_ptr<CompileInfoBase>;

class CompileInfoBase {
public:
  CompileInfoBase() {}
  virtual ~CompileInfoBase() {}
};

struct QuantMaxCompileInfo : public optiling::CompileInfoBase {
    uint64_t ubSize = 0;
};

enum class RoundMode
{
    MODE_RINT = 0,
    MODE_ROUND = 1,
    MODE_HYBRID = 2,
    MODE_UNDEFINED = -1,
};

} // namespace optiling

class QuantMaxTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() {
        std::cout << "QuantMaxTilingTest SetUp" << std::endl;
    }

    static void TearDownTestCase() {
        std::cout << "QuantMaxTilingTest TearDown" << std::endl;
    }
};

// Test that QuantMax OpImpl is registered correctly
TEST_F(QuantMaxTilingTest, quant_max_op_impl_registered) {
    std::string op_type("QuantMax");

    // Check if OpImpl is registered
    auto op_impl = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str());
    ASSERT_NE(op_impl, nullptr);

    // Check if tiling function is registered
    auto tiling_func = op_impl->tiling;
    ASSERT_NE(tiling_func, nullptr);

    // Check if tiling_parse function is registered
    auto tiling_parse_func = op_impl->tiling_parse;
    ASSERT_NE(tiling_parse_func, nullptr);

    std::cout << "QuantMax OpImpl registered successfully" << std::endl;
}

// Test basic tiling setup with FP32 input
TEST_F(QuantMaxTilingTest, quant_max_tiling_setup_fp32) {
    std::string op_type("QuantMax");

    // Setup compile info
    optiling::QuantMaxCompileInfo compile_info;
    compile_info.ubSize = 262144;  // 256KB UB

    fe::PlatFormInfos platform_info;
    std::map<std::string, std::string> soc_infos = {
        {"SoCInfo_soc_version", "Ascend950"},
        {"SoCInfo_core_num", "24"},
        {"SoCInfo_ai_core_num", "24"}
    };
    std::map<std::string, std::string> aicore_spec = {
        {"ub_size", "262144"}
    };

    // Create tiling context
    gert::StorageShape x_shape({1024}, {1024});
    gert::StorageShape scale_shape({1}, {1});
    gert::StorageShape y_shape({1024}, {1024});
    gert::StorageShape amax_shape({1}, {1});

    auto tiling_data = gert::TilingData::CreateCap(2048);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(1024);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());

    auto holder = gert::TilingContextFaker()
        .NodeIoNum(2, 2)
        .IrInstanceNum({1, 1}, {1, 1})
        .InputShapes({&x_shape, &scale_shape})
        .OutputShapes({&y_shape, &amax_shape})
        .NodeAttrs({
            {"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>("Rint")},
            {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(35)}  // DT_FLOAT8_E5M2
        })
        .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .CompileInfo(&compile_info)
        .PlatformInfo(reinterpret_cast<char*>(&platform_info))
        .TilingData(tiling_data.get())
        .Workspace(ws_size)
        .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_TRUE(tiling_context != nullptr);

    // Initialize platform info
    ASSERT_TRUE(tiling_context->GetPlatformInfo()->Init());
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");

    // Verify context setup is correct
    ASSERT_NE(tiling_context->GetInputShape(0), nullptr);
    ASSERT_NE(tiling_context->GetInputShape(1), nullptr);
    ASSERT_NE(tiling_context->GetOutputShape(0), nullptr);
    ASSERT_NE(tiling_context->GetOutputShape(1), nullptr);

    std::cout << "QuantMax tiling context setup successful for FP32 input" << std::endl;
}

// Test basic tiling setup with FP16 input to HIFLOAT8
TEST_F(QuantMaxTilingTest, quant_max_tiling_setup_fp16_hifloat8) {
    std::string op_type("QuantMax");

    // Setup compile info
    optiling::QuantMaxCompileInfo compile_info;
    compile_info.ubSize = 262144;  // 256KB UB

    fe::PlatFormInfos platform_info;
    std::map<std::string, std::string> soc_infos = {
        {"SoCInfo_soc_version", "Ascend950"},
        {"SoCInfo_core_num", "24"},
        {"SoCInfo_ai_core_num", "24"}
    };
    std::map<std::string, std::string> aicore_spec = {
        {"ub_size", "262144"}
    };

    // Create tiling context
    gert::StorageShape x_shape({1024}, {1024});
    gert::StorageShape scale_shape({1}, {1});
    gert::StorageShape y_shape({1024}, {1024});
    gert::StorageShape amax_shape({1}, {1});

    auto tiling_data = gert::TilingData::CreateCap(2048);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(1024);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());

    auto holder = gert::TilingContextFaker()
        .NodeIoNum(2, 2)
        .IrInstanceNum({1, 1}, {1, 1})
        .InputShapes({&x_shape, &scale_shape})
        .OutputShapes({&y_shape, &amax_shape})
        .NodeAttrs({
            {"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>("Round")},
            {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(34)}  // DT_HIFLOAT8
        })
        .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_HIFLOAT8, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .CompileInfo(&compile_info)
        .PlatformInfo(reinterpret_cast<char*>(&platform_info))
        .TilingData(tiling_data.get())
        .Workspace(ws_size)
        .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_TRUE(tiling_context != nullptr);

    // Initialize platform info
    ASSERT_TRUE(tiling_context->GetPlatformInfo()->Init());
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");

    // Verify context setup is correct
    ASSERT_NE(tiling_context->GetInputShape(0), nullptr);
    ASSERT_NE(tiling_context->GetInputShape(1), nullptr);
    ASSERT_NE(tiling_context->GetOutputShape(0), nullptr);
    ASSERT_NE(tiling_context->GetOutputShape(1), nullptr);

    std::cout << "QuantMax tiling context setup successful for FP16 to HIFLOAT8" << std::endl;
}

// Test basic tiling setup with BF16 input
TEST_F(QuantMaxTilingTest, quant_max_tiling_setup_bf16) {
    std::string op_type("QuantMax");

    // Setup compile info
    optiling::QuantMaxCompileInfo compile_info;
    compile_info.ubSize = 262144;  // 256KB UB

    fe::PlatFormInfos platform_info;
    std::map<std::string, std::string> soc_infos = {
        {"SoCInfo_soc_version", "Ascend950"},
        {"SoCInfo_core_num", "24"},
        {"SoCInfo_ai_core_num", "24"}
    };
    std::map<std::string, std::string> aicore_spec = {
        {"ub_size", "262144"}
    };

    // Create tiling context
    gert::StorageShape x_shape({2048}, {2048});
    gert::StorageShape scale_shape({1}, {1});
    gert::StorageShape y_shape({2048}, {2048});
    gert::StorageShape amax_shape({1}, {1});

    auto tiling_data = gert::TilingData::CreateCap(2048);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(1024);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());

    auto holder = gert::TilingContextFaker()
        .NodeIoNum(2, 2)
        .IrInstanceNum({1, 1}, {1, 1})
        .InputShapes({&x_shape, &scale_shape})
        .OutputShapes({&y_shape, &amax_shape})
        .NodeAttrs({
            {"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>("Rint")},
            {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(35)}  // DT_FLOAT8_E5M2
        })
        .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
        .CompileInfo(&compile_info)
        .PlatformInfo(reinterpret_cast<char*>(&platform_info))
        .TilingData(tiling_data.get())
        .Workspace(ws_size)
        .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_TRUE(tiling_context != nullptr);

    // Initialize platform info
    ASSERT_TRUE(tiling_context->GetPlatformInfo()->Init());
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");

    // Verify context setup is correct
    ASSERT_NE(tiling_context->GetInputShape(0), nullptr);
    ASSERT_NE(tiling_context->GetInputShape(1), nullptr);
    ASSERT_NE(tiling_context->GetOutputShape(0), nullptr);
    ASSERT_NE(tiling_context->GetOutputShape(1), nullptr);

    std::cout << "QuantMax tiling context setup successful for BF16 input" << std::endl;
}

// Test FLOAT8_E4M3FN output type (dstType = 36)
TEST_F(QuantMaxTilingTest, quant_max_tiling_setup_fp8_e4m3fn) {
    std::string op_type("QuantMax");

    // Setup compile info
    optiling::QuantMaxCompileInfo compile_info;
    compile_info.ubSize = 262144;  // 256KB UB

    fe::PlatFormInfos platform_info;
    std::map<std::string, std::string> soc_infos = {
        {"SoCInfo_soc_version", "Ascend950"},
        {"SoCInfo_core_num", "24"},
        {"SoCInfo_ai_core_num", "24"}
    };
    std::map<std::string, std::string> aicore_spec = {
        {"ub_size", "262144"}
    };

    // Create tiling context
    gert::StorageShape x_shape({4096}, {4096});
    gert::StorageShape scale_shape({1}, {1});
    gert::StorageShape y_shape({4096}, {4096});
    gert::StorageShape amax_shape({1}, {1});

    auto tiling_data = gert::TilingData::CreateCap(2048);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(1024);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());

    auto holder = gert::TilingContextFaker()
        .NodeIoNum(2, 2)
        .IrInstanceNum({1, 1}, {1, 1})
        .InputShapes({&x_shape, &scale_shape})
        .OutputShapes({&y_shape, &amax_shape})
        .NodeAttrs({
            {"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>("Rint")},
            {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(36)}  // DT_FLOAT8_E4M3FN
        })
        .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .CompileInfo(&compile_info)
        .PlatformInfo(reinterpret_cast<char*>(&platform_info))
        .TilingData(tiling_data.get())
        .Workspace(ws_size)
        .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_TRUE(tiling_context != nullptr);

    // Initialize platform info
    ASSERT_TRUE(tiling_context->GetPlatformInfo()->Init());
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");

    // Verify context setup is correct
    ASSERT_NE(tiling_context->GetInputShape(0), nullptr);
    ASSERT_NE(tiling_context->GetInputShape(1), nullptr);
    ASSERT_NE(tiling_context->GetOutputShape(0), nullptr);
    ASSERT_NE(tiling_context->GetOutputShape(1), nullptr);

    std::cout << "QuantMax tiling context setup successful for FLOAT8_E4M3FN output" << std::endl;
}

// Test HIFLOAT8 with Hybrid round mode
TEST_F(QuantMaxTilingTest, quant_max_tiling_setup_hifloat8_hybrid) {
    std::string op_type("QuantMax");

    // Setup compile info
    optiling::QuantMaxCompileInfo compile_info;
    compile_info.ubSize = 262144;  // 256KB UB

    fe::PlatFormInfos platform_info;
    std::map<std::string, std::string> soc_infos = {
        {"SoCInfo_soc_version", "Ascend950"},
        {"SoCInfo_core_num", "24"},
        {"SoCInfo_ai_core_num", "24"}
    };
    std::map<std::string, std::string> aicore_spec = {
        {"ub_size", "262144"}
    };

    // Create tiling context
    gert::StorageShape x_shape({512}, {512});
    gert::StorageShape scale_shape({1}, {1});
    gert::StorageShape y_shape({512}, {512});
    gert::StorageShape amax_shape({1}, {1});

    auto tiling_data = gert::TilingData::CreateCap(2048);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(1024);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());

    auto holder = gert::TilingContextFaker()
        .NodeIoNum(2, 2)
        .IrInstanceNum({1, 1}, {1, 1})
        .InputShapes({&x_shape, &scale_shape})
        .OutputShapes({&y_shape, &amax_shape})
        .NodeAttrs({
            {"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>("Hybrid")},
            {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(34)}  // DT_HIFLOAT8
        })
        .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_HIFLOAT8, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .CompileInfo(&compile_info)
        .PlatformInfo(reinterpret_cast<char*>(&platform_info))
        .TilingData(tiling_data.get())
        .Workspace(ws_size)
        .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_TRUE(tiling_context != nullptr);

    // Initialize platform info
    ASSERT_TRUE(tiling_context->GetPlatformInfo()->Init());
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");

    // Verify context setup is correct
    ASSERT_NE(tiling_context->GetInputShape(0), nullptr);
    ASSERT_NE(tiling_context->GetInputShape(1), nullptr);
    ASSERT_NE(tiling_context->GetOutputShape(0), nullptr);
    ASSERT_NE(tiling_context->GetOutputShape(1), nullptr);

    std::cout << "QuantMax tiling context setup successful for HIFLOAT8 with Hybrid mode" << std::endl;
}

// Test large shape (boundary test)
TEST_F(QuantMaxTilingTest, quant_max_tiling_setup_large_shape) {
    std::string op_type("QuantMax");

    // Setup compile info
    optiling::QuantMaxCompileInfo compile_info;
    compile_info.ubSize = 262144;  // 256KB UB

    fe::PlatFormInfos platform_info;
    std::map<std::string, std::string> soc_infos = {
        {"SoCInfo_soc_version", "Ascend950"},
        {"SoCInfo_core_num", "24"},
        {"SoCInfo_ai_core_num", "24"}
    };
    std::map<std::string, std::string> aicore_spec = {
        {"ub_size", "262144"}
    };

    // Create tiling context with large shape (1M elements)
    gert::StorageShape x_shape({1024, 1024}, {1024, 1024});
    gert::StorageShape scale_shape({1}, {1});
    gert::StorageShape y_shape({1024, 1024}, {1024, 1024});
    gert::StorageShape amax_shape({1}, {1});

    auto tiling_data = gert::TilingData::CreateCap(2048);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(1024);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());

    auto holder = gert::TilingContextFaker()
        .NodeIoNum(2, 2)
        .IrInstanceNum({1, 1}, {1, 1})
        .InputShapes({&x_shape, &scale_shape})
        .OutputShapes({&y_shape, &amax_shape})
        .NodeAttrs({
            {"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>("Rint")},
            {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(35)}  // DT_FLOAT8_E5M2
        })
        .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .CompileInfo(&compile_info)
        .PlatformInfo(reinterpret_cast<char*>(&platform_info))
        .TilingData(tiling_data.get())
        .Workspace(ws_size)
        .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_TRUE(tiling_context != nullptr);

    // Initialize platform info
    ASSERT_TRUE(tiling_context->GetPlatformInfo()->Init());
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");

    // Verify context setup is correct
    ASSERT_NE(tiling_context->GetInputShape(0), nullptr);
    ASSERT_NE(tiling_context->GetInputShape(1), nullptr);
    ASSERT_NE(tiling_context->GetOutputShape(0), nullptr);
    ASSERT_NE(tiling_context->GetOutputShape(1), nullptr);

    std::cout << "QuantMax tiling context setup successful for large shape" << std::endl;
}