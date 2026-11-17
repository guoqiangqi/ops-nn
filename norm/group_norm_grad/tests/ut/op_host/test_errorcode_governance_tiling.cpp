/**
 * 错误码整改批量验证 UT：跨算子强制触发原"不可达"失败路径
 * 机制：PlatFormInfos mock（CORE_NUM/UB_SIZE 置零、SoC 伪装非 regbase）+ 非法 shape/dtype 直接调注册的 tiling 函数
 * 覆盖：#13499/#13500/#13518/#13519(rms mx 平台) #13622(rms v2 SoC) #10021(instance_norm SoC)
 *       #2369/#2374/#2377(batch_norm_v3)
 */
#include <iostream>
#include <vector>
#include <map>
#include <gtest/gtest.h>
#include "log/log.h"
#include "ut_op_util.h"
#include "platform/platform_infos_def.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "infershape_test_util.h"
#include "array_ops.h"
#include "ut_op_common.h"
#include "../../../norm/rms_norm_dynamic_mx_quant/op_graph/rms_norm_dynamic_mx_quant_proto.h"
#include "../../../norm/rms_norm_quant_v2/op_graph/rms_norm_quant_v2_proto.h"

using namespace std;
using namespace ge;
using namespace ut_util;

namespace {
string MakePlatform(const char *coreNum, const char *ubSize, const char *socVersion)
{
    string core = (coreNum == nullptr) ? "64" : coreNum;
    string ub = (ubSize == nullptr) ? "245760" : ubSize;
    string soc = (socVersion == nullptr) ? "" : string(", \"socVersion\": \"") + socVersion + "\"";
    return R"({
       "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                         "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                         "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                         "UB_SIZE": )" + ub + R"(, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                         "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                         "CORE_NUM": )" + core + soc + R"(}
                         })";
}

void InitPlatform(const string &compileInfo, fe::PlatFormInfos &platformInfo)
{
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compileInfo.c_str(), soc_infos, aicore_spec, intrinsics);
    platformInfo.Init();
}
} // namespace

// ===== rms_norm_dynamic_mx_quant：平台查询失败（正常设备不可达，mock 置零强制触发）=====
static void RmsMxParseCase(const string &compileInfo)
{
    fe::PlatFormInfos platform_info;
    InitPlatform(compileInfo, platform_info);
    struct RmsMxDummyCompileInfo { int64_t coreNum = 64; int64_t ubSize = 245760; } compile_info;
    std::string op_type("RmsNormDynamicMxQuant");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto parse = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char *>(compileInfo.c_str()),
                                      const_cast<void *>(static_cast<const void *>(&platform_info))})
                             .Outputs({&compile_info})
                             .Build();
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compileInfo.c_str(), soc_infos, aicore_spec, intrinsics);
    auto *pf = kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo();
    pf->SetPlatformRes("SoCInfo", soc_infos);
    pf->SetPlatformRes("AICoreSpec", aicore_spec);
    pf->SetCoreNumByCoreType("AICore");
    pf->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    EXPECT_NE(parse(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
}

TEST(ErrorCodeGovernance, RmsMx_TilingPrepare_core_num_zero_13518)
{
    RmsMxParseCase(MakePlatform("0", nullptr, nullptr));
}

TEST(ErrorCodeGovernance, RmsMx_TilingPrepare_ub_size_zero_13519)
{
    RmsMxParseCase(MakePlatform(nullptr, "0", nullptr));
}

static void RmsMxTilingCase(const string &compileInfo)
{
    gert::StorageShape x_shape = {{1024}, {1024}};
    gert::StorageShape gamma_shape = {{1024}, {1024}};
    gert::StorageShape y_shape = {{1024}, {1024}};
    gert::StorageShape mxscale_shape = {{16, 2}, {16, 2}};
    fe::PlatFormInfos platform_info;
    InitPlatform(compileInfo, platform_info);
    struct RmsMxDummyCompileInfo { int64_t coreNum = 64; int64_t ubSize = 245760; } compile_info;
    std::string op_type("RmsNormDynamicMxQuant");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto param = gert::TilingData::CreateCap(4096);
    auto ws_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector *>(ws_holder.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&x_shape, &gamma_shape})
                      .OutputShapes({&y_shape, &mxscale_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char *>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6f)},
                                  {"scale_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                  {"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>("rint")},
                                  {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(40)},
                                  {"output_rstd", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    auto *ctx = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx->GetPlatformInfo(), nullptr);
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compileInfo.c_str(), soc_infos, aicore_spec, intrinsics);
    auto *pf = ctx->GetPlatformInfo();
    pf->SetPlatformRes("SoCInfo", soc_infos);
    pf->SetPlatformRes("AICoreSpec", aicore_spec);
    pf->SetCoreNumByCoreType("AICore");
    pf->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    EXPECT_NE(tiling(ctx), ge::GRAPH_SUCCESS);
}

TEST(ErrorCodeGovernance, RmsMx_Tiling_core_num_zero_13499)
{
    RmsMxTilingCase(MakePlatform("0", nullptr, nullptr));
}

TEST(ErrorCodeGovernance, RmsMx_Tiling_ub_size_zero_13500)
{
    RmsMxTilingCase(MakePlatform(nullptr, "0", nullptr));
}

// ===== SoC 不支持（伪装非 regbase SoC）=====
TEST(ErrorCodeGovernance, RmsQuantV2_Tiling_soc_not_supported_13622)
{
    gert::StorageShape x_shape = {{1024}, {1024}};
    gert::StorageShape y_shape = {{1024}, {1024}};
    string compile_info = MakePlatform("64", "245760", "Ascend910B");
    fe::PlatFormInfos platform_info;
    InitPlatform(compile_info, platform_info);
    struct DummyCompileInfo { int64_t dummy = 0; } compile_info_dummy;
    std::string op_type("RmsNormQuantV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto param = gert::TilingData::CreateCap(4096);
    auto ws_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector *>(ws_holder.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes({&y_shape})
                      .CompileInfo(&compile_info_dummy)
                      .PlatformInfo(reinterpret_cast<char *>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    auto *ctx = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx, nullptr);
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info.c_str(), soc_infos, aicore_spec, intrinsics);
    ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    EXPECT_NE(tiling(ctx), ge::GRAPH_SUCCESS);
}

TEST(ErrorCodeGovernance, InstanceNorm_Tiling_soc_not_supported_10021)
{
    gert::StorageShape x_shape = {{2, 4, 8, 8}, {2, 4, 8, 8}};
    gert::StorageShape y_shape = {{2, 4, 8, 8}, {2, 4, 8, 8}};
    string compile_info = MakePlatform("64", "245760", "Ascend910B");
    fe::PlatFormInfos platform_info;
    InitPlatform(compile_info, platform_info);
    struct DummyCompileInfo { int64_t dummy = 0; } compile_info_dummy;
    std::string op_type("InstanceNorm");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto param = gert::TilingData::CreateCap(4096);
    auto ws_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector *>(ws_holder.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes({&y_shape})
                      .CompileInfo(&compile_info_dummy)
                      .PlatformInfo(reinterpret_cast<char *>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    auto *ctx = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx, nullptr);
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info.c_str(), soc_infos, aicore_spec, intrinsics);
    ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    EXPECT_NE(tiling(ctx), ge::GRAPH_SUCCESS);
}

// ===== batch_norm_v3 =====
static void BnV3TilingCase(const string &compileInfo, gert::StorageShape xShape, ge::DataType xDtype)
{
    gert::StorageShape c_shape = {{64}, {64}};
    gert::StorageShape out_shape = {{2, 64, 4, 4}, {2, 64, 4, 4}};
    fe::PlatFormInfos platform_info;
    InitPlatform(compileInfo, platform_info);
    struct BnV3DummyCompileInfo { int64_t dummy = 0; } compile_info_dummy;
    std::string op_type("BatchNormV3");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto param = gert::TilingData::CreateCap(8192);
    auto ws_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector *>(ws_holder.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(5, 5)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&xShape, &c_shape, &c_shape, &c_shape, &c_shape})
                      .OutputShapes({&out_shape, &c_shape, &c_shape, &c_shape, &c_shape})
                      .CompileInfo(&compile_info_dummy)
                      .PlatformInfo(reinterpret_cast<char *>(&platform_info))
                      .NodeInputTd(0, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(4, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-5f)},
                                  {"momentum", Ops::NN::AnyValue::CreateFrom<float>(0.1f)},
                                  {"is_training", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCHW")}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    auto *ctx = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx, nullptr);
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compileInfo.c_str(), soc_infos, aicore_spec, intrinsics);
    ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    EXPECT_NE(tiling(ctx), ge::GRAPH_SUCCESS);
}

TEST(ErrorCodeGovernance, BnV3_Tiling_core_num_zero_2369)
{
    gert::StorageShape x_shape = {{2, 64, 4, 4}, {2, 64, 4, 4}};
    BnV3TilingCase(MakePlatform("0", nullptr, "Ascend950"), x_shape, ge::DT_FLOAT16);
}

TEST(ErrorCodeGovernance, BnV3_Tiling_x_zero_dim_2374)
{
    gert::StorageShape x_shape = {{2, 0, 4, 4}, {2, 0, 4, 4}}; // 含 0 维，违反全正约束
    BnV3TilingCase(MakePlatform(nullptr, nullptr, "Ascend950"), x_shape, ge::DT_FLOAT16);
}

TEST(ErrorCodeGovernance, BnV3_Tiling_bad_x_dtype_2377)
{
    gert::StorageShape x_shape = {{2, 64, 4, 4}, {2, 64, 4, 4}};
    BnV3TilingCase(MakePlatform(nullptr, nullptr, "Ascend950"), x_shape, ge::DT_INT32); // dtype 不在支持集
}


// ===== infershape 类（op-desc 直调，绕过 aclnn L2）=====
TEST(ErrorCodeGovernance, RmsMx_InferShape_x_rank_8_13530)
{
    ge::op::RmsNormDynamicMxQuant op;
    op.UpdateInputDesc("x", create_desc({2, 2, 2, 2, 2, 2, 2, 2}, ge::DT_BF16)); // rank=8 违反 [1,7]
    op.UpdateInputDesc("gamma", create_desc({128}, ge::DT_BF16));
    op.UpdateInputDesc("beta", create_desc({128}, ge::DT_BF16));
    op.SetAttr("epsilon", 1e-6f);
    op.SetAttr("scale_alg", static_cast<int64_t>(0));
    op.SetAttr("round_mode", std::string("rint"));
    op.SetAttr("dst_type", static_cast<int64_t>(40));
    op.SetAttr("output_rstd", false);
    Runtime2TestParam param{{"epsilon", "scale_alg", "round_mode", "dst_type", "output_rstd"}};
    EXPECT_NE(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
}

TEST(ErrorCodeGovernance, RmsV2_InferDataType_dst_type_99_13621)
{
    ge::op::RmsNormQuantV2 op;
    op.UpdateInputDesc("x", create_desc({32, 128}, ge::DT_BF16));
    op.UpdateInputDesc("gamma", create_desc({128}, ge::DT_BF16));
    op.UpdateInputDesc("scales1", create_desc({1}, ge::DT_FLOAT));
    op.SetAttr("dst_type", static_cast<int64_t>(99)); // 非法属性值
    op.SetAttr("epsilon", 1e-6f);
    op.SetAttr("div_mode", true);
    Runtime2TestParam param{{"dst_type", "epsilon", "div_mode"}};
    EXPECT_NE(InferDataTypeTest(op, param), ge::GRAPH_SUCCESS);
}

TEST(ErrorCodeGovernance, RmsV2_InferShape_rank9_empty_13617)
{
    ge::op::RmsNormQuantV2 op;
    // 9 维且含 0 维：进空 shape 分支后 rank>8 违反
    op.UpdateInputDesc("x", create_desc({0, 1, 1, 1, 1, 1, 1, 1, 1}, ge::DT_BF16));
    op.UpdateInputDesc("gamma", create_desc({1}, ge::DT_BF16));
    op.UpdateInputDesc("scales1", create_desc({1}, ge::DT_FLOAT));
    op.SetAttr("dst_type", static_cast<int32_t>(1));
    op.SetAttr("epsilon", 1e-6f);
    Runtime2TestParam param{{"dst_type", "epsilon"}};
    EXPECT_NE(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
}
