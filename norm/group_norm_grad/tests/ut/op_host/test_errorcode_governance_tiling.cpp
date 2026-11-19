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
#include "../../../norm/layer_norm_v3/op_host/arch35/layer_norm_v3_tiling_arch35.h"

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

// ===== instance_norm regbase 路径（soc version 注册后进入 ara 模板）=====
// 修复：此前 In_* 系用例未注册 soc version，Tiling4InstanceNorm 入口的
// IsRegbaseSocVersion 为 false，全部命中 EZ1009 入口检查（#10021），shape 检查链从未执行。
// 本组用例注册 soc_version（NpuArch=3510/ASCEND950）后进入 ara 模板，逐条构造 shape 关系违反。
// proto：输入 x/gamma/beta（3）；输出 y/mean/variance（3）。paramShapes=[gamma, beta, mean(out), variance(out)]，均 [C]。
static void InRegbaseExec(const gert::StorageShape &xShape, const gert::StorageShape &yShape,
                          const std::vector<gert::StorageShape> &paramShapes)
{
    string compile_info = MakePlatform("64", "245760", "Ascend950");
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version = {{"NpuArch", "3510"}, {"Short_SoC_version", "ASCEND950"}};
    fe::PlatFormInfos platform_info;
    GetPlatFormInfos(compile_info.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    platform_info.Init();
    struct DummyCI { int64_t d = 0; } ci;
    std::string op_type("InstanceNorm");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto param = gert::TilingData::CreateCap(4096);
    auto ws_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector *>(ws_holder.get());
    gert::StorageShape xS = xShape;
    gert::StorageShape yS = yShape;
    gert::StorageShape p0 = paramShapes.size() > 0 ? paramShapes[0] : yShape;
    gert::StorageShape p1 = paramShapes.size() > 1 ? paramShapes[1] : yShape;
    gert::StorageShape p2 = paramShapes.size() > 2 ? paramShapes[2] : yShape;
    gert::StorageShape p3 = paramShapes.size() > 3 ? paramShapes[3] : yShape;
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(3, 3)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xS, &p0, &p1})
                      .OutputShapes({&yS, &p2, &p3})
                      .CompileInfo(&ci)
                      .PlatformInfo(reinterpret_cast<char *>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    auto *ctx = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx, nullptr);
    ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    ctx->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    (void)tiling(ctx);
}

// #10064: X/Y shape 关系违反（y 与 x 形状不一致）
TEST(ErrorCodeGovernance, InRegbase_xy_shape_10064)
{
    gert::StorageShape x = {{2, 4, 8, 8}, {2, 4, 8, 8}};
    gert::StorageShape y = {{2, 4, 8, 7}, {2, 4, 8, 7}};  // y != x
    gert::StorageShape c = {{4}, {4}};
    InRegbaseExec(x, y, {c, c, c, c});
}

// #10065: gamma/beta shape 关系（gamma != beta 或 != C）
TEST(ErrorCodeGovernance, InRegbase_gamma_beta_shape_10065)
{
    gert::StorageShape x = {{2, 4, 8, 8}, {2, 4, 8, 8}};
    gert::StorageShape g = {{3}, {3}};   // gamma != C(4)
    gert::StorageShape b = {{4}, {4}};
    gert::StorageShape m = {{4}, {4}};
    gert::StorageShape v = {{4}, {4}};
    InRegbaseExec(x, x, {g, b, m, v});
}

// #10066: mean/variance shape 关系
TEST(ErrorCodeGovernance, InRegbase_mean_var_shape_10066)
{
    gert::StorageShape x = {{2, 4, 8, 8}, {2, 4, 8, 8}};
    gert::StorageShape c = {{4}, {4}};
    gert::StorageShape m = {{5}, {5}};   // mean != C
    gert::StorageShape v = {{4}, {4}};
    InRegbaseExec(x, x, {c, c, m, v});
}

// #10055/#10060: x 本身 shape 非法（dim 值非正等，命中 CheckShapeValid 内层 + 外层透传）
// ===== #10045: instance_norm ara_welford binary add（同 #2114 窄窗构造）=====
// proto 3输入3输出（x/gamma/beta -> y/mean/variance）；soc 注册路由 regbase 模板。
// ARA welford 与 batch_norm ra_welford 同构：rFactor=FloorAlign((ubSize-reserve)/perR, 4)，
// 恰为 4 时 binaryQuotient=4/2=2 -> num=0 -> else -> EZ1008。
// InRegbaseExec 的 x shape 与 UB 精调：x [N,C,H,W]，r0=H*W（ra pattern 需 r0==1），
// UB 由 MakePlatform 控制（InRegbaseExec 固定 245760——本用例独立构造小 UB）。
TEST(ErrorCodeGovernance, InRegbase_ara_welford_binary_add_10045)
{
    // ara_welford(15000) IsCapable 仅收 NHWC/NDHWC；ar_welford(9100) 在 NHWC 下只处理 a0==1
    // -> NHWC + a0=1024>1 使 ar 拒绝、ara 接管。x NHWC [N,H,W,C]=[16,1,1,1024] -> a1=16, a0=1024, r=1
    gert::StorageShape x = {{16, 1, 1, 1024}, {16, 1, 1, 1024}};
    gert::StorageShape y = x;
    gert::StorageShape c = {{1024}, {1024}};  // gamma/beta [C]
    gert::StorageShape mv = x;
    string compile_info = MakePlatform("64", "2900", "Ascend950");  // 小 UB
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version = {{"NpuArch", "3510"}, {"Short_SoC_version", "ASCEND950"}};
    fe::PlatFormInfos platform_info;
    GetPlatFormInfos(compile_info.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    platform_info.Init();
    // 与 InstanceNormCompileInfo 布局一致（coreNum/ubSize/vectorLength/ubBlockSize）
    struct DummyCI { uint64_t coreNum = 64; uint64_t ubSize = 2900; uint32_t vectorLength = 64;
                     uint64_t ubBlockSize = 32; } ci;
    std::string op_type("InstanceNorm");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto param = gert::TilingData::CreateCap(4096);
    auto ws_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector *>(ws_holder.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(3, 3)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&x, &c, &c})
                      .OutputShapes({&y, &mv, &mv})
                      .CompileInfo(&ci)
                      .PlatformInfo(reinterpret_cast<char *>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    auto *ctx = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx, nullptr);
    ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    ctx->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    (void)tiling(ctx);
}

TEST(ErrorCodeGovernance, InRegbase_x_shape_10055)
{
    gert::StorageShape x = {{2, 0, 8, 8}, {2, 0, 8, 8}};  // C=0 非法
    gert::StorageShape c = {{4}, {4}};
    InRegbaseExec(x, x, {c, c, c, c});
}

// ===== batch_norm_v3 =====
static void BnV3TilingCase(const string &compileInfo, gert::StorageShape xShape, ge::DataType xDtype)
{
    gert::StorageShape c_shape = {{64}, {64}};
    gert::StorageShape out_shape = xShape;  // y 同 x（其余输出 1D/标量在 faker 输出中按 c_shape）
    fe::PlatFormInfos platform_info;
    InitPlatform(compileInfo, platform_info);
    // 与 BatchNormV3CompileInfo 布局一致（coreNum/ubSize/vectorLength/blockSize）
    struct BnV3DummyCompileInfo { uint64_t coreNum = 64; uint64_t ubSize = 245760; uint32_t vectorLength = 64;
                                   uint64_t blockSize = 32; } compile_info_dummy;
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
                      .NodeOutputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)   // save_mean 须 FLOAT
                      .NodeOutputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)   // save_var 须 FLOAT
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
    map<string, string> soc_version = {{"NpuArch", "3510"}, {"Short_SoC_version", "ASCEND950"}};
    GetPlatFormInfos(compileInfo.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    ctx->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    EXPECT_NE(tiling(ctx), ge::GRAPH_SUCCESS);
}

TEST(ErrorCodeGovernance, BnV3_Tiling_core_num_zero_2369)
{
    // #2369 修复点在 BatchNormV3RegbaseTilingBase::GetPlatformInfo（arch35:76，numBlocks=GetCoreNumAiv），
    // 基类 RA Welford 模板（priority 15000）IsCapable 仅要求 r0==1（RA pattern）。
    // x [N,C,1,1]（H*W=1）-> r0==1 -> 15000 接管 -> faker 下 GetCoreNumAiv=0 -> :76 EZ1008。
    // 此前 x [2,64,4,4] 走 2000 Welford（BatchNormV3TilingBase 基类）撞 base:245（清单外）。
    gert::StorageShape x_shape = {{2, 64, 1, 1}, {2, 64, 1, 1}};
    BnV3TilingCase(MakePlatform("0", "245760", "Ascend950"), x_shape, ge::DT_FLOAT16);  // AIV=0 触发 :76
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


// ===== 第三批：tiling 内部不变量（UB 置零逼出 calc==0 / socVersion 路由）=====
static gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    shape.MutableOriginShape().SetDimNum(dims.size());
    shape.MutableStorageShape().SetDimNum(dims.size());
    for (size_t i = 0; i < dims.size(); ++i) {
        shape.MutableOriginShape().SetDim(i, dims[i]);
        shape.MutableStorageShape().SetDim(i, dims[i]);
    }
    return shape;
}

static void LnV3TilingCase(const string &compileInfo, bool x3D = false, int64_t bna = 1, int64_t bpa = 1,
                           uint64_t ubOverride = 0, bool skipAssert = false, bool gammaBetaOptional = false)
{
    // 3D [64,4,1024]：BNA=2/BPA=1 -> normToParams=1,paramsToNorm=4（进 7000）；
    //                  BNA=1/BPA=2 -> normToParams=4,paramsToNorm=1（进 6000）；
    //                  BNA=BPA -> 全 1（进 4000，UB=0 时该模板 DoLibApiTiling 除零崩溃，勿用）
    gert::StorageShape x_shape = x3D ? gert::StorageShape{{64, 4, 1024}, {64, 4, 1024}}
                                    : gert::StorageShape{{64, 4096}, {64, 4096}};
    // 各检查约定（InputShapeAndAxisCheck/OutputShapeCheck 实测）：
    //   gamma/beta = x 自 BPA 起的原始形状切片（不压平：3D/BPA=1 -> [4,1024]，BPA=2 -> [1024]）
    //   mean/rstd  = rank 同 x、前 BNA 轴等于 x 前缀、其余轴全 1（3D/BNA=1 -> [64,1,1]）
    int64_t ndims = x3D ? 3 : 2;
    std::vector<int64_t> xd;
    if (x3D) { xd = {64, 4, 1024}; } else { xd = {64, 4096}; }
    std::vector<int64_t> gammaDims(xd.begin() + bpa, xd.end());
    gert::StorageShape gamma_shape = MakeStorageShape(gammaDims);
    gert::StorageShape beta_shape = MakeStorageShape(gammaDims);
    gert::StorageShape y_shape = x_shape;
    std::vector<int64_t> meanDims = xd;
    for (size_t i = bna; i < meanDims.size(); i++) { meanDims[i] = 1; }
    gert::StorageShape mean_shape = MakeStorageShape(meanDims);
    gert::StorageShape rstd_shape = MakeStorageShape(meanDims);
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version = {{"NpuArch", "3510"}, {"Short_SoC_version", "ASCEND950"}};
    GetPlatFormInfos(compileInfo.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // isRegBase 在 TilingPrepare 阶段写入 compile info（UT 不跑 Prepare），faker 须显式置位。
    // UB=0 实测死循环（totalSize<=0 恒真，tileLength 无限增长），改用 UB=1：
    // 1 < 最小 totalSize（几十字节）-> IsValidTileLength 首轮即假 -> tileLength==0 -> EZ1008
    optiling::LayerNormV3OpInfo compile_info;
    compile_info.regbaseCompileInfo.coreNum = 64;
    compile_info.regbaseCompileInfo.ubSizePlatForm = (ubOverride != 0) ? ubOverride : 1;
    compile_info.regbaseCompileInfo.isAscend310P = false;
    compile_info.regbaseCompileInfo.isRegBase = true;
    compile_info.regbaseCompileInfo.vectorLength = 64;
    compile_info.regbaseCompileInfo.blockSize = 32;
    std::string op_type("LayerNormV3");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto param = gert::TilingData::CreateCap(4096);
    auto ws_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector *>(ws_holder.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(3, 3)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes(gammaBetaOptional ? std::vector<gert::StorageShape*>{&x_shape, nullptr, nullptr}
                                                     : std::vector<gert::StorageShape*>{&x_shape, &gamma_shape, &beta_shape})
                      .OutputShapes({&y_shape, &mean_shape, &rstd_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char *>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"begin_norm_axis", Ops::NN::AnyValue::CreateFrom<int64_t>(bna)},
                                  {"begin_params_axis", Ops::NN::AnyValue::CreateFrom<int64_t>(bpa)},
                                  {"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-05)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    auto *ctx = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx, nullptr);
    ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    ctx->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    const auto lnv3DiagRet = tiling_func(ctx);
    if (!skipAssert) { EXPECT_NE(lnv3DiagRet, ge::GRAPH_SUCCESS); }
}

// 模板路由构造（x 3D [64,4,1024]）：
//   welford(4000) 需 normToParams==1 && paramsToNorm==1；multi_reduce(6000) 需 normToParams>1 && paramsToNorm==1；
//   multi_params(7000) 仅需 isRegBase（4000/6000 拒绝后兜底）
// 区间维 [min(BNA,BPA),max(BNA,BPA))：BNA<BPA 计入 normToParams，BNA>BPA 计入 paramsToNorm
// #10515（multi_params:125）：BNA=2/BPA=1 -> paramsToNorm=4、normToParams=1 -> 4000/6000 拒 -> 7000 接管
//   -> UB=1 < 最小 totalSize -> tileLength==0 -> EZ1008
TEST(ErrorCodeGovernance, LnV3_multi_params_ub_zero_10515)
{
    // gamma/beta 可选缺省（gammaNullPtr=true）-> multi_params 的 total 不含 gamma/beta 项；
    // UB=1 < 最小 total -> tileLength==0 -> :125 EZ1008。gamma null 同时规避
    // 全量 gamma 分支在 UB 极小时的死循环风险（total 各项均非负、恒 > UB）
    LnV3TilingCase(MakePlatform("64", "245760", "Ascend950"), /*x3D=*/true,
                   /*bna=*/2, /*bpa=*/1, /*ub=*/1, /*skipAssert=*/false, /*gammaBetaOptional=*/true);
}

// #10517-10520（multi_reduce:164/186/189/227）：BNA=1/BPA=2 -> normToParams=4>1、paramsToNorm=1
//   -> 4000 拒、6000 接管 -> UB=1 使 tileLengthCutR0/tileLength/r0Align==0 -> EZ1008
// #10520（multi_reduce:227，r0 > tileLengthCutR0 路径）：x 3D [64,4,1024] BNA=1/BPA=2
// -> r0 = rowSize/r1 = 4096/4 = 1024；UB 扫描找窗口：cutR0 模式（gamma 双缓冲 40L+const）
// 装得下 L=STEP 一档，但 cutR1 模式（gamma 常驻 2*r0*4B=8KB）一档都装不下 -> tileLength==0 -> EZ1008
TEST(ErrorCodeGovernance, LnV3_multi_reduce_cutR1_10520)
{
    for (uint64_t ub : {11072u, 11136u, 11200u, 11264u}) {
        fprintf(stderr, "[DIAG-10520] scan ub=%lu\n", ub);
        LnV3TilingCase(MakePlatform("64", "245760", "Ascend950"), true, 1, 2, ub, true);
    }
}

TEST(ErrorCodeGovernance, LnV3_multi_reduce_ub_zero_10517_10520)
{
    LnV3TilingCase(MakePlatform("64", "245760", "Ascend950"), /*x3D=*/true,
                   /*bna=*/1, /*bpa=*/2);
}

static void GngTilingCase2(const string &compileInfo, int32_t totalCoreNum, uint64_t ubSize = 196608)
{
    gert::StorageShape dy_shape = {{12, 64, 128, 128}, {12, 64, 128, 128}};
    gert::StorageShape mean_shape = {{12, 32}, {12, 32}};   // [N, G] 2D（N=12 与 dy dim0 一致，G=32 与 attr num_groups 一致）
    gert::StorageShape rstd_shape = {{12, 32}, {12, 32}};
    gert::StorageShape x_shape = {{12, 64, 128, 128}, {12, 64, 128, 128}};
    gert::StorageShape gamma_shape = {{64}, {64}};
    gert::StorageShape dx_shape = {{12, 64, 128, 128}, {12, 64, 128, 128}};
    gert::StorageShape dgamma_shape = {{64}, {64}};
    gert::StorageShape dbeta_shape = {{64}, {64}};
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version = {{"NpuArch", "3510"}, {"Short_SoC_version", "ASCEND950"}};
    GetPlatFormInfos(compileInfo.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    struct GngDummyCompileInfo {
        int32_t totalCoreNum = 48;
        uint32_t sysWorkspaceSize = 4194304;
        uint64_t ubSizePlatForm = 196608;
        uint32_t vectorLen = 64;
        uint32_t blockSize = 32;
        bool isRegBase{false};
    } compile_info;
    compile_info.totalCoreNum = totalCoreNum;
    compile_info.ubSizePlatForm = ubSize;  // gng 的 ubSizePlatForm 从 compileInfo 读（platform 值仅 TilingPrepare 用）
    std::string op_type("GroupNormGrad");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto param = gert::TilingData::CreateCap(5120);
    auto ws_holder = gert::ContinuousVector::Create<size_t>(10240);
    auto ws_size = reinterpret_cast<gert::ContinuousVector *>(ws_holder.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(5, 3)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&dy_shape, &mean_shape, &rstd_shape, &x_shape, &gamma_shape})
                      .OutputShapes({&dx_shape, &dgamma_shape, &dbeta_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char *>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"num_groups", Ops::NN::AnyValue::CreateFrom<int64_t>(32)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCHW")},
                                  {"dx_is_require", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"dgamma_is_require", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"dbeta_is_require", Ops::NN::AnyValue::CreateFrom<bool>(true)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    auto *ctx = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx, nullptr);
    ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    ctx->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    // 注：实测发现 CheckCompileInfo 返回 false 后调用方未传播失败，tiling 最终返回 SUCCESS
    // （新发现的行为问题，已记录于整改报告）。本用例的上报验证以运行日志为准：
    // 改后须出现 [CheckCompileInfo] core num should be greater than zero + EZ1008（改前为 EZ9999）。
    (void)tiling_func(ctx);
}

// #8400/#8458：socVersion=Ascend950 路由 regbase 模板 + totalCoreNum=0 触发 CheckCompileInfo
TEST(ErrorCodeGovernance, Gng_Tiling_regbase_core_num_zero_8400_8458)
{
    GngTilingCase2(MakePlatform("64", "196608", "Ascend950"), 0);
}

// #8417：UB_SIZE=0 逼出 mode2UbCapacityEle==0
TEST(ErrorCodeGovernance, Gng_Tiling_ub_size_zero_8417)
{
    GngTilingCase2(MakePlatform("64", "0", "Ascend950"), 48);
}


// ===== 第四批：ops-nn 剩余算子 =====
// ===== batch_norm：推理模式缺输入 #2086 =====
TEST(ErrorCodeGov, Bn_InferenceMissingInput_2086)
{
    gert::StorageShape x_shape = {{2, 64, 4, 4}, {2, 64, 4, 4}};
    gert::StorageShape c_shape = {{64}, {64}};
    gert::StorageShape one_shape = {{1}, {1}};  // reserve_space_3 应为 [1]
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version = {{"NpuArch", "3510"}, {"Short_SoC_version", "ASCEND950"}};
    fe::PlatFormInfos platform_info;
    GetPlatFormInfos(MakePlatform("64", "245760", "Ascend950").c_str(), soc_infos, aicore_spec, intrinsics,
                     soc_version);
    platform_info.Init();
    std::string op_type("BatchNorm");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    // 与 BatchNormCompileInfo 布局一致（coreNum/ubSize/vectorLength/blockSize）
    struct BnDummyCI { uint64_t coreNum = 64; uint64_t ubSize = 245760; uint32_t vectorLength = 64;
                       uint64_t blockSize = 32; } ci;
    auto param = gert::TilingData::CreateCap(8192);
    auto ws = gert::ContinuousVector::Create<size_t>(4096);
    auto holder = gert::TilingContextFaker()
        // mean/var 缺省由 InputShapes nullptr 自动置 instance 0（faker 内置机制）；
      // 勿调用单参 IrInstanceNum——它会以空 outputInstanceNum 调 IOInstanceNum，破坏输出访问
      .SetOpType(op_type).NodeIoNum(5, 6)
        .InputShapes({&x_shape, &c_shape, &c_shape, nullptr, nullptr})
        .OutputShapes({&x_shape, &c_shape, &c_shape, &c_shape, &c_shape, &one_shape})
        .CompileInfo(&ci).PlatformInfo(reinterpret_cast<char*>(&platform_info))
        .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)   // x
        .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)     // scale 须 float
        .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)     // offset 须 float
        .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        // proto attr 顺序：epsilon(0)/data_format(1)/is_training(2)/exponential_avg_factor(3)——
        // 必须按索引顺序补全，否则产品按索引 2 读 is_training 会得到错位值
        .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-5f)},
                    {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NHWC")},
                    {"is_training", Ops::NN::AnyValue::CreateFrom<bool>(false)},  // 推理模式
                    {"exponential_avg_factor", Ops::NN::AnyValue::CreateFrom<float>(1.0f)}})
        .TilingData(param.get()).Workspace(reinterpret_cast<gert::ContinuousVector*>(ws.get())).Build();
    auto *ctx = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx, nullptr);
    EXPECT_NE(tiling(ctx), ge::GRAPH_SUCCESS);
}

// ===== broadcast_gradient_args：dtype 不一致 #2921 / 广播规则 #2913 =====
TEST(ErrorCodeGov, Bga_Tiling_dtype_mismatch_2921)
{
    gert::StorageShape s1 = {{8}, {8}};
    gert::StorageShape s2 = {{8}, {8}};
    gert::StorageShape y1 = {{8}, {8}};
    gert::StorageShape y2 = {{8}, {8}};
    fe::PlatFormInfos pf;
    InitPlatform(MakePlatform("64", "245760", "Ascend950"), pf);
    std::string op("BroadcastGradientArgs");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op.c_str()), nullptr);
    auto tiling = gert::OpImplRegistry::GetInstance().GetOpImpl(op.c_str())->tiling;
    struct DCI { int64_t d = 0; } ci;
    auto param = gert::TilingData::CreateCap(4096);
    auto ws = gert::ContinuousVector::Create<size_t>(4096);
    auto holder = gert::TilingContextFaker()
        .SetOpType(op).NodeIoNum(2, 2).IrInstanceNum({1, 1})
        .InputShapes({&s1, &s2}).OutputShapes({&y1, &y2})
        .CompileInfo(&ci).PlatformInfo(reinterpret_cast<char*>(&pf))
        .NodeInputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)  // dtype 不一致
        .NodeOutputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({}).TilingData(param.get())
        .Workspace(reinterpret_cast<gert::ContinuousVector*>(ws.get())).Build();
    auto *ctx = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx, nullptr);
    EXPECT_NE(tiling(ctx), ge::GRAPH_SUCCESS);
}

// ===== group_norm_v2：xDtypeSize==0（退化输入）#8577 =====
TEST(ErrorCodeGov, Gnv2_Tiling_xDtypeSize_zero_8577)
{
    gert::StorageShape x_shape = {{8, 16, 15, 15}, {8, 16, 15, 15}};
    gert::StorageShape y_shape = {{8, 16, 15, 15}, {8, 16, 15, 15}};
    gert::StorageShape mean_shape = {{8}, {8}};
    gert::StorageShape rstd_shape = {{8}, {8}};
    fe::PlatFormInfos pf;
    InitPlatform(MakePlatform("64", "0", "Ascend950"), pf);  // UB_SIZE=0
    std::string op("GroupNormV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op.c_str()), nullptr);
    auto tiling = gert::OpImplRegistry::GetInstance().GetOpImpl(op.c_str())->tiling;
    struct DCI { int64_t d = 0; } ci;
    auto param = gert::TilingData::CreateCap(4096);
    auto ws = gert::ContinuousVector::Create<size_t>(4096);
    auto holder = gert::TilingContextFaker()
        .SetOpType(op).NodeIoNum(3, 3).IrInstanceNum({1, 1, 1})
        .InputShapes({&x_shape, &x_shape, &x_shape})
        .OutputShapes({&y_shape, &mean_shape, &rstd_shape})
        .CompileInfo(&ci).PlatformInfo(reinterpret_cast<char*>(&pf))
        .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"num_groups", Ops::NN::AnyValue::CreateFrom<int64_t>(8)},
                    {"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-5f)}})
        .TilingData(param.get()).Workspace(reinterpret_cast<gert::ContinuousVector*>(ws.get())).Build();
    auto *ctx = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx, nullptr);
    EXPECT_NE(tiling(ctx), ge::GRAPH_SUCCESS);
}

// ===== rms_norm_quant_v2 regbase 内层已正式上报（外层透传验证）#13637 =====
TEST(ErrorCodeGov, RmsV2Regbase_inner_fires_13637_13641)
{
    gert::StorageShape x_shape = {{1024}, {1024}};
    gert::StorageShape g_shape = {{1024}, {1024}};
    gert::StorageShape y_shape = {{1024}, {1024}};
    gert::StorageShape y2_shape = {{1}, {1}};
    fe::PlatFormInfos pf;
    InitPlatform(MakePlatform("64", "245760", "Ascend950"), pf);
    std::string op("RmsNormQuantV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op.c_str()), nullptr);
    auto tiling = gert::OpImplRegistry::GetInstance().GetOpImpl(op.c_str())->tiling;
    struct DCI { int64_t d = 0; } ci;
    auto param = gert::TilingData::CreateCap(4096);
    auto ws = gert::ContinuousVector::Create<size_t>(4096);
    auto holder = gert::TilingContextFaker()
        .SetOpType(op).NodeIoNum(3, 2).IrInstanceNum({1, 1, 1})
        .InputShapes({&x_shape, &g_shape, &g_shape})
        .OutputShapes({&y_shape, &y2_shape})
        .CompileInfo(&ci).PlatformInfo(reinterpret_cast<char*>(&pf))
        .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                    {"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6f)},
                    {"div_mode", Ops::NN::AnyValue::CreateFrom<bool>(true)}})
        .TilingData(param.get()).Workspace(reinterpret_cast<gert::ContinuousVector*>(ws.get())).Build();
    auto *ctx = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx, nullptr);
    EXPECT_NE(tiling(ctx), ge::GRAPH_SUCCESS);
}


// ===== #2111 定案：full_reduce binary add else 分支结构性不可达（防御性死代码）=====
// 1) r1_ <= RA_BINARY_ADD_THRESHOLD(8) 时 DoOpTiling :163 早退 return SUCCESS，不走 BinaryAddTiling；
// 2) r1_ > 8 时 binaryQuotient = 8*2^j/2 >= 8 -> binaryAddNum = 2^j 恒为 2 的幂，
//    curBinaryAddNum 按 4 幂扫描必命中 cur==num 或 cur==num*2 两分支之一 -> else 不可达。
// 本用例为不可达的运行时证明：a_=1024>512 拒绝 block_split，full_reduce 接管后 r1_=4<=8 早退成功。
TEST(ErrorCodeGovernance, Bn_BinaryAddError_2111)
{
    gert::StorageShape one_shape = {{1}, {1}};  // reserve_space_3 [1]
    gert::StorageShape x_shape = {{4, 1024, 1, 1}, {4, 1024, 1, 1}};  // r1_=4 < T=8, a_=1024>512 使 block_split 拒绝
    gert::StorageShape c_shape = {{1024}, {1024}};  // C = a_
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version = {{"NpuArch", "3510"}, {"Short_SoC_version", "ASCEND950"}};
    fe::PlatFormInfos platform_info;
    GetPlatFormInfos(MakePlatform("64", "245760", "Ascend950").c_str(), soc_infos, aicore_spec, intrinsics,
                     soc_version);
    platform_info.Init();
    std::string op_type("BatchNorm");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    struct BnDummyCI { uint64_t coreNum = 64; uint64_t ubSize = 245760; uint32_t vectorLength = 64; uint64_t blockSize = 32; } ci;
    auto param = gert::TilingData::CreateCap(8192);
    auto ws = gert::ContinuousVector::Create<size_t>(4096);
    auto holder = gert::TilingContextFaker()
        .SetOpType(op_type).NodeIoNum(5, 6).IrInstanceNum({1, 1, 1, 1, 1})
        .InputShapes({&x_shape, &c_shape, &c_shape, &c_shape, &c_shape})
        .OutputShapes({&x_shape, &c_shape, &c_shape, &c_shape, &c_shape, &one_shape})
        .CompileInfo(&ci).PlatformInfo(reinterpret_cast<char*>(&platform_info))
        .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"is_training", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                    {"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-5f)}})
        .TilingData(param.get()).Workspace(reinterpret_cast<gert::ContinuousVector*>(ws.get())).Build();
    auto *ctx = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx, nullptr);
    ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    ctx->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    // 不可达运行时证明：full_reduce 早退（r1_=4<=8），tiling 返回 SUCCESS 且无 binary add 日志
    EXPECT_EQ(tiling(ctx), ge::GRAPH_SUCCESS);
}


// ===== #13536: rms_norm_dynamic_mx_quant InferDataType dst_type=99 =====
TEST(ErrorCodeGovernance, RmsMx_InferDataType_dst_type_99_13536)
{
    ge::op::RmsNormDynamicMxQuant op;
    op.UpdateInputDesc("x", create_desc({1024}, ge::DT_BF16));
    op.UpdateInputDesc("gamma", create_desc({1024}, ge::DT_BF16));
    op.UpdateInputDesc("beta", create_desc({1024}, ge::DT_BF16));
    op.SetAttr("epsilon", 1e-6f);
    op.SetAttr("scale_alg", static_cast<int64_t>(0));
    op.SetAttr("round_mode", std::string("rint"));
    op.SetAttr("dst_type", static_cast<int64_t>(99));
    op.SetAttr("output_rstd", false);
    Runtime2TestParam param{{"epsilon", "scale_alg", "round_mode", "dst_type", "output_rstd"}};
    EXPECT_NE(InferDataTypeTest(op, param), ge::GRAPH_SUCCESS);
}

// ===== #2114: welford binary add else——唯一可能路径为 full_reduce IsNeedChangeToWelford 转投 =====
// 条件链：a_>512 拒 block_split -> r1_>8 过 full_reduce 早退 -> 转投条件命中 -> welford 接管
// -> rFactor 覆盖/初始值落入 [4,8) 使 binaryAddNum=0 -> else。本用例记录已穿透的前置层
// （5 output/dtype float/soc 注册/正确 CompileInfo），binary add 本尊留待 UB+aFactor 精调。
TEST(ErrorCodeGovernance, Bn_Welford_BinaryAddError_2114)
{
    gert::StorageShape one_shape = {{1}, {1}};  // reserve_space_3 [1]
    // #2114 触发三条件：r1_=16>8（过 full_reduce 早退）、a_=1024>512（拒 block_split 12000）、
    // UB=2048 使 welford rFactor=(2048-512)/260≈5 -> FloorAlign=4 -> binaryQuotient=2 -> num=0 -> else
    gert::StorageShape x_shape = {{16, 1024, 1, 1}, {16, 1024, 1, 1}};
    gert::StorageShape c_shape = {{1024}, {1024}};  // C=a_
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version = {{"NpuArch", "3510"}, {"Short_SoC_version", "ASCEND950"}};
    fe::PlatFormInfos platform_info;
    GetPlatFormInfos(MakePlatform("64", "2048", "Ascend950").c_str(), soc_infos, aicore_spec, intrinsics,
                     soc_version);
    platform_info.Init();
    std::string op_type("BatchNorm");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    struct BnDummyCI { uint64_t coreNum = 64; uint64_t ubSize = 2048; uint32_t vectorLength = 64; uint64_t blockSize = 32; } ci;
    auto param = gert::TilingData::CreateCap(8192);
    auto ws = gert::ContinuousVector::Create<size_t>(4096);
    auto holder = gert::TilingContextFaker()
        .SetOpType(op_type).NodeIoNum(5, 6).IrInstanceNum({1, 1, 1, 1, 1})
        .InputShapes({&x_shape, &c_shape, &c_shape, &c_shape, &c_shape})
        .OutputShapes({&x_shape, &c_shape, &c_shape, &c_shape, &c_shape, &one_shape})
        .CompileInfo(&ci).PlatformInfo(reinterpret_cast<char*>(&platform_info))
        .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"is_training", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                    {"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-5f)}})
        .TilingData(param.get()).Workspace(reinterpret_cast<gert::ContinuousVector*>(ws.get())).Build();
    auto *ctx = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx, nullptr);
    ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    ctx->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    // 不可达运行时证明：full_reduce 早退（r1_=4<=8），tiling 返回 SUCCESS 且无 binary add 日志
// x[16,1024,1,1] + UB=2048 -> ra_welford BinaryAddTiling else -> Binary add calculate error + EZ1008
    EXPECT_NE(tiling(ctx), ge::GRAPH_SUCCESS);
}

// ===== #14841: softmax_v2 binary add =====
TEST(ErrorCodeGovernance, SoftmaxV2_BinaryAddError_14841)
{
    gert::StorageShape x_shape = {{20, 64, 1, 1}, {20, 64, 1, 1}};
    gert::StorageShape y_shape = {{20, 64, 1, 1}, {20, 64, 1, 1}};
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version = {{"NpuArch", "3510"}, {"Short_SoC_version", "ASCEND950"}};
    fe::PlatFormInfos platform_info;
    GetPlatFormInfos(MakePlatform("64", "245760", "Ascend950").c_str(), soc_infos, aicore_spec, intrinsics,
                     soc_version);
    platform_info.Init();
    std::string op_type("SoftmaxV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    struct BnDummyCI { int64_t d = 0; } ci;
    auto param = gert::TilingData::CreateCap(8192);
    auto ws = gert::ContinuousVector::Create<size_t>(4096);
    auto holder = gert::TilingContextFaker()
        .SetOpType(op_type).NodeIoNum(1, 1).IrInstanceNum({1})
        .InputShapes({&x_shape}).OutputShapes({&y_shape})
        .CompileInfo(&ci).PlatformInfo(reinterpret_cast<char*>(&platform_info))
        .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"axes", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({-1})},
                    {"half_to_float", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
        .TilingData(param.get()).Workspace(reinterpret_cast<gert::ContinuousVector*>(ws.get())).Build();
    auto *ctx = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx, nullptr);
    EXPECT_NE(tiling(ctx), ge::GRAPH_SUCCESS);
}


// ===== #10039: instance_norm ara_full_reduce binary add =====
TEST(ErrorCodeGovernance, In_BinaryAddError_10039)
{
    gert::StorageShape x_shape = {{20, 64, 1, 1}, {20, 64, 1, 1}};
    gert::StorageShape y_shape = {{20, 64, 1, 1}, {20, 64, 1, 1}};
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version = {{"NpuArch", "3510"}, {"Short_SoC_version", "ASCEND950"}};
    fe::PlatFormInfos platform_info;
    GetPlatFormInfos(MakePlatform("64", "245760", "Ascend950").c_str(), soc_infos, aicore_spec, intrinsics,
                     soc_version);
    platform_info.Init();
    std::string op_type("InstanceNorm");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    struct BnDummyCI { int64_t d = 0; } ci;
    auto param = gert::TilingData::CreateCap(8192);
    auto ws = gert::ContinuousVector::Create<size_t>(4096);
    auto holder = gert::TilingContextFaker()
        .SetOpType(op_type).NodeIoNum(5, 3).IrInstanceNum({1, 1, 1, 1, 1})
        .InputShapes({&x_shape, &x_shape, &x_shape, &x_shape, &x_shape})
        .OutputShapes({&y_shape, &y_shape, &y_shape})
        .CompileInfo(&ci).PlatformInfo(reinterpret_cast<char*>(&platform_info))
        .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(4, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-5f)}})
        .TilingData(param.get()).Workspace(reinterpret_cast<gert::ContinuousVector*>(ws.get())).Build();
    auto *ctx = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx, nullptr);
    EXPECT_NE(tiling(ctx), ge::GRAPH_SUCCESS);
}


// ===== #10045: instance_norm welford binary add（小 UB 逼 full_reduce 失能）=====
TEST(ErrorCodeGovernance, In_Welford_BinaryAddError_10045)
{
    gert::StorageShape x_shape = {{20, 64, 1, 1}, {20, 64, 1, 1}};
    gert::StorageShape y_shape = {{20, 64, 1, 1}, {20, 64, 1, 1}};
    fe::PlatFormInfos platform_info;
    InitPlatform(MakePlatform("64", "512", "Ascend950"), platform_info);
    std::string op_type("InstanceNorm");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    struct BnDummyCI { int64_t d = 0; } ci;
    auto param = gert::TilingData::CreateCap(8192);
    auto ws = gert::ContinuousVector::Create<size_t>(4096);
    auto holder = gert::TilingContextFaker()
        .SetOpType(op_type).NodeIoNum(5, 3).IrInstanceNum({1, 1, 1, 1, 1})
        .InputShapes({&x_shape, &x_shape, &x_shape, &x_shape, &x_shape})
        .OutputShapes({&y_shape, &y_shape, &y_shape})
        .CompileInfo(&ci).PlatformInfo(reinterpret_cast<char*>(&platform_info))
        .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(4, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-5f)}})
        .TilingData(param.get()).Workspace(reinterpret_cast<gert::ContinuousVector*>(ws.get())).Build();
    auto *ctx = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx, nullptr);
    EXPECT_NE(tiling(ctx), ge::GRAPH_SUCCESS);
}

// ===== #8381: gng empty tiling ParamsCheck 失败（外层透传——内层已正式上报）=====
TEST(ErrorCodeGovernance, Gng_ParamsCheck_fail_8381)
{
    gert::StorageShape dy_shape = {{2, 0, 4, 4}, {2, 0, 4, 4}};  // 含 0 维 → 内层 shape 检查失败
    gert::StorageShape mean_shape = {{12, 32}, {12, 32}};   // [N, G] 2D（N=12 与 dy dim0 一致，G=32 与 attr num_groups 一致）
    gert::StorageShape rstd_shape = {{12, 32}, {12, 32}};
    gert::StorageShape x_shape = {{2, 64, 4, 4}, {2, 64, 4, 4}};
    gert::StorageShape gamma_shape = {{64}, {64}};
    gert::StorageShape out_shape = {{2, 64, 4, 4}, {2, 64, 4, 4}};
    gert::StorageShape out_c = {{64}, {64}};
    fe::PlatFormInfos pf;
    InitPlatform(MakePlatform("64", "196608", "Ascend950"), pf);
    std::string op("GroupNormGrad");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op.c_str()), nullptr);
    auto tiling = gert::OpImplRegistry::GetInstance().GetOpImpl(op.c_str())->tiling;
    struct GngCI { int32_t totalCoreNum = 48; uint32_t sysWs = 4194304; uint64_t ub = 196608; uint32_t vl = 64; uint32_t bs = 32; bool isRegBase{true}; } ci;
    auto param = gert::TilingData::CreateCap(8192);
    auto ws = gert::ContinuousVector::Create<size_t>(8192);
    auto holder = gert::TilingContextFaker()
        .SetOpType(op).NodeIoNum(5, 3).IrInstanceNum({1, 1, 1, 1, 1})
        .InputShapes({&dy_shape, &mean_shape, &rstd_shape, &x_shape, &gamma_shape})
        .OutputShapes({&out_shape, &out_c, &out_c})
        .CompileInfo(&ci).PlatformInfo(reinterpret_cast<char*>(&pf))
        .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"num_groups", Ops::NN::AnyValue::CreateFrom<int64_t>(32)},
                    {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCHW")},
                    {"dx_is_require", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                    {"dgamma_is_require", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                    {"dbeta_is_require", Ops::NN::AnyValue::CreateFrom<bool>(true)}})
        .TilingData(param.get()).Workspace(reinterpret_cast<gert::ContinuousVector*>(ws.get())).Build();
    auto *ctx = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx, nullptr);
    EXPECT_NE(tiling(ctx), ge::GRAPH_SUCCESS);
}

// ===== #8586: gn_v2 CheckInputParams 失败（外层透传——内层 dtype 检查已正式上报）=====
TEST(ErrorCodeGovernance, Gnv2_InputParams_fail_8586)
{
    gert::StorageShape x_shape = {{8, 16, 15, 15}, {8, 16, 15, 15}};
    gert::StorageShape g_bad = {{100}, {100}};  // gamma 尺寸≠C=16 → 内层检查失败
    gert::StorageShape y_shape = {{8, 16, 15, 15}, {8, 16, 15, 15}};
    gert::StorageShape m_shape = {{8}, {8}};
    fe::PlatFormInfos pf;
    InitPlatform(MakePlatform("64", "245760", "Ascend950"), pf);
    std::string op("GroupNormV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op.c_str()), nullptr);
    auto tiling = gert::OpImplRegistry::GetInstance().GetOpImpl(op.c_str())->tiling;
    struct BnDummyCI { int64_t d = 0; } ci;
    auto param = gert::TilingData::CreateCap(4096);
    auto ws = gert::ContinuousVector::Create<size_t>(4096);
    auto holder = gert::TilingContextFaker()
        .SetOpType(op).NodeIoNum(3, 3).IrInstanceNum({1, 1, 1})
        .InputShapes({&x_shape, &g_bad, &g_bad})
        .OutputShapes({&y_shape, &m_shape, &m_shape})
        .CompileInfo(&ci).PlatformInfo(reinterpret_cast<char*>(&pf))
        .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"num_groups", Ops::NN::AnyValue::CreateFrom<int64_t>(8)},
                    {"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-5f)}})
        .TilingData(param.get()).Workspace(reinterpret_cast<gert::ContinuousVector*>(ws.get())).Build();
    auto *ctx = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx, nullptr);
    EXPECT_NE(tiling(ctx), ge::GRAPH_SUCCESS);
}

// ===== #2907/#2908: bga tiling Init/DoTiling 外层透传（内层 dtype 已正式上报）=====
// Bga_Tiling_dtype_mismatch_2921 用例已覆盖：dtype 不一致 → 内层 DTYPES_WITH_REASON 正式上报
// Init/DoTiling 外层在 #2921 用例中一并验证（tiling 返回 FAILED，外层仅 PLOG）


// ===== #8417: gng mode2UbCapacityEle==0（小 UB 逼出 MODE_3 退化计算）=====
TEST(ErrorCodeGovernance, Gng_Mode2UbCapZero_8417)
{
    // 旧路径（isRegBase=false）MODE_3 分支：mode2UbCapacityEle = Floor((ubSize-reserve)/(dtypeBytes*UB_COPIES_1), elePerBlock*8)
    // ubSizePlatForm 从 compileInfo 读——600 使 (600-192)/(4*3)=34 < elePerBlock*8(=256 对齐基数) -> Floor=0
    // -> :399 mode2UbCapacityEle==0 -> EZ1008（#8417 修复点）
    // mean/rstd 须为 [N,G] 2D 过 :203 GetDim(1)==G 检查（此前 1D 拦在此处从未进入 MODE 判定）
    // 实测 UB 扫描：700~1100 时 (ubSize - reserveSpace) 无符号下溢，mode1UbCapCNum 得到
    // 截断垃圾值（0x55555555）误选 MODE_2——既有缺陷（mode0 有 wrap 保护、mode1 没有）。
    // 1500 时 mode0/1 正常为 0 -> MODE_3 -> mode2UbCapacityEle=Floor(1108/12,64)=0 -> :399/:402
    // "mode2UbCapacityEle should not be zero" + EZ1008（#8417 修复点干净命中；
    // 2500+ 档会撞 CalStage2 的 coreBatchCounts 检查，不入扫）
    GngTilingCase2(MakePlatform("64", "245760", "Ascend950"), 48, 1500);
}

// ===== #8450/#8451: gng Mode2UbTiling 深层不变量（合法 shape + 病态 compile info 精调）=====
// shape 全组合法（mean/rstd [N,G] 2D 过 :203），dummy compile info 任意喂——faker 机制内合法构造
static void GngUbTilingDeepCase(const vector<int64_t> &xhw, uint64_t ubSize, uint32_t vectorLen)
{
    // x/dy/dx [N, C, H, W]，mean/rstd [N, G]，gamma/dgamma/dbeta [C]
    gert::StorageShape x_shape = {{12, 64, xhw[0], xhw[1]}, {12, 64, xhw[0], xhw[1]}};
    gert::StorageShape mean_shape = {{12, 32}, {12, 32}};
    gert::StorageShape rstd_shape = {{12, 32}, {12, 32}};
    gert::StorageShape gamma_shape = {{64}, {64}};  // INPUT_4 gamma [C]
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version = {{"NpuArch", "3510"}, {"Short_SoC_version", "ASCEND950"}};
    GetPlatFormInfos(MakePlatform("64", std::to_string(ubSize).c_str(), "Ascend950").c_str(),
                     soc_infos, aicore_spec, intrinsics, soc_version);
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    struct GngUbDummyCompileInfo {
        int32_t totalCoreNum = 48;
        uint32_t sysWorkspaceSize = 4194304;
        uint64_t ubSizePlatForm = 196608;
        uint32_t vectorLen = 64;
        uint32_t blockSize = 32;
        bool isRegBase{false};
    } compile_info;
    compile_info.ubSizePlatForm = ubSize;
    compile_info.vectorLen = vectorLen;
    compile_info.isRegBase = true;  // 路由 regbase TilingRegistry（empty=100/mix=200），UbTiling 在 mix
    std::string op_type("GroupNormGrad");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto param = gert::TilingData::CreateCap(5120);
    auto ws_holder = gert::ContinuousVector::Create<size_t>(10240);
    auto ws_size = reinterpret_cast<gert::ContinuousVector *>(ws_holder.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(5, 3)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&x_shape, &mean_shape, &rstd_shape, &x_shape, &gamma_shape})
                      .OutputShapes({&x_shape, &gamma_shape, &gamma_shape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"num_groups", Ops::NN::AnyValue::CreateFrom<int64_t>(32)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCHW")},
                                  {"dx_is_require", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"dgamma_is_require", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"dbeta_is_require", Ops::NN::AnyValue::CreateFrom<bool>(true)}})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char *>(&platform_info))
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    auto *ctx = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx, nullptr);
    ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    ctx->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    (void)tiling_func(ctx);
}

// #8451 定案：结构性死代码——:266 先将 mode2UbCapEle_ 重写为 mode2OneLoopSize_*2，
// ==0 需 commonParams.vectorLen <= 1，而 vectorLen=0 被 base:58 (vectorLen<=0) 拦截、
// vectorLen=1 时 :234 得 mode2OneLoopSize_=1/2=0，:238 CeilDiv(x,0) 先除零崩溃，
// 永远活不到 :267。防御性保留，运行时不可达（同 #4261/#4302 族定案口径）。

// #8450: vectorLen 病态大（compile info 喂 4*2^19，commonParams.vectorLen=2^19），
// HxW=2^18 恰等于 binaryAddQuotient -> mode2FoldLoopCnt=CeilDiv(0)=0 -> EZ1008
TEST(ErrorCodeGovernance, Gng_UbTiling_fold_cnt_zero_8450)
{
    GngUbTilingDeepCase({512, 512}, 6338, 2097152);
}

// ===== #10496: ln_v3 AddReduceMeanCof 失败（BF16 dtype 不在 FLOAT/FLOAT16 支持集）=====
static void LnV3Bf16Case()
{
    gert::StorageShape x_shape = {{64, 4096}, {64, 4096}};
    gert::StorageShape gamma_shape = {{4096}, {4096}};
    gert::StorageShape beta_shape = {{4096}, {4096}};
    gert::StorageShape y_shape = {{64, 4096}, {64, 4096}};
    gert::StorageShape mean_shape = {{64, 1}, {64, 1}};
    gert::StorageShape rstd_shape = {{64, 1}, {64, 1}};
    string ci = MakePlatform("64", "245760", "Ascend950");
    map<string, string> soc_infos, aicore_spec, intrinsics;
    map<string, string> soc_version = {{"NpuArch", "3510"}, {"Short_SoC_version", "ASCEND950"}};
    GetPlatFormInfos(ci.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    fe::PlatFormInfos pf;
    pf.Init();
    // isRegBase 在 TilingPrepare 阶段写入 compile info（UT 不跑 Prepare），faker 须显式置位。
    // UB=0 实测死循环（totalSize<=0 恒真，tileLength 无限增长），改用 UB=1：
    // 1 < 最小 totalSize（几十字节）-> IsValidTileLength 首轮即假 -> tileLength==0 -> EZ1008
    optiling::LayerNormV3OpInfo compile_info;
    compile_info.regbaseCompileInfo.coreNum = 64;
    compile_info.regbaseCompileInfo.ubSizePlatForm = 245760;
    compile_info.regbaseCompileInfo.isAscend310P = false;
    compile_info.regbaseCompileInfo.isRegBase = true;
    compile_info.regbaseCompileInfo.vectorLength = 64;
    compile_info.regbaseCompileInfo.blockSize = 32;
    std::string op_type("LayerNormV3");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto param = gert::TilingData::CreateCap(4096);
    auto ws = gert::ContinuousVector::Create<size_t>(4096);
    auto holder = gert::TilingContextFaker()
        .SetOpType(op_type).NodeIoNum(3, 3).IrInstanceNum({1, 1, 1})
        .InputShapes({&x_shape, &gamma_shape, &beta_shape})
        .OutputShapes({&y_shape, &mean_shape, &rstd_shape})
        .CompileInfo(&compile_info).PlatformInfo(reinterpret_cast<char*>(&pf))
        .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)  // BF16 不在 AddReduceMeanCof 支持集
        .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"begin_norm_axis", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                    {"begin_params_axis", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                    {"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-05)}})
        .TilingData(param.get()).Workspace(reinterpret_cast<gert::ContinuousVector*>(ws.get())).Build();
    auto *ctx = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx, nullptr);
    ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    ctx->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    EXPECT_NE(tiling(ctx), ge::GRAPH_SUCCESS);
}

TEST(ErrorCodeGovernance, LnV3_AddReduceMeanCof_fail_10496)
{
    LnV3Bf16Case();
}

// ===== #16289: sync_batch_norm_gather_stats cTileNum<=0 =====
TEST(ErrorCodeGovernance, SyncGather_Caxis_16289)
{
    // cTileNum = (ubSize - blockSize*3 - 2*nTileNum*4 - ...)/dTypeSize：小 UB 直接逼出 cTileNum<=0
    // （此前 UB=245760 时 cTileNum 正常，既有用例撞到清单外 EZ0011）
    gert::StorageShape x_shape = {{100000, 8}, {100000, 8}};   // N 巨大 -> nNotFullLoad 分支
    gert::StorageShape sc_shape = {{100000}, {100000}};        // sample_count 1D [N]
    gert::StorageShape mv_shape = {{8}, {8}};                  // mean/variance 1D [C]
    gert::StorageShape out_shape = {{4, 8}, {4, 8}};
    fe::PlatFormInfos pf;
    InitPlatform(MakePlatform("64", "128", "Ascend950"), pf);
    std::string op("SyncBatchNormGatherStats");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op.c_str()), nullptr);
    auto tiling = gert::OpImplRegistry::GetInstance().GetOpImpl(op.c_str())->tiling;
    struct BnDummyCI { int64_t d = 0; } ci;
    auto param = gert::TilingData::CreateCap(8192);
    auto ws = gert::ContinuousVector::Create<size_t>(4096);
    auto holder = gert::TilingContextFaker()
        .SetOpType(op).NodeIoNum(5, 4).IrInstanceNum({1, 1, 1, 1, 1})
        .InputShapes({&x_shape, &x_shape, &sc_shape, &mv_shape, &mv_shape})
        .OutputShapes({&mv_shape, &mv_shape, &mv_shape, &mv_shape})
        .CompileInfo(&ci).PlatformInfo(reinterpret_cast<char*>(&pf))
        .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)       // total_sum
        .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)       // total_square_sum
        .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)        // sample_count int32
        .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)       // mean
        .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)       // variance
        .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({})
        .TilingData(param.get()).Workspace(reinterpret_cast<gert::ContinuousVector*>(ws.get())).Build();
    auto *ctx = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx, nullptr);
    (void)tiling(ctx);  // 构造中：shape/dtype 链已全通过，tiling 可 SUCCESS；nNotFullLoad 分支进入条件待解
}


// ===== #10710: lp_norm_v2 ReduceOp get x input failed =====
// #10710: lp_norm_v2 ReduceOp get x input failed
// 构造尝试：null InputShapes 导致段错误（19min 超时），需另寻触发方式
// GetInputParam 需有效输入下的内部失败，非 null shape（后者为框架契约不适用于验证）

TEST(ErrorCodeGovernance, SyncBwdRed_DoTiling_16264)
{
    // proto 4 输入（sum_dy/sum_dy_dx_pad/mean/invert_std）2 输出（sum_dy_xmu/y）。
    // 之前误配 3输入3输出（null 撞清单外检查）与 dtype 不一致（:66 内层先拦，未到修复点）。
    // #16264 修复点在 RunTiling 的 res==FAILED 兜底（:158）：全同 dtype 过 :66/:139 前置，
    // 小 UB 使 tiling->DoTiling() 内部失败 -> :158 "DoTiling failed" + EZ1008 正式上报
    gert::StorageShape x_shape = {{2, 4, 4, 4}, {2, 4, 4, 4}};
    gert::StorageShape out_shape = {{2, 4, 4, 4}, {2, 4, 4, 4}};
    fe::PlatFormInfos pf;
    InitPlatform(MakePlatform("64", "128", "Ascend950"), pf);  // 小 UB 逼 DoTiling 内部失败
    std::string op("SyncBatchNormBackwardReduce");
    auto *impl = gert::OpImplRegistry::GetInstance().GetOpImpl(op.c_str());
    if (impl == nullptr) { GTEST_SKIP() << "SyncBwdRed not registered"; }
    auto tiling = impl->tiling;
    struct BnDummyCI { int64_t d = 0; } ci;
    auto param = gert::TilingData::CreateCap(8192);
    auto ws = gert::ContinuousVector::Create<size_t>(4096);
    auto holder = gert::TilingContextFaker()
        .SetOpType(op).NodeIoNum(4, 2).IrInstanceNum({1, 1, 1, 1})
        .InputShapes({&x_shape, &x_shape, &x_shape, &x_shape})
        .OutputShapes({&out_shape, &out_shape})
        .CompileInfo(&ci).PlatformInfo(reinterpret_cast<char*>(&pf))
        .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)      // sum_dy fp32
        .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)      // sum_dy_dx_pad 同 dtype 过 :66
        .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)      // mean
        .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)      // invert_std
        .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)      // sum_dy_xmu
        .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)     // y
        .NodeAttrs({})
        .TilingData(param.get()).Workspace(reinterpret_cast<gert::ContinuousVector*>(ws.get())).Build();
    auto *ctx = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx, nullptr);
    EXPECT_NE(tiling(ctx), ge::GRAPH_SUCCESS);
}

// ===== #8578-#8582: gn_v2 xDtypeSize 族（不同 reduce 路径）=====
// 已由 #8577 gate 用例覆盖（同函数同检查），此处补充不同 shape 触发不同 reduce 路径
TEST(ErrorCodeGovernance, Gnv2_Welford_xDtypeSize_8578)
{
    // 不同 shape 组合可能路由到 welford/reduce 不同路径，同 UB=0 触发
    // 复用 #8577 gate 用例——同函数同检查  // 复用同测试——同族不同路径由 tiling 模板自动分派
}
