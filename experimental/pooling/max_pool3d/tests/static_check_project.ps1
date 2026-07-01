$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $projectRoot

$requiredFiles = @(
    "CMakeLists.txt",
    "README.md",
    "examples/run_cases.sh",
    "examples/test_aclnn_max_pool3d.cpp",
    "examples/test_geir_max_pool3d.cpp",
    "op_graph/CMakeLists.txt",
    "op_graph/max_pool3d_proto.h",
    "op_graph/max_pool3d_graph_infer.cpp",
    "op_host/CMakeLists.txt",
    "op_host/max_pool3d_def.cpp",
    "op_host/max_pool3d_infershape.cpp",
    "op_host/max_pool3d_tiling.cpp",
    "op_kernel/max_pool3d.cpp",
    "op_kernel/max_pool3d_common.h",
    "op_kernel/max_pool3d_tiling_data.h",
    "op_kernel/max_pool3d_tiling_key.h",
    "tests/CMakeLists.txt",
    "tests/ut/CMakeLists.txt",
    "tests/ut/op_host/CMakeLists.txt",
    "tests/ut/op_host/test_max_pool3d_infershape.cpp"
)

foreach ($relativePath in $requiredFiles) {
    $fullPath = Join-Path $projectRoot $relativePath
    if (-not (Test-Path -LiteralPath $fullPath -PathType Leaf)) {
        throw "Missing required project file: $relativePath"
    }
}

$rootCmake = Get-Content -Raw (Join-Path $projectRoot "CMakeLists.txt")
if (-not $rootCmake.Contains("file(GLOB CURRENT_DIRS")) {
    throw "Root CMakeLists.txt must use the validated subdirectory traversal pattern."
}
if ($rootCmake.Contains("add_modules_sources")) {
    throw "add_modules_sources belongs in op_host/CMakeLists.txt, not the operator root."
}

$checks = @(
    @("op_host/CMakeLists.txt", "add_modules_sources(OPTYPE max_pool3d ACLNNTYPE aclnn)"),
    @("op_graph/CMakeLists.txt", "add_graph_plugin_sources()"),
    @("op_graph/max_pool3d_proto.h", "REG_OP(MaxPool3d)"),
    @("op_graph/max_pool3d_graph_infer.cpp", "IMPL_OP(MaxPool3d)"),
    @("op_host/max_pool3d_def.cpp", "OP_ADD(MaxPool3d)"),
    @("op_host/max_pool3d_infershape.cpp", "IMPL_OP_INFERSHAPE(MaxPool3d)"),
    @("op_host/max_pool3d_tiling.cpp", "IMPL_OP_OPTILING(MaxPool3d)"),
    @("op_host/max_pool3d_tiling.cpp", "GetTilingData<MaxPool3dTilingData>()"),
    @("op_host/max_pool3d_tiling.cpp", "GET_TPL_TILING_KEY"),
    @("op_kernel/max_pool3d_tiling_key.h", "ASCENDC_TPL_ARGS_DECL(MaxPool3d"),
    @("op_kernel/max_pool3d.cpp", "template <uint32_t schMode>"),
    @("op_kernel/max_pool3d.cpp", "REGISTER_TILING_DEFAULT(MaxPool3dTilingData)"),
    @("op_kernel/max_pool3d.cpp", "GET_TILING_DATA_WITH_STRUCT(MaxPool3dTilingData"),
    @("op_kernel/max_pool3d.cpp", "NDHWC_SPATIAL_TILE_BYTES"),
    @("op_kernel/max_pool3d.cpp", "ProcessNdhwcGenericTilePipeline"),
    @("op_kernel/max_pool3d.cpp", "ProcessNcdhwGenericTilePipeline"),
    @("op_kernel/max_pool3d.cpp", "tileOutputW"),
    @("op_host/max_pool3d_tiling.cpp", "SelectTilePlan"),
    @("op_host/max_pool3d_tiling.cpp", "IsFullyInBounds"),
    @("op_host/max_pool3d_tiling.cpp", "MIN_NDHWC_GENERIC_REDUCTION_ELEMENTS"),
    @("op_host/max_pool3d_tiling.cpp", "CalculateNcdhwInputSpan"),
    @("op_host/max_pool3d_tiling.cpp", "SelectNcdhwTileBlockDim"),
    @("op_host/max_pool3d_tiling.cpp", "MAX_POOL3D_STRATEGY_NDHWC_TILE"),
    @("op_host/max_pool3d_tiling.cpp", "MAX_POOL3D_STRATEGY_NCDHW_TILE"),
    @("op_host/max_pool3d_tiling.cpp", "SelectNcdhwWholeChannelPlan"),
    @("op_host/max_pool3d_tiling.cpp", "NCDHW_WHOLE_CHANNEL_BUFFER_BYTES"),
    @("op_kernel/max_pool3d_tiling_data.h", "MAX_POOL3D_STRATEGY_NCDHW_WHOLE_CHANNEL"),
    @("op_host/max_pool3d_tiling.cpp", "SelectNcdhwRowGroupPlan"),
    @("op_host/max_pool3d_tiling.cpp", "NCDHW_ROW_GROUP_TARGET_BYTES"),
    @("op_kernel/max_pool3d_tiling_data.h", "MAX_POOL3D_STRATEGY_NCDHW_ROW_GROUP"),
    @("op_kernel/max_pool3d_common.h", "UB_BUFFER_NUM = 2"),
    @("op_kernel/max_pool3d.cpp", "CanUseNcdhwWholeChannelFastPath"),
    @("op_kernel/max_pool3d.cpp", "ProcessNcdhwWholeChannelFastPath"),
    @("op_kernel/max_pool3d.cpp", "inputChannelCount"),
    @("op_kernel/max_pool3d.cpp", "outputChannelCount"),
    @("op_kernel/max_pool3d_tiling_data.h", "MAX_POOL3D_STRATEGY_NCDHW_OUTD_PLANE"),
    @("op_host/max_pool3d_tiling.cpp", "SelectNcdhwOutDPlanePlan"),
    @("op_kernel/max_pool3d.cpp", "CanUseNcdhwOutDPlaneFastPath"),
    @("op_kernel/max_pool3d.cpp", "ProcessNcdhwOutDPlaneFastPath"),
    @("op_kernel/max_pool3d_tiling_data.h", "MAX_POOL3D_STRATEGY_NCDHW_ROW_VECTOR"),
    @("op_host/max_pool3d_tiling.cpp", "SelectNcdhwRowVectorPlan"),
    @("op_host/max_pool3d_tiling.cpp", "SelectNcdhwRowVectorBlockDim"),
    @("op_kernel/max_pool3d.cpp", "CanUseNcdhwRowVectorFastPath"),
    @("op_kernel/max_pool3d.cpp", "ProcessNcdhwRowVectorFastPath"),
    @("op_kernel/max_pool3d.cpp", "CanUseNcdhwRowGroupFastPath"),
    @("op_kernel/max_pool3d.cpp", "ProcessNcdhwRowGroupFastPath"),
    @("op_kernel/max_pool3d.cpp", "CanUseNcdhwRowGroupWVector"),
    @("op_kernel/max_pool3d.cpp", "ReduceNcdhwRowGroupWVector"),
    @("op_kernel/max_pool3d.cpp", "rowsPerGroup"),
    @("op_kernel/max_pool3d.cpp", "inputRowsPerGroup"),
    @("op_kernel/max_pool3d.cpp", "alignedInputBase"),
    @("op_kernel/max_pool3d.cpp", "inputOffsetElements"),
    @("op_kernel/max_pool3d.cpp", "rowAccumulator"),
    @("op_kernel/max_pool3d.cpp", "ReduceNcdhwContiguousTile"),
    @("op_kernel/max_pool3d.cpp", "ReduceNcdhwStridedTile"),
    @("op_kernel/max_pool3d.cpp", "CopyNcdhwOutputTile"),
    @("op_kernel/max_pool3d.cpp", "RoundUpToDataCopyAlignment"),
    @("op_kernel/max_pool3d.cpp", "vectorOutputCount"),
    @("op_kernel/max_pool3d.cpp", "preparedInputCount"),
    @("op_kernel/max_pool3d.cpp", "CanUseNcdhwVectorBody"),
    @("op_host/max_pool3d_tiling.cpp", "SelectNdhwcSlabPlan"),
    @("op_host/max_pool3d_tiling.cpp", "LARGE_NDHWC_SLAB_OUTPUT_ELEMENTS"),
    @("op_kernel/max_pool3d_tiling_data.h", "MAX_POOL3D_STRATEGY_NDHWC_SLAB"),
    @("op_kernel/max_pool3d.cpp", "ProcessNdhwcSlabPipeline"),
    @("op_kernel/max_pool3d.cpp", "LoadNdhwcSlab"),
    @("op_kernel/max_pool3d.cpp", "ReduceNdhwcSlab"),
    @("op_kernel/max_pool3d_common.h", "NDHWC_SLAB_BUFFER_BYTES = 32 * 1024"),
    @("examples/test_aclnn_max_pool3d.cpp", "aclnnMaxPool3dGetWorkspaceSize"),
    @("examples/test_aclnn_max_pool3d.cpp", "case_001_ndhwc_float32_c16"),
    @("examples/test_aclnn_max_pool3d.cpp", "case_002_ndhwc_float16_c32"),
    @("examples/test_aclnn_max_pool3d.cpp", "case_003_ndhwc_bfloat16_c32"),
    @("examples/test_aclnn_max_pool3d.cpp", "case_004_ncdhw_float32"),
    @("examples/test_aclnn_max_pool3d.cpp", "case_005_ndhwc_float16_batch8"),
    @("examples/test_aclnn_max_pool3d.cpp", "case_006_ndhwc_float32_medium"),
    @("examples/test_aclnn_max_pool3d.cpp", "case_007_ndhwc_float16_typical"),
    @("examples/test_aclnn_max_pool3d.cpp", "case_008_ndhwc_float32_large_hw"),
    @("examples/test_aclnn_max_pool3d.cpp", "case_009_ndhwc_float16_large_d"),
    @("examples/test_aclnn_max_pool3d.cpp", "case_010_ndhwc_float16_stress"),
    @("examples/test_aclnn_max_pool3d.cpp", "case_011_ndhwc_float32_non_aligned"),
    @("examples/test_aclnn_max_pool3d.cpp", "case_012_ncdhw_float32_asymmetric"),
    @("examples/test_aclnn_max_pool3d.cpp", "case_013_ncdhw_float32_dilation"),
    @("examples/test_aclnn_max_pool3d.cpp", "case_014_ncdhw_float32_calculated"),
    @("examples/test_aclnn_max_pool3d.cpp", "case_015_ncdhw_float16_row_group"),
    @("examples/test_aclnn_max_pool3d.cpp", "case_016_ncdhw_float32_row_group_dilation"),
    @("examples/test_aclnn_max_pool3d.cpp", '--case'),
    @("examples/test_aclnn_max_pool3d.cpp", '--no-check'),
    @("examples/test_aclnn_max_pool3d.cpp", "MaxPool3DReference"),
    @("examples/test_aclnn_max_pool3d.cpp", "char paddingValue[16]"),
    @("examples/test_aclnn_max_pool3d.cpp", "char dataFormatValue[16]"),
    @("op_host/max_pool3d_def.cpp", 'AddConfig("ascend910b", config)')
)

foreach ($check in $checks) {
    $content = Get-Content -Raw (Join-Path $projectRoot $check[0])
    if (-not $content.Contains($check[1])) {
        throw "Expected marker '$($check[1])' missing from $($check[0])"
    }
}

$allProjectText = (Get-ChildItem -Path $projectRoot -Recurse -File |
    Where-Object { $_.FullName -ne $PSCommandPath } |
    ForEach-Object { Get-Content -Raw -LiteralPath $_.FullName }) -join "`n"
foreach ($forbidden in @(
    "ascend950",
    "arch35",
    "REGISTER_TILING_DATA_CLASS",
    "BEGIN_TILING_DATA_DEF",
    "GET_TILING_DATA(tilingData",
    "TILING_KEY_IS("
)) {
    if ($allProjectText.Contains($forbidden)) {
        throw "Stale or incompatible project marker remains: $forbidden"
    }
}

$kernelText = Get-Content -Raw (Join-Path $projectRoot "op_kernel/max_pool3d.cpp")
foreach ($forbidden in @("aclInit", "aclrtMalloc", "ListTensorDesc", "int main(", "MaxPool3DCase")) {
    if ($kernelText.Contains($forbidden)) {
        throw "Direct-call/test marker '$forbidden' must not appear in the formal kernel."
    }
}

$tilingDataText = Get-Content -Raw (Join-Path $projectRoot "op_kernel/max_pool3d_tiling_data.h")
$commonText = Get-Content -Raw (Join-Path $projectRoot "op_kernel/max_pool3d_common.h")
if (-not $commonText.Contains('#include "max_pool3d_tiling_data.h"')) {
    throw "Kernel common header must consume the shared tiling-data definition."
}
if ($commonText.Contains("struct MaxPool3DKernelTilingData")) {
    throw "Kernel must not maintain a duplicate tiling-data structure."
}
foreach ($field in @(
    "n", "d", "h", "w", "c", "kd", "kh", "kw", "sd", "sh", "sw",
    "dd", "dh", "dw", "od", "oh", "ow", "padFront", "padBack",
    "padTop", "padBottom", "padLeft", "padRight", "dataFormat", "blockDim",
    "strategyId", "tileOutputW", "tileChannel", "tileInputW",
    "tilesPerCore", "bufferNum", "tileOutputD", "tileOutputH",
    "tileInputD", "tileInputH", "paddedChannel", "channelBody"
)) {
    if ($tilingDataText -notmatch "\b$field\s*;") {
        throw "Shared tiling-data field missing: $field"
    }
}

$original = Join-Path $workspaceRoot "MaxPool3D/max_pool_3d_V14_1.cpp"
if (-not (Test-Path -LiteralPath $original -PathType Leaf)) {
    throw "Original V14-1 source was not preserved."
}
$originalHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $original).Hash
if ($originalHash -ne "B9BF110B46397D147168F2066FA8F18C8FEC4BAD42B761C5AA96B5D9799CA1D3") {
    throw "Original V14-1 source changed unexpectedly."
}

Write-Host "MaxPool3D standard project structure checks passed."
