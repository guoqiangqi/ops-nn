#include "../op_kernel/qmm_custom_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
using namespace matmul_tiling;

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{

  QmmCustomTilingData *tiling = context->GetTilingData<QmmCustomTilingData>();
  // 获取平台信息
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());

    // 获取输入shape信息
    const gert::StorageShape* x1Shape = context->GetInputShape(0);  // x1: [M, K]
    const gert::StorageShape* x2Shape = context->GetInputShape(1);  // x2: [K, N] in NZ format

    int32_t M = x1Shape->GetStorageShape().GetDim(0);
    int32_t K = x1Shape->GetStorageShape().GetDim(1);
    // x2是NZ格式，逻辑形状为[K, N]，N在第二维度
    int32_t N = x2Shape->GetStorageShape().GetDim(1);

    // 判断是否有pertoken_scale输入
    const gert::StorageShape* pertokenShape = context->GetInputShape(3);
    uint32_t isPertoken = 0;
    if (pertokenShape != nullptr) {
        isPertoken = 1;
    }

    // 创建Matmul Tiling对象
    MultiCoreMatmulTiling cubeTiling(ascendcPlatform);

    cubeTiling.SetDim(static_cast<int32_t>(ascendcPlatform.GetCoreNumAic()));
    // A矩阵(x1): INT8, ND格式
    cubeTiling.SetAType(TPosition::GM, CubeFormat::ND, matmul_tiling::DataType::DT_INT8);
    // B矩阵(x2): INT8, NZ格式
    cubeTiling.SetBType(TPosition::GM, CubeFormat::NZ, matmul_tiling::DataType::DT_INT8);

    // Cube matmul输出始终为INT32（与kernel中C_TYPE=int32_t一致）
    // pertoken模式下，INT32结果先写入workspace，再由AIV dequant为BF16
    cubeTiling.SetCType(TPosition::GM, CubeFormat::ND, matmul_tiling::DataType::DT_INT32);

    // 无bias
    cubeTiling.SetBias(false);

    // 设置矩阵形状
    cubeTiling.SetShape(M, N, K);
    cubeTiling.SetOrgShape(M, N, K);
    cubeTiling.SetFixSplit(-1, -1, -1);
    cubeTiling.SetBufferSpace(-1, -1, -1);
    if (cubeTiling.GetTiling(tiling->cubeTilingData) == -1) {
        return ge::GRAPH_FAILED;
    }
    constexpr uint32_t NZ_N0_ALIGN = 32;
    auto &cubeTd = tiling->cubeTilingData;
    if (cubeTd.singleCoreN > 0 && cubeTd.singleCoreN % NZ_N0_ALIGN != 0) {
        cubeTd.singleCoreN =
            (cubeTd.singleCoreN + NZ_N0_ALIGN - 1) / NZ_N0_ALIGN * NZ_N0_ALIGN;
        uint32_t mDim = (cubeTd.M + cubeTd.singleCoreM - 1) / cubeTd.singleCoreM;
        uint32_t nDim = (cubeTd.N + cubeTd.singleCoreN - 1) / cubeTd.singleCoreN;
        cubeTd.usedCoreNum = mDim * nDim;
    }

    // 获取UB大小
    uint64_t ubSize;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    tiling->localMemSize = ubSize;

    // 设置其他参数
    tiling->isPertoken = isPertoken;
    uint32_t isPerTensor = 0;
    tiling->isPerTensor = isPerTensor;
    tiling->M = M;
    tiling->N = N;
    tiling->K = K;

    // === UB tiling 计算（参考quant_batch_matmul_v3的CalcUbTiling逻辑） ===
    uint32_t baseM = tiling->cubeTilingData.baseM;
    uint32_t baseN = tiling->cubeTilingData.baseN;
    uint32_t ubCalcN = baseN;  // ubCalcN = baseN, 与参考算子一致

    if (isPertoken) {
        // pertoken模式的UB空间计算
        // 1. 计算固定开销（不可按M行拆分的部分）
        uint64_t needUbSize = 0;
        // veccalc: broadcastFp32 = baseM * ubCalcN * sizeof(float)
        //   PreUbProcess中BroadCast覆盖所有singleM行，不可拆分，按baseM分配
        needUbSize += baseM * ubCalcN * sizeof(float);  // broadcastFp32: float
        // input: pertokenScale fp32, CeilAlign(baseM, 8) * sizeof(float)
        needUbSize += ((baseM + 7) / 8 * 8) * sizeof(float);
        // scale: 每通道scale fp32
        if (!isPerTensor) {
            needUbSize += ubCalcN * sizeof(float);
        }

        // 2. 计算每行开销（可按M行拆分的部分）
        // vecQueSrc: int32(4B), vecQueOut: bf16(2B), vecFp32Src: float(4B)
        uint64_t ubCalc = ubCalcN * (sizeof(int32_t) + 2 + sizeof(float));

        // 3. 从剩余UB空间计算ubCalcM
        uint64_t remainUbSize = ubSize - needUbSize;
        uint32_t ubCalcM = static_cast<uint32_t>(remainUbSize / ubCalc);
        ubCalcM = std::min(std::min(ubCalcM, baseM), static_cast<uint32_t>(M));
        if (ubCalcM == 0) {
            return ge::GRAPH_FAILED;
        }
        tiling->ubCalcM = ubCalcM;
        tiling->ubCalcN = ubCalcN;
    } else {
        // 非pertoken模式（纯cube），不需要UB tiling
        tiling->ubCalcM = baseM;
        tiling->ubCalcN = baseN;
    }

    // 设置核数
    context->SetBlockDim(tiling->cubeTilingData.usedCoreNum);

    // 设置Workspace大小
    size_t userWorkspaceSize = 0;
    size_t systemWorkspaceSize = static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize());
    // pertoken模式需要额外的workspace存放mm中间结果
    // workspace大小 = 每核 singleCoreM * CeilAlign(singleCoreN, baseN) * sizeof(int32_t)
    if (isPertoken) {
        // workspace在mLoops间复用（offsetC_不随mLoop前进），每核只需baseM行空间
        uint32_t wsN = ((tiling->cubeTilingData.singleCoreN + baseN - 1) / baseN) * baseN;
        if(wsN < baseN) {
            wsN = baseN;
        }
        userWorkspaceSize = baseM * wsN * sizeof(int32_t) * tiling->cubeTilingData.usedCoreNum;
    }
  size_t *currentWorkspace = context->GetWorkspaceSizes(1);
  currentWorkspace[0] = userWorkspaceSize + systemWorkspaceSize;
  return ge::GRAPH_SUCCESS;
}
}
namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* x1_shape = context->GetInputShape(0);
    gert::Shape* y_shape = context->GetOutputShape(0);
    int64_t M = x1_shape->GetDim(0);
    const gert::Shape* x2_shape = context->GetInputShape(1);
    // x2逻辑形状为[K, N]，N在第二维度
    int64_t N = x2_shape->GetDim(1);

    y_shape->SetDimNum(2);
    y_shape->SetDim(0, M);
    y_shape->SetDim(1, N);
    return GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    // 根据是否有pertoken_scale决定输出类型
    auto pertokenDataType = context->GetInputDataType(3);
    if (pertokenDataType != ge::DT_UNDEFINED) {
        context->SetOutputDataType(0, ge::DT_BF16);
    } else {
        context->SetOutputDataType(0, ge::DT_INT32);
    }
    return ge::GRAPH_SUCCESS;
}
}
namespace ops {
class QmmCustom : public OpDef {
public:
    explicit QmmCustom(const char* name) : OpDef(name)
    {
        this->Input("x1")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8, ge::DT_INT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("x2")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8, ge::DT_INT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("pertoken_scale")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore()
            .SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");

    }
};

OP_ADD(QmmCustom);
}
