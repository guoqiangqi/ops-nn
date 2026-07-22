#include <algorithm>
#include <cstdint>
#include <cstring>

// Host侧Tiling实现
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/instance_norm_tiling.h"
#include "../op_kernel/tiling_key_instance_norm.h"

namespace optiling {
    namespace {
        constexpr uint64_t BYTE_BLOCK = 32;
        constexpr uint64_t UB_RESERVED_BYTES = 24 * 1024;
        constexpr uint32_t MAX_TILE_ELEMENTS = 8192;

        uint64_t AlignDown(uint64_t value, uint64_t alignment) {
            return value / alignment * alignment;
        }
    }

    static ge::graphStatus TilingFunc(gert::TilingContext *context) {
        // 示例: 获取平台信息
        auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        int32_t num_cores_aiv = platform.GetCoreNumAiv();
        uint64_t ub_size;
        platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);
        // 示例: 获取算子输入数组信息
        const gert::Tensor *tensor_x = context->GetRequiredInputTensor(0);
        const gert::Tensor *tensor_gamma = context->GetRequiredInputTensor(1);
        const gert::Tensor *tensor_beta = context->GetRequiredInputTensor(2);
        if (tensor_x == nullptr || tensor_gamma == nullptr || tensor_beta == nullptr) {
            return ge::GRAPH_FAILED;
        }
        ge::DataType dtype_x = tensor_x->GetDataType(); // 获取数据类型
        int dtype_size_x = ge::GetSizeByDataType(dtype_x); // 获取数据类型的字长
        uint64_t length_x = tensor_x->GetShapeSize(); // 获取元素个数
        if (dtype_size_x <= 0 || length_x == 0 ||
            tensor_gamma->GetDataType() != dtype_x || tensor_beta->GetDataType() != dtype_x) {
            return ge::GRAPH_FAILED;
        }

        const gert::Shape &shape_x = tensor_x->GetStorageShape();
        const size_t rank = shape_x.GetDimNum();
        if (rank !=4 ) {
            return ge::GRAPH_FAILED;
        }
        // 示例: 获取算子输入属性
        const gert::RuntimeAttrs *attrs = context->GetAttrs();
        if (attrs == nullptr) {
            return ge::GRAPH_FAILED;
        }
        const char *attr_data_format = attrs->GetStr(0);
        const float *attr_epsilon = attrs->GetFloat(1);
        const bool is_nd = attr_data_format != nullptr && std::strcmp(attr_data_format, "ND") == 0;
        const bool is_nchw = attr_data_format != nullptr && std::strcmp(attr_data_format, "NCHW") == 0;
        const bool is_ncdhw = attr_data_format != nullptr && std::strcmp(attr_data_format, "NCDHW") == 0;
        const bool is_nhwc = attr_data_format == nullptr || std::strcmp(attr_data_format, "NHWC") == 0;
        const bool is_ndhwc = attr_data_format != nullptr && std::strcmp(attr_data_format, "NDHWC") == 0;
        const bool channels_first = is_nd || is_nchw || is_ncdhw;
        const bool channels_last = is_nhwc || is_ndhwc;
        if ((!channels_first && !channels_last) ||
            (is_nchw && rank != 4) || (is_nhwc && rank != 4) ||
            (is_ncdhw && rank != 5) || (is_ndhwc && rank != 5)) {
            return ge::GRAPH_FAILED;
        }

        const int64_t n_dim = shape_x.GetDim(0);
        const int64_t c_dim = shape_x.GetDim(channels_first ? 1 : rank - 1);
        uint64_t spatial_length = 1;
        const size_t spatial_begin = channels_first ? 2 : 1;
        const size_t spatial_end = channels_first ? rank : rank - 1;
        for (size_t i = spatial_begin; i < spatial_end; ++i) {
            const int64_t dim = shape_x.GetDim(i);
            if (dim < 1) {
                return ge::GRAPH_FAILED;
            }
            spatial_length *= static_cast<uint64_t>(dim);
        }
        if (n_dim < 1 || c_dim < 1 || c_dim > 1024 || spatial_length > UINT32_MAX) {
            return ge::GRAPH_FAILED;
        }

        const uint64_t gamma_length = tensor_gamma->GetShapeSize();
        const uint64_t beta_length = tensor_beta->GetShapeSize();
        const uint64_t channel_length = static_cast<uint64_t>(c_dim);
        const uint64_t instance_channel_length = static_cast<uint64_t>(n_dim) * channel_length;
        const uint64_t sample_length = channel_length * spatial_length;
        auto get_affine_mode = [length_x, channel_length, instance_channel_length, sample_length](
                                   uint64_t affine_length, uint32_t &mode) -> bool {
            if (affine_length == length_x) {
                mode = 0;  // Element-wise affine values.
            } else if (affine_length == channel_length) {
                mode = 1;  // One affine value per channel.
            } else if (affine_length == instance_channel_length) {
                mode = 2;  // One affine value per instance and channel.
            } else if (affine_length == 1) {
                mode = 3;  // Scalar affine value.
            } else if (affine_length == sample_length) {
                mode = 4;  // Element-wise affine values shared by all instances.
            } else {
                return false;
            }
            return true;
        };
        uint32_t gamma_mode = 0;
        uint32_t beta_mode = 0;
        if (!get_affine_mode(gamma_length, gamma_mode) ||
            !get_affine_mode(beta_length, beta_mode)) {
            return ge::GRAPH_FAILED;
        }

        const float epsilon = attr_epsilon == nullptr ? 0.0f : *attr_epsilon;
        if (epsilon < 0.0f) {
            return ge::GRAPH_FAILED;
        }
        // 示例: 配置tiling key, 从而实现kernel侧不同数据类型/算法的区分
        uint32_t DT_X = static_cast<uint32_t>(dtype_x);
        ASCENDC_TPL_SEL_PARAM(context, DT_X);
        // 示例: 计算tiling方案并填充tiling结构体
        InstanceNormTilingData *tiling = context->GetTilingData<InstanceNormTilingData>();
        if (tiling == nullptr) {
            return ge::GRAPH_FAILED;
        }
        const uint64_t align_elements = BYTE_BLOCK / static_cast<uint64_t>(dtype_size_x);
        const uint64_t usable_ub = ub_size > UB_RESERVED_BYTES ? ub_size - UB_RESERVED_BYTES : ub_size;
        uint64_t tile_length = usable_ub / (static_cast<uint64_t>(dtype_size_x) + 3 * sizeof(float));
        tile_length = AlignDown(tile_length, align_elements);
        tile_length = std::max<uint64_t>(tile_length, align_elements);
        tile_length = std::min<uint64_t>(tile_length, MAX_TILE_ELEMENTS);

        const uint64_t task_count = channels_first
            ? static_cast<uint64_t>(n_dim) * static_cast<uint64_t>(c_dim)
            : static_cast<uint64_t>(n_dim);
        const uint32_t available_cores = static_cast<uint32_t>(std::max(1, num_cores_aiv));
        const uint32_t block_dim = static_cast<uint32_t>(
            std::min<uint64_t>(available_cores, task_count));

        tiling->length = length_x;
        tiling->n = static_cast<uint32_t>(n_dim);
        tiling->c = static_cast<uint32_t>(c_dim);
        tiling->h = static_cast<uint32_t>(spatial_length);
        tiling->w = 1;
        tiling->spatial = static_cast<uint32_t>(spatial_length);
        tiling->tileLength = static_cast<uint32_t>(tile_length);
        tiling->blockDim = block_dim;
        tiling->isNchw = channels_first ? 1U : 0U;
        tiling->gammaMode = gamma_mode;
        tiling->betaMode = beta_mode;
        tiling->epsilon = epsilon;
        tiling->reciprocalSpatial = 1.0f / static_cast<float>(spatial_length);
        // 配置启动核数
        context->SetBlockDim(block_dim);
        // 配置workspace大小
        size_t *currentWorkspace = context->GetWorkspaceSizes(1);
        currentWorkspace[0] = 0;
        return ge::GRAPH_SUCCESS;
    }
}  // namespace optiling

namespace ge {
    static graphStatus InferShape(gert::InferShapeContext *context) {
        const gert::Shape *input_shape = context->GetInputShape(0);
        gert::Shape *output_shape = context->GetOutputShape(0);
        if (input_shape == nullptr || output_shape == nullptr) {
            return GRAPH_FAILED;
        }
        const size_t rank = input_shape->GetDimNum();
        if (rank != 4) {
            return GRAPH_FAILED;
        }
        *output_shape = *input_shape;

        const gert::RuntimeAttrs *attrs = context->GetAttrs();
        const char *data_format = attrs == nullptr ? nullptr : attrs->GetStr(0);
        const bool channels_first = data_format != nullptr &&
            (std::strcmp(data_format, "ND") == 0 || std::strcmp(data_format, "NCHW") == 0 ||
             std::strcmp(data_format, "NCDHW") == 0);
        const bool channels_last = data_format == nullptr || std::strcmp(data_format, "NHWC") == 0 ||
            std::strcmp(data_format, "NDHWC") == 0;
        if (!channels_first && !channels_last) {
            return GRAPH_FAILED;
        }
        gert::Shape stat_shape = *input_shape;
        const size_t spatial_begin = channels_first ? 2 : 1;
        const size_t spatial_end = channels_first ? rank : rank - 1;
        for (size_t i = spatial_begin; i < spatial_end; ++i) {
            stat_shape.SetDim(i, 1);
        }
        gert::Shape *mean_shape = context->GetOutputShape(1);
        gert::Shape *variance_shape = context->GetOutputShape(2);
        if (mean_shape != nullptr) {
            *mean_shape = stat_shape;
        }
        if (variance_shape != nullptr) {
            *variance_shape = stat_shape;
        }
        return GRAPH_SUCCESS;
    }
    static graphStatus InferDataType(gert::InferDataTypeContext *context) {
        const ge::DataType input_dtype = context->GetInputDataType(0);
        context->SetOutputDataType(0, input_dtype);
        context->SetOutputDataType(1, input_dtype);
        context->SetOutputDataType(2, input_dtype);
        return ge::GRAPH_SUCCESS;
    }
}  // namespace ge

namespace ops {
    class InstanceNorm : public OpDef {
    public:
        explicit InstanceNorm(const char *name) : OpDef(name) {
            this->Input("x")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
            this->Input("gamma")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
            this->Input("beta")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
            this->Output("y")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
            this->Output("mean")
                .ParamType(OPTIONAL)
                .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
            this->Output("variance")
                .ParamType(OPTIONAL)
                .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
            this->Attr("data_format").AttrType(OPTIONAL).String("NHWC");
            this->Attr("epsilon").AttrType(OPTIONAL).Float(0.0f);
            this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
            this->AICore()
                .SetTiling(optiling::TilingFunc)
                .AddConfig("ascend910b");
        }
    };
    OP_ADD(InstanceNorm);
}  // namespace ops
