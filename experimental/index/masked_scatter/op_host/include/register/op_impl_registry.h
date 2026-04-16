#ifndef OP_IMPL_REGISTRY_H
#define OP_IMPL_REGISTRY_H

#include <cstdint>
#include <vector>
#include <cstring>
#include "register/op_def_registry.h"

namespace gert {

struct InferShapeContext {
    int input_num_ = 0;
    int output_num_ = 0;
    ge::TensorDesc input_descs_[8];
    ge::TensorDesc output_descs_[8];
    int GetInputNum() const { return input_num_; }
    int GetOutputNum() const { return output_num_; }
    ge::TensorDesc* GetInputDesc(int i) { return (i >= 0 && i < input_num_) ? &input_descs_[i] : nullptr; }
    ge::TensorDesc* GetOutputDesc(int i) { return (i >= 0 && i < output_num_) ? &output_descs_[i] : nullptr; }
    void SetOutputDesc(const ge::TensorDesc& desc, int i) { if (i >= 0 && i < output_num_) output_descs_[i] = desc; }
};

struct TilingContext {
    int32_t block_dim_ = 1;
    int32_t tile_num_ = 1;
    int32_t tiling_key_ = 0;
    int32_t reserved_[30] = {0};
    ge::TensorDesc input_descs_[8];

    int GetBlockDim() const { return block_dim_; }
    void SetBlockDim(int v) { block_dim_ = v; }
    int32_t GetTilingKey() const { return tiling_key_; }
    void SetTilingKey(int32_t k) { tiling_key_ = k; }
    ge::TensorDesc* GetInputDesc(int i) { return (i >= 0 && i < 8) ? &input_descs_[i] : nullptr; }

    template<typename T> T* GetUserContext() { return nullptr; }
    template<typename T> const T* GetUserContext() const { return nullptr; }
};

struct TilingParseContext {
    int32_t reserved_[64] = {0};
    template<typename T> T* GetUserContext() { return nullptr; }
};
} // namespace gert

namespace optiling {

using graphStatus = int;
constexpr graphStatus GRAPH_SUCCESS = 0;
constexpr graphStatus GRAPH_FAILED = 1;

struct TilingData {
    static constexpr uint32_t TILING_VERSION = 1;
    std::vector<char> data_;
    void* GetData() { return data_.data(); }
    size_t GetSize() const { return data_.size(); }
    void SetData(const void* d, size_t sz) {
        data_.assign(static_cast<const char*>(d), static_cast<const char*>(d) + sz);
    }
};

struct OpOptilingBuilder {
    const char* op_name_ = nullptr;
    OpOptilingBuilder(const char* n) : op_name_(n) {}
    OpOptilingBuilder& Tiling(::optiling::graphStatus(*)(::gert::TilingContext*)) { return *this; }
    // TilingParse accepts function pointer; the T template param in real CANN is unused in stub
    OpOptilingBuilder& TilingParse(::optiling::graphStatus(*)(::gert::TilingParseContext*)) { return *this; }
    // Also accept the form: TilingParse<ClassName>(funcPtr) where T is the tiling data class
    template<typename T>
    OpOptilingBuilder& TilingParse(T*) { return *this; }
};

struct OpImpl {
    const char* op_name_ = nullptr;
    OpImpl(const char* n) : op_name_(n) {}
};

struct OpImplInferShapeBuilder {
    OpImpl* op_ = nullptr;
    OpImplInferShapeBuilder(OpImpl* p) : op_(p) {}
    OpImplInferShapeBuilder& InferShape(::optiling::graphStatus(*)(::gert::InferShapeContext*)) { return *this; }
    template<typename T> OpImplInferShapeBuilder& InferShape(T) { return *this; }
};

#define IMPL_OP_INFERSHAPE(op_name) \
    static auto op_name##_infershape_registration = \
        ::optiling::OpImplInferShapeBuilder(static_cast<::optiling::OpImpl*>(nullptr))

#define IMPL_OP_OPTILING(op_name) \
    static auto op_name##_tiling_registration = \
        ::optiling::OpOptilingBuilder(#op_name)

inline int Memset_s(void* dest, size_t destMax, int ch, size_t count) {
    if (destMax == 0 || count > destMax) return -1;
    std::memset(dest, ch, count);
    return 0;
}

} // namespace optiling

#endif // OP_IMPL_REGISTRY_H
