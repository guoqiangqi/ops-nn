// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Instrumented host Tensor API, ONLY for the SiTU result-store test.
// Not an NPU simulator and never an include path for device compilation.
#pragma once
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace asc::te {
struct Coord { uint64_t row, col; };
struct Shape { uint64_t rows, cols; };
inline Coord make_coord(uint64_t row, uint64_t col) { return {row, col}; }
inline Shape make_shape(uint64_t rows, uint64_t cols) { return {rows, cols}; }
enum class unit_flag_mode { disable = 0 };
struct l0c_to_ub_params {
    unit_flag_mode unit_flag;
    uint8_t sub_block_id;
    l0c_to_ub_params(unit_flag_mode flag, uint8_t sub) : unit_flag(flag), sub_block_id(sub) {}
};
struct copy_l0c_to_ub {};
struct CopyAtom {
    uint8_t dual_dst_ctl{0};
    l0c_to_ub_params params{unit_flag_mode::disable, 0};
    CopyAtom with(l0c_to_ub_params value) const
    {
        auto result = *this;
        result.params = value;
        return result;
    }
};
inline CopyAtom make_copy(copy_l0c_to_ub) { return {}; }

template <typename T> struct Tensor {
    using element_type = T;
    std::array<T*, 2> bases;
    uint64_t rows, cols, rowStride, nzStrideM, offset;
    bool nz;
    uint64_t index(uint64_t row, uint64_t col) const
    {
        return offset + (nz ? col / 16 * nzStrideM * 16 + row * 16 + col % 16 : row * rowStride + col);
    }
    Tensor slice(Coord coord, Shape shape) const
    {
        auto result = *this;
        result.offset = index(coord.row, coord.col);
        result.rows = shape.rows;
        result.cols = shape.cols;
        // A slice MUST retain the parent physical stride.
        return result;
    }
};

struct StoreRecord {
    uint8_t sub;
    uint64_t rows, cols, srcOffset, srcStrideM, dstOffset;
    uint64_t quantBits;
};
inline std::vector<StoreRecord> stores;
inline uint16_t bf16_rne(float value)
{
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fff + ((bits >> 16) & 1);
    return static_cast<uint16_t>(bits >> 16);
}

template <typename Dst, typename Src>
inline void copy(CopyAtom atom, const Tensor<Dst>& dst, const Tensor<Src>& src, uint64_t quantBits = 0)
{
    static_assert(std::is_same_v<Src, float> && std::is_same_v<Dst, uint16_t>);
    // Mirror the SDK's FixpipeL0cToUB dual-destination restriction:
    // float->BF16 selects F322BF16, hence is NOT NoQuant.
    if (atom.dual_dst_ctl != 0) {
        throw std::invalid_argument("dual destination + F322BF16 is forbidden");
    }
    if (dst.rows != src.rows || dst.cols != src.cols || src.rows == 0 || src.cols == 0) {
        throw std::invalid_argument("invalid source/destination shape");
    }
    float factor = 1.0f;
    if (quantBits != 0) {
        const auto bits = static_cast<uint32_t>(quantBits);
        std::memcpy(&factor, &bits, sizeof(factor));
    }
    stores.push_back({atom.params.sub_block_id, src.rows, src.cols, src.offset, src.nzStrideM, dst.offset, quantBits});
    for (uint64_t row = 0; row < src.rows; ++row) {
        for (uint64_t col = 0; col < src.cols; ++col) {
            dst.bases[atom.params.sub_block_id][dst.index(row, col)] = bf16_rne(src.bases[0][src.index(row, col)] * factor);
        }
    }
}
} // namespace asc::te
